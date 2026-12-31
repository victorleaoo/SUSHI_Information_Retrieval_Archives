"""LaTeX fragments for the best-results report (reports/best_results/main.tex), on W and the ALLFL rankers.

Writes, under reports/best_results/, which main.tex inputs:
  tables/<name>.tex    one per table and query type
  figures/<name>.tex   the per-topic dumbbell plots (pgfplots), TD only
  prompts/<name>.tex   one per prompt, verbatim, from signatures.py, web_notes.py and the GEPA programs under
                       data/llm_calls_luna/programs/
  examples/<name>.tex  a real input and output of each prompt, read from data/llm_calls_luna/: one topic
                       (EXAMPLE_TOPIC, TD) on the query side, one of its relevant folders (EXAMPLE_FOLDER, seed 1) on
                       the folder side, and that topic's seed-1 reranking
  hard/<topic>.tex     the facts behind each topic that fails in every run of Figure 2 (HARD_TOPICS): its relevant
                       folders and documents (qrels), how often the sample holds them, whether a key term (the
                       topic's rare words, analysis/topics.py) reaches the indexed folder text, and what FL-ev+web
                       ranks in the top 5 instead

Setups: W.TOFS.s---2.c and -.----.-.b/c/e. Cells: nDCG@5, the mean over seeds of the per-seed mean over the 45
topics (build_luna_tables.Runs), 3 decimals; no CIs or tests, as in reports/llm_storyline. Plot points: a topic's
nDCG@5, mean over the run's seeds (compare_query_sets.topic_means).

Query pool: the hand-written DOC, FL, DOCFL and CT, their GEPA cross-validated text (.QCV) and CT with web notes
(.QWEB); never the in-sample .QALL. A folder side's "best query" is its best expansion in that pool for the setup
and query type, named in the cell; the plain query is reported apart. The GEPA folder text is FLOPTCV only.

W's FL-ev and FL-ev+web runs exist only with the order fix (E2: running_experiments --fixes order
--evidence-doc-side), so those cells of W are read from all_runs_luna_fix/order/ and marked; on W's other folder
sides the order fix moves a cell by at most 0.009. W's dumbbell plot takes all three of its runs from the order fix.

Usage (project root):
  python3 -m src.dspy_experiments.build_best_results
  cd reports/best_results && latexmk -pdf main.tex
"""
import glob
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict

from src.dspy_experiments import rerank
from src.dspy_experiments.analysis import topics as T
from src.dspy_experiments.build_luna_tables import QT_TAGS, Runs
from src.dspy_experiments.build_storyline_tables import (METRIC, PROGRAMS_DIR, QTS, fields_tex, fields_tex_one,
                                                         float_table, fmt, listing, read, tex, write)
from src.dspy_experiments.common import (CTX, LUNA_ROOT, PROJECT_ROOT, QUERY_TYPE_FIELDS, build_folder_fields,
                                         build_query_text, load_folders, load_json, load_topics)
from src.dspy_experiments.stats import topic_means

RUNS_DIR = os.path.join(PROJECT_ROOT, "all_runs_luna_untuned")
ORDER_DIR = os.path.join(PROJECT_ROOT, "all_runs_luna_fix", "order")
OUT_DIR = os.path.join(PROJECT_ROOT, "reports", "best_results")

W = "W.TOFS.s---2.c"
SETUPS = [(W, "W"), ("-.----.-.b", "b"), ("-.----.-.c", "c"), ("-.----.-.e", "e")]
ORDER_ONLY = {(W, "FLEV"), (W, "FWEV")}  # (setup, folder side) whose runs exist with the order fix only
ORDER_MARK = "$^\\S$"
ORDER_NOTE = (f"{ORDER_MARK}On \\texttt{{W}}, FL-ev and FL-ev+web were run only with the order fix (title, label "
              "and summary before OCR in the document text); on W's other folder sides that fix moves a cell by at "
              "most 0.009 (36 cells), and it does not change b, c and e.")

QUERIES = [("DOC", "DOC"), ("FL", "FL"), ("DOCFL", "DOC+FL"), ("CT", "CT")]
SETS = [("", ""), (".QCV", "cv"), (".QWEB", "web")]  # run-name suffix, tag in the cell
POOL_NOTE = ("Best query: the best expansion of the row for that setup, among the hand-written DOC, FL, DOC+FL and "
             "CT, their GEPA cross-validated text (cv) and CT written with web notes (web); the plain query is "
             "not a candidate.")


def expansions(side, sets=SETS):
    """(run tail, name) of every expansion a folder side may have; lookups skip the ones never run."""
    return [(f"{side}.{col}{suffix}", name + (f"\\textsuperscript{{{tag}}}" if tag else ""))
            for col, name in QUERIES for suffix, tag in sets]


def plain_tail(side):
    return f"{side}.BASE"


def setup_head(name):
    return f"\\textbf{{{name}}}"


class Cells:
    """nDCG@5 of a run, read from all_runs_luna_untuned/ or, for ORDER_ONLY, from the order fix's directory."""

    def __init__(self):
        self.main, self.order = Runs(RUNS_DIR, METRIC), Runs(ORDER_DIR, METRIC)

    def get(self, qt, setup, tail, prefix="U5"):
        runs = self.order if (setup, tail.split(".")[0]) in ORDER_ONLY else self.main
        stat = runs.stat(f"{prefix}.{QT_TAGS[qt]}.{setup}.{tail}")
        return None if stat is None else stat[0]

    def best(self, qt, setup, candidates, prefix="U5"):
        """(value, name) of the best candidate that ran, or (None, '')."""
        found = [(self.get(qt, setup, tail, prefix), name) for tail, name in candidates]
        found = [f for f in found if f[0] is not None]
        return max(found, key=lambda f: f[0]) if found else (None, "")


# --- tables --------------------------------------------------------------------------------------------

def tagged(value, tag, bold):
    return fmt(value, bold) + (f"\\,{{\\scriptsize {tag}}}" if value is not None and tag else "")


def bold_cells(pairs, best):
    """pairs: [(value, tag)]; bold the ones that print as `best`."""
    return [tagged(v, tag, v is not None and round(v, 3) == best) for v, tag in pairs]


def top(values):
    values = [round(v, 3) for v in values if v is not None]
    return max(values) if values else None


def tabular(groups, rows, first):
    """groups: [(title, [sub-headers])] over the value columns; rows: [(row head, [cells])]."""
    n = sum(len(subs) for _, subs in groups)
    heads, rules, subs, j = [], [], [], 2
    for title, members in groups:
        heads.append(f"\\multicolumn{{{len(members)}}}{{c}}{{{title}}}")
        rules.append(f"\\cmidrule(lr){{{j}-{j + len(members) - 1}}}")
        subs += members
        j += len(members)
    body = []
    for head, cells in rows:
        body += ["\\midrule"] if head == "\\midrule" else [" & ".join([head] + cells) + " \\\\"]
    return ["\\setlength{\\tabcolsep}{4pt}", f"\\begin{{tabular}}{{l{'r' * n}}}", "\\toprule",
            " & ".join([""] + heads) + " \\\\", " ".join(rules), " & ".join([f"\\textbf{{{first}}}"] + subs) + " \\\\",
            "\\midrule", *body, "\\bottomrule", "\\end{tabular}"]


def once(qt, kind, notes):
    """The notes in full under the T table of a kind, a pointer to them under TD and TDN."""
    if qt == QTS[0] or not notes:
        return notes
    return [f"Notes as in Table~\\ref{{tab:{kind}{QTS[0]}}}."]


def query_table(cells, qt):
    """Table 1: the plain label under every query text; rows the setups, bold the row maximum."""
    cols = [("PLAIN.BASE", "")] + [(f"PLAIN.{col}{suffix}", "") for suffix in ("", ".QCV") for col, _ in QUERIES]
    cols += [("PLAIN.CT.QWEB", "")]
    groups = [("\\textbf{Plain}", ["query"]), ("\\textbf{Hand-written}", [n for _, n in QUERIES]),
              ("\\textbf{GEPA (cv)}", [n for _, n in QUERIES]), ("\\textbf{Web}", ["CT"])]
    rows = []
    for setup, name in SETUPS:
        pairs = [(cells.get(qt, setup, tail), "") for tail, _ in cols]
        rows.append((setup_head(name), bold_cells(pairs, top(v for v, _ in pairs))))
    return float_table(f"tab:query{qt}", f"{qt} queries: the plain folder label searched with each query text. Bold: "
                       "the best query text of each setup.", tabular(groups, rows, "Setup"), [])


D2Q_VARIANTS = [("FDQ", "D2Q"), ("FDQK", "+K"), ("FDQF", "+F"), ("FDQKF", "+K+F")]
SIDES = [("PLAIN", "Plain label"), ("FLAUG", "FL-aug"), ("FLOPTCV", "FL-opt (GEPA cv)"),
         ("D2Q", "D2Q (best variant)"), ("FW", "FL-web"), ("FLEV", f"FL-ev{ORDER_MARK}"),
         ("FWEV", f"FL-ev+web{ORDER_MARK}")]


def side_cells(cells, qt, setup, side, sets=SETS, prefix="U5"):
    """((plain value, tag), (best expansion value, tag)) of a folder side; D2Q takes its best variant."""
    if side != "D2Q":
        plain = cells.get(qt, setup, plain_tail(side), prefix)
        return (plain, ""), cells.best(qt, setup, expansions(side, sets), prefix)
    options = []
    for variant, name in D2Q_VARIANTS:
        plain = cells.get(qt, setup, plain_tail(variant), prefix)
        best, query = cells.best(qt, setup, expansions(variant, sets), prefix)
        if plain is not None:
            options.append(((plain, name), (best, f"{name} {query}")))
    return max(options, key=lambda o: max(v for v in (o[0][0], o[1][0]) if v is not None))


def folder_table(cells, qt):
    """Table 2: each folder side with the plain query and its best query; bold the column maximum."""
    grid = {(side, setup): side_cells(cells, qt, setup, side) for side, _ in SIDES for setup, _ in SETUPS}
    best = {(setup, k): top(grid[side, setup][k][0] for side, _ in SIDES) for setup, _ in SETUPS for k in (0, 1)}
    rows = []
    for i, (side, name) in enumerate(SIDES):
        row = []
        for setup, _ in SETUPS:
            row += [tagged(v, tag, v is not None and round(v, 3) == best[setup, k])
                    for k, (v, tag) in enumerate(grid[side, setup])]
        rows += [(name, row)] + ([("\\midrule", [])] if i == 0 else [])
    groups = [(setup_head(name), ["plain", "best query"]) for _, name in SETUPS]
    notes = [POOL_NOTE + " D2Q: of D2Q, +K (keywords), +F (facets) and +K+F, the variant whose best cell is highest.",
             ORDER_NOTE]
    return float_table(f"tab:folder{qt}", f"{qt} queries: each folder text with the plain query and with its best "
                       "query. Bold: the best folder text of each column.", tabular(groups, rows, "Folder text"),
                       once(qt, "folder", notes))


SIDE_NAMES = {"PLAIN": "Plain label", "FLAUG": "FL-aug", "FLWEB": "FL-web", "FW": "FL-web", "FLEV": "FL-ev",
              "FWEV": "FL-ev+web"}
SET_TAGS = {None: "", "hw": "", "opt_cv": "cv", "web": "web"}


def pick_query(p):
    if p["column"] in rerank.PLAIN_COLUMNS:
        return "plain"
    name, tag = dict(QUERIES)[p["column"]], SET_TAGS[p["query_set"]]
    return name + (f"\\textsuperscript{{{tag}}}" if tag else "")


def pick_dirs(p, qt):
    """(first-stage run directory, reranked run directory) of a pick."""
    root, sub = rerank.root_of(p)
    first = p["runs"][qt]
    return os.path.join(root, first), rerank.out_folder(first, "RRN", sub)


def rerank_rows(picks):
    """qt -> [(pick, R@20, compare() of the .RRN run)], in pick order."""
    qrels, out = rerank.read_qrels(), {qt: [] for qt in QTS}
    for p in picks:
        root, _ = rerank.root_of(p)
        for qt in QTS:
            before, after = pick_dirs(p, qt)
            recall = rerank.recall_at(rerank.first_stage(p["runs"][qt], root), qrels)
            out[qt].append((p, recall, rerank.compare(after, before, METRIC)))
    return out


def rerank_table(rows, qt):
    """Table 3: each first stage and its rerank; bold the better of the pair."""
    names = dict(SETUPS)
    lines = []
    for p, recall, c in rows:
        better = top((c["before"], c["after"]))
        mark = ORDER_MARK if p.get("fixes") else ""
        d, w, t, l, _ = c["test"]
        lines.append(f"{p['pick']} & {SIDE_NAMES[p['table']]}{mark} & {pick_query(p)} & "
                     f"{setup_head(names[p['config']])} & "
                     f"{'labels + docs' if p['documents'] else 'labels'} & {recall:.3f} & "
                     + " & ".join(fmt(v, round(v, 3) == better) for v in (c["before"], c["after"]))
                     + f" & ${d:+.3f}$ & {w}/{t}/{l} \\\\")
    tab = ["\\begin{tabular}{rlllcrrrrc}", "\\toprule",
           "\\textbf{\\#} & \\textbf{Folder text} & \\textbf{Query} & \\textbf{Setup} & \\textbf{Candidates show} & "
           "\\textbf{R@20} & \\textbf{1st stage} & \\textbf{Reranked} & \\textbf{$\\Delta$} & \\textbf{W/T/L} \\\\",
           "\\midrule", *lines, "\\bottomrule", "\\end{tabular}"]
    notes = ["R@20: share of the relevant folders in the first stage's top 20, the most a reordering can reach. "
             "W/T/L: topics where the reranked run is higher / equal / lower. Picks 1--7 were fixed by a rule before "
             "any reranking (the best family of each kind, mean of T, TD and TDN); pick 8 was added by the plan.",
             ORDER_NOTE]
    return float_table(f"tab:rerank{qt}", f"{qt} queries: LLM listwise reranking of the top 20 (reasoning off). Bold: "
                       "the better of first stage and reranked.", tab, once(qt, "rerank", notes))


# folder side, its name, the sample its runs are named with (PLAIN and FLAUG read no sampled document: one run)
K5_SIDES = [("PLAIN", "Plain label", "U5"), ("FLAUG", "FL-aug", "U5"), ("FLEV", "FL-ev", "K5"),
            ("FWEV", "FL-ev+web", "K5")]
K5_SETS = SETS[:2]  # K5 has no web query text


def k5_table(cells, qt):
    """Table 4: the K5 runs on the ALLFL rankers; bold the row maximum."""
    groups = [(f"\\textbf{{{name}}}", ["plain", "best query"]) for _, name, _ in K5_SIDES]
    rows = []
    for setup, name in SETUPS[1:]:
        pairs = []
        for side, _, prefix in K5_SIDES:
            pairs += side_cells(cells, qt, setup, side, K5_SETS, prefix)
        rows.append((setup_head(name), bold_cells(pairs, top(v for v, _ in pairs))))
    notes = ["Plain label and FL-aug search every folder's label and no sampled document, so they are the same "
             "runs under either sample. Best query: as in the folder-text tables, without the web text, which "
             "K5 does not have."]
    return float_table(f"tab:k5{qt}", f"{qt} queries: the uneven sample (K5), ALLFL rankers. Bold: the best cell of "
                       "each setup.", tabular(groups, rows, "Setup"), once(qt, "k5", notes))


# --- dumbbell plots ------------------------------------------------------------------------------------

PLOT_QT = "TD"
TITLE_CHARS = 30


def topic_labels():
    """[(topic id, y tick label)] in topic-ID order."""
    out = []
    for t in sorted(load_topics(), key=lambda t: t["ID"]):
        title = " ".join(t["TITLE"].split())
        title = tex(title) if len(title) <= TITLE_CHARS else tex(title[:TITLE_CHARS - 1].rstrip()) + "\\ldots"
        out.append((t["ID"], f"{int(t['ID'][-5:])} {title}"))
    return out


def per_topic(run_dir):
    values, n = topic_means(run_dir, METRIC)
    if not n:
        raise SystemExit(f"{run_dir} has no metrics")
    return values


def axis_open(labels, height, xlabel, legend_columns):
    ticks = ",".join(f"{{{label}}}" for _, label in labels)
    return ["\\begin{tikzpicture}", "\\begin{axis}[",
            f"  scale only axis, width=10.5cm, height={height}, xmin=0, xmax=1, ymin=0.4, ymax={len(labels) + 0.6},",
            f"  y dir=reverse, ytick={{1,...,{len(labels)}}}, yticklabels={{{ticks}}},",
            "  yticklabel style={font=\\scriptsize}, xticklabel style={font=\\scriptsize},",
            "  xtick={0,0.2,0.4,0.6,0.8,1}, xticklabel pos=lower,",
            f"  xlabel={{{xlabel}}}, xlabel style={{font=\\footnotesize}},",
            "  xmajorgrids, ymajorgrids, grid style={black!8}, axis line style={black!25}, major tick length=0pt,",
            "  axis x line*=bottom, axis y line*=left, unbounded coords=jump, clip=false,",
            f"  legend cell align=left, legend style={{at={{(0.5,1.005)}}, anchor=south, legend columns={legend_columns}, draw=none, "
            "font=\\footnotesize, /tikz/every even column/.append style={column sep=8pt}},", "]"]


AXIS_CLOSE = ["\\end{axis}", "\\end{tikzpicture}"]


def coords(points):
    return " ".join(f"({x:.4f},{y:.3f})" if x is not None else "(nan,nan)" for x, y in points)


# The three stages of folder information: an ordinal blue ramp (validated light -> dark) plus a shape each.
FOLDER_STAGES = [("PLAIN.BASE", "Plain label", "stageA", "*", 2.7),
                 ("FLAUG.BASE", "FL-aug", "stageB", "square*", 2.4),
                 ("FWEV.BASE", "FL-ev+web", "stageC", "triangle*", 3.2)]  # (run tail, name, color, mark, size in pt)


def folder_dumbbell(setup, root, labels, caption, label):
    """Per topic, the plain query on the plain label, FL-aug and FL-ev+web, joined by a gray line."""
    series = [per_topic(os.path.join(root, f"U5.{QT_TAGS[PLOT_QT]}.{setup}.{tail}")) for tail, *_ in FOLDER_STAGES]
    span = []
    for y, (tid, _) in enumerate(labels, 1):
        vals = [s[tid] for s in series]
        span += [(min(vals), y), (max(vals), y), (None, None)]
    lines = axis_open(labels, "19.5cm", f"nDCG@5 per topic ({PLOT_QT}, plain query; mean over seeds)", 3)
    lines.append(f"\\addplot[black!30, line width=1pt, forget plot] coordinates {{{coords(span)}}};")
    for (_, name, color, mark, size), s in zip(FOLDER_STAGES, series):
        pts = [(s[tid], y) for y, (tid, _) in enumerate(labels, 1)]
        lines += [f"\\addplot[only marks, mark={mark}, mark size={size}pt, draw=white, line width=0.5pt, fill={color}] "
                  f"coordinates {{{coords(pts)}}};", f"\\addlegendentry{{{name}}}"]
    return "\n".join(["\\begin{figure}[p]", "\\centering", *lines, *AXIS_CLOSE, f"\\caption{{{caption}}}",
                      f"\\label{{{label}}}", "\\end{figure}", ""])


RERANK_COLORS = {1: "pickA", 2: "pickB", 8: "pickC"}  # categorical slots 1-3, validated all-pairs


def rerank_dumbbell(picks, labels):
    """Per topic, one row with every pick's first stage -> reranked segment: hollow = first stage, filled = reranked.
    Segments go first and markers on top, so a segment never hides another pick's marker."""
    names = dict(SETUPS)
    rows = [(tid, y) for y, (tid, _) in enumerate(labels, 1)]
    runs = [(p, *(per_topic(d) for d in pick_dirs(p, PLOT_QT))) for p in picks]
    lines = axis_open(labels, "19.5cm", f"nDCG@5 per topic ({PLOT_QT}; mean over seeds)", 2)
    for p, before, after in runs:
        seg = [pt for tid, y in rows for pt in ((before[tid], y), (after[tid], y), (None, None))]
        lines.append(f"\\addplot[{RERANK_COLORS[p['pick']]}, line width=1pt, forget plot] "
                     f"coordinates {{{coords(seg)}}};")
    for p, before, _ in runs:
        lines.append(f"\\addplot[only marks, mark=*, mark size=2.1pt, draw={RERANK_COLORS[p['pick']]}, fill=white, "
                     f"line width=0.9pt, forget plot] coordinates {{{coords([(before[t], y) for t, y in rows])}}};")
    for p, _, after in runs:
        mark = ORDER_MARK if p.get("fixes") else ""
        lines += [f"\\addplot[only marks, mark=*, mark size=2.6pt, draw=white, fill={RERANK_COLORS[p['pick']]}, "
                  f"line width=0.5pt] coordinates {{{coords([(after[t], y) for t, y in rows])}}};",
                  f"\\addlegendentry{{\\#{p['pick']} {SIDE_NAMES[p['table']]}{mark}, {pick_query(p)} query, "
                  f"{names[p['config']]}}}"]
    lines += ["\\addlegendimage{only marks, mark=*, mark size=2.1pt, draw=black!60, fill=white, line width=0.9pt}",
              "\\addlegendentry{hollow: first stage, filled: reranked}"]
    caption = (f"Reranking per topic, {PLOT_QT}: each pick's first stage (hollow) and reranked run (filled), for "
               f"picks 1, 2 and 8 of Table~\\ref{{tab:rerank{PLOT_QT}}}. {ORDER_MARK}Pick 8 is read with the order "
               "fix.")
    return "\n".join(["\\begin{figure}[p]", "\\centering", *lines, *AXIS_CLOSE, f"\\caption{{{caption}}}",
                      "\\label{fig:rerank}", "\\end{figure}", ""])


def figures(picks):
    labels = topic_labels()
    by_number = {p["pick"]: p for p in picks}
    what = "the plain query on the plain label, FL-aug and FL-ev+web (no, some and all the folder information added)"
    return {
        "f1_folder_e": folder_dumbbell("-.----.-.e", RUNS_DIR, labels,
                                       f"Per topic on ALLFL Embeddings (e), {PLOT_QT}: {what}. FL-ev+web is the "
                                       "mean over 30 seeds; the other two are one run each.", "fig:foldere"),
        "f2_folder_w": folder_dumbbell(W, ORDER_DIR, labels,
                                       f"Per topic on W, {PLOT_QT}: {what}. All three with the order fix (the only "
                                       "retrieval W's FL-ev+web was run with), mean over 30 seeds.", "fig:folderw"),
        "f3_rerank": rerank_dumbbell([by_number[n] for n in RERANK_COLORS], labels),
    }


# --- topics that fail in every run of Figure 2 ---------------------------------------------------------

HARD_TOPICS = ["T18Eval-00009", "T18Eval-00010", "T18Eval-00014", "T18Eval-00031", "T18Eval-00032"]  # the user's pick
HARD_DOCS = 4    # relevant documents listed per topic, relevance 3 first
HARD_DECOYS = 4  # non-relevant folders listed from FL-ev+web's top 5
HARD_LABEL_CHARS = 60


def seed_runs(run_dir):
    """({seed: {topic: nDCG@5}}, {seed: {topic: [folder, ...]}}) of a run with one file per seed."""
    scores, tops = {}, {}
    for path in glob.glob(os.path.join(run_dir, "Random*_TopicsFolderMetrics.json")):
        seed = int(re.search(r"Random(\d+)_", path).group(1))
        scores[seed] = {tid: v[METRIC] for tid, v in load_json(path, {}).items()}
        lists = defaultdict(list)
        with open(os.path.join(run_dir, "runs", f"Random{seed}.tsv"), encoding="utf-8") as f:
            for line in f:
                tid, fid, rank, *_ = line.split("\t")
                lists[tid].append((int(rank), fid))
        tops[seed] = {tid: [fid for _, fid in sorted(v)] for tid, v in lists.items()}
    return scores, tops


def folder_name(folder):
    """'SNC label', cut. The SNC is left out when the label already starts with it; when it is added, it stands in for
    the label's leading parent heading ('POLITICAL AFAIRS & RELATIONS: ...')."""
    snc, label = folder.get("snc") or "", " ".join((folder.get("label") or "").split())
    squeeze = lambda x: x.replace(" ", "").upper()  # noqa: E731  ('POL2-1 JointWeekas2' starts with 'POL 2-1')
    if snc and snc != "Unknown" and not squeeze(label).startswith(squeeze(snc)):
        label = f"{snc} {label.split(': ', 1)[-1]}"
    return text(label if len(label) <= HARD_LABEL_CHARS else label[:HARD_LABEL_CHARS - 1].rstrip() + "…")


def seeds_of(n):
    return f"{n} seed" + ("" if n == 1 else "s")


def surface(topic, stems):
    """The topic's own word for each key-term stem."""
    words = {}
    for w in re.findall(r"[a-z]+", f"{topic['TITLE']} {topic['DESCRIPTION']}".lower()):
        for stem in T.terms(w):
            words.setdefault(stem, w)
    return [words.get(s, s) for s in stems]


def hard_topics():
    """topic number -> LaTeX of its facts on the runs of Figure 2 (W, TD, plain query, order fix): nDCG@5 split by
    whether the seed's sample holds a relevant document, the relevant folders and documents, and the non-relevant
    folders FL-ev+web ranks in the top 5 instead."""
    items, sampled = T.samples()
    seeds = sorted(sampled)
    topics, folders = {t["ID"]: t for t in load_topics()}, load_folders()
    folder_qrels, doc_qrels = T.judged(T.QRELS), T.judged(T.DOC_QRELS)
    df = Counter(w for d in items.values() for w in T.terms(f"{d['title']} {d['summary']}"))
    df = defaultdict(float, {w: n / len(items) for w, n in df.items()})
    docs_of = defaultdict(list)
    for docno, d in items.items():
        docs_of[d["Sushi Folder"]].append(docno)
    runs = []
    for tail, name, *_ in FOLDER_STAGES:
        scores, tops = seed_runs(os.path.join(ORDER_DIR, f"U5.{QT_TAGS[PLOT_QT]}.{W}.{tail}"))
        if sorted(scores) != seeds:
            raise SystemExit(f"{tail}: its seeds are not the 30 sampled ones")
        runs.append((name, scores, tops))
    tops = runs[-1][2]  # FL-ev+web: the run whose top 20 / top 5 the tables follow
    aug = luna("hw", "folder_label_augmentation", "2_folder_context", "folders.json")["folders"]
    ev = {s: luna("web", "folder_label_augmentation_with_evidence", "2_folder_context", f"seed_{s}.json")["folders"]
          for s in seeds}
    out = {}
    for tid in HARD_TOPICS:
        ranked = T.key_terms(topics[tid], df)  # rarest first
        keys, words = set(ranked), surface(topics[tid], ranked)
        has = lambda s: bool(T.terms(s) & keys)  # noqa: E731
        indexed = lambda f, entry: f"{folders[f]['label']}. {T.desc_text(entry)}"  # noqa: E731  (as run_generator)
        rel = {f: r for f, r in folder_qrels[tid].items() if r > 0}
        rel_docs = {d: r for d, r in doc_qrels[tid].items() if r > 0}
        holds = {s for s in seeds if set(rel_docs) & sampled[s]}

        split = []
        for head, group in (("All seeds (as in Figure~\\ref{fig:folderw})", seeds),
                            ("A relevant document in the sample", sorted(holds)),
                            ("No relevant document in the sample", [s for s in seeds if s not in holds])):
            cells = [fmt(sum(sc[s].get(tid, 0.0) for s in group) / len(group), False) if group else "---"
                     for _, sc, _ in runs]
            split.append(" & ".join([head, str(len(group))] + cells) + " \\\\")
        split_tab = ["\\begin{tabular}{lrrrr}", "\\toprule",
                     " & ".join(["\\textbf{nDCG@5}", "\\textbf{Seeds}"] + [f"\\textbf{{{n}}}" for n, *_ in runs])
                     + " \\\\", "\\midrule", *split, "\\bottomrule", "\\end{tabular}"]

        rows = []
        for f in sorted(rel, key=lambda f: (-rel[f], f)):
            mine = {d for d in rel_docs if items.get(d, {}).get("Sushi Folder") == f}
            ev_seeds = sum(has(indexed(f, ev[s].get(f))) for s in seeds)
            in_top = [sum(f in tops[s].get(tid, [])[:k] for s in seeds) for k in (20, 5)]
            rows.append(" & ".join([f"\\texttt{{{f}}}", str(rel[f]), folder_name(folders[f]), str(len(docs_of[f])),
                                    str(len(mine)), str(sum(bool(mine & sampled[s]) for s in seeds)),
                                    "yes" if has(folders[f]["label"]) else "--",
                                    "yes" if has(indexed(f, aug.get(f))) else "--", str(ev_seeds or "--"),
                                    *(str(n or "--") for n in in_top)]) + " \\\\")
        folder_tab = ["\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lc>{\\raggedright\\arraybackslash}p{4.6cm}rrrccccc}",
                      "\\toprule", " & & & \\multicolumn{3}{c}{\\textbf{Documents}} & "
                      "\\multicolumn{3}{c}{\\textbf{Key term in its text}} & \\multicolumn{2}{c}{\\textbf{FL-ev+web}} \\\\",
                      "\\cmidrule(lr){4-6} \\cmidrule(lr){7-9} \\cmidrule(lr){10-11}",
                      "\\textbf{Folder} & \\textbf{Rel.} & \\textbf{Label} & all & relevant & sampled & label & FL-aug & "
                      "FL-ev+web & top 20 & top 5 \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]

        def where(d):
            it = items.get(d, {})
            found = [name for name, s in (("title", it.get("title")), ("summary", it.get("summary")),
                                          ("OCR", " ".join(it.get("ocr") or []))) if has(s)]
            return ", ".join(found) or "nowhere"

        order = sorted(rel_docs, key=lambda d: (-rel_docs[d], -sum(d in sampled[s] for s in seeds), d))
        docs = [f"\\texttt{{{d}}}, relevance {rel_docs[d]}, folder \\texttt{{{items[d]['Sushi Folder']}}}, in the sample "
                f"on {seeds_of(sum(d in sampled[s] for s in seeds))}: \\emph{{{text(items[d]['title'].strip())}}}. Key term in: "
                f"{where(d)}." for d in order[:HARD_DOCS]]
        if len(order) > HARD_DOCS:
            docs.append(f"and {len(order) - HARD_DOCS} more, in "
                        f"{len({items[d]['Sushi Folder'] for d in order[HARD_DOCS:]})} folders.")
        decoys = Counter(f for s in seeds for f in tops[s].get(tid, [])[:5] if f not in rel)
        instead = []
        for f, n in decoys.most_common(HARD_DECOYS):
            judged = {None: "not judged", 0: "judged not relevant"}[folder_qrels[tid].get(f)]
            full = [T.terms(" ".join([items[d]["title"] or "", items[d]["summary"] or "", *(items[d]["ocr"] or [])]))
                    for d in docs_of[f]]
            counts = ", ".join(f"\\emph{{{w}}} {sum(k in t for t in full)}" for k, w in zip(ranked, words))
            instead.append(f"\\texttt{{{f}}} {folder_name(folders[f])}: top 5 on {seeds_of(n)}, {judged}. Documents "
                           f"(of {len(docs_of[f])}) holding each key term: {counts}.")

        items_tex = lambda lines: ["\\begin{exlist}", *(f"\\item{{}} {x}" for x in lines), "\\end{exlist}"]  # noqa: E731
        out[str(int(tid[-5:]))] = "\n".join(
            [f"\\textit{{{text(topics[tid]['DESCRIPTION'])}}} Key terms: " + ", ".join(f"\\emph{{{w}}}" for w in words)
             + ".",
             "\\begin{center}\\footnotesize", *split_tab, "\\par\\medskip",
             "\\resizebox{\\ifdim\\width>\\textwidth\\textwidth\\else\\width\\fi}{!}{%", *folder_tab, "}",
             "\\end{center}", "\\exfield{Relevant documents}", *items_tex(docs),
             "\\exfield{Not relevant, in FL-ev+web's top 5 most often}", *items_tex(instead), ""])
    return out


# --- examples ------------------------------------------------------------------------------------------

EXAMPLE_TOPIC = "T18Eval-00036"   # Shrimp fishing policies: gains on W and e; fold B, so GEPA program A writes it
EXAMPLE_TOPIC_B = "T18Eval-00006"  # Cocoa exports: a fold-A topic, for the GEPA program B examples
EXAMPLE_FOLDER = "E99990845"      # INCO Fishing: relevant (3) to EXAMPLE_TOPIC, its own document as seed-1 evidence
EXAMPLE_SEED = 1
EXAMPLE_QT = "TD"
EXAMPLE_PICKS = {"rerank": 8, "reranklabel": 6}  # the reranking examples: a W pick and an ALLFL pick
SHOWN_CANDIDATES = 3
TOP_SHOWN = 5
LABEL_CHARS = 70
SAFE = {"≥": ">=", "≤": "<=", "→": "->", "←": "<-", "×": "x", "•": "-", "−": "-", "\u2009": " ", "\u202f": " "}


def text(s):
    """Model text -> LaTeX text that T1 fonts can set."""
    out = []
    for ch in tex(str(s)):
        if ord(ch) < 256:
            out.append(ch)
        else:
            out.append(SAFE.get(ch) or unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode() or "?")
    return "".join(out)


def example(title, fields):
    """An example block: [(field, value)], a list value joined by '; ', or one item per line if the field ends
    with '/'."""
    lines = [f"\\begin{{example}}{{{text(title)}}}"]
    shown = lambda v: text(v).replace("\n", "\\newline ")  # noqa: E731  (a TD need is title, then description)
    for name, value in fields:
        if isinstance(value, list) and name.endswith("/"):
            lines += [f"\\exfield{{{text(name[:-1])}}}", "\\begin{exlist}", *(f"\\item{{}} {shown(v)}" for v in value),
                      "\\end{exlist}"]
        else:
            value = "; ".join(str(v) for v in value) if isinstance(value, list) else value
            lines.append(f"\\exfield{{{text(name)}}} {shown(value)}\\par")
    return "\n".join(lines + ["\\end{example}", ""])


def luna(*parts):
    path = os.path.join(LUNA_ROOT, *parts)
    data = load_json(path, None)
    if data is None:
        raise SystemExit(f"{path} is missing")
    return data


def query_entry(set_dir, arm, topic):
    files = {"docs": "1_doc_folder_hip", "filing": "1_doc_folder_hip", "ct": "2_core_themes_and_related_concepts"}
    key = {"docs": "documents", "filing": "folder_label", "ct": "core_themes"}[arm]
    entry = luna(set_dir, "query_expansion", files[arm], f"{EXAMPLE_QT}.json")["topics"][topic][key]
    return entry["parsed"], entry["program"]


def query_fields(arm, parsed):
    if arm == "docs":
        return [("passages/", [parsed[k] for k in sorted(parsed)])]
    if arm == "filing":
        return [("snc_codes", parsed["snc_codes"]), ("label_text (the codes' meanings)", parsed["label_text"]),
                ("subject_terms", parsed["subject_terms"])]
    return [("core_themes", parsed["core_themes"]), ("related_concepts", parsed["related_concepts"])]


def folder_out(parsed):
    return [("core_themes", parsed["core_themes"]), ("related_concepts", parsed["related_concepts"])]


def read_grades(topic):
    grades = {}
    with open(rerank.QRELS_PATH, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4 and parts[0] == topic and int(parts[3]) > 0:
                grades[parts[2]] = int(parts[3])
    return grades


def short_label(fid, folders):
    label = " ".join((build_folder_fields(folders.get(fid, {}))["folder_label"] or "").split())
    label = label if len(label) <= LABEL_CHARS else label[:LABEL_CHARS - 1].rstrip() + "…"
    return f"{fid}: {label}"


def rerank_example(ctx, p, folders):
    root, sub = rerank.root_of(p)
    first = p["runs"][EXAMPLE_QT]
    key = f"Random{EXAMPLE_SEED}"
    ranking = rerank.first_stage(first, root)[key]
    x = ctx.inputs(ranking, [EXAMPLE_TOPIC], EXAMPLE_QT, p["documents"], EXAMPLE_SEED)[0]
    order = luna("rerank", sub, f"{first}.RRN", f"{key}.json")[EXAMPLE_TOPIC]["order"]
    before = ranking[EXAMPLE_TOPIC][:rerank.DEPTH]
    after = [before[i - 1] for i in order]
    grades = read_grades(EXAMPLE_TOPIC)
    top_n = lambda ids: [f"{short_label(f, folders)} (relevance {grades.get(f, 0)})"  # noqa: E731
                         for f in ids[:TOP_SHOWN]]
    return example(f"Example: pick {p['pick']}, topic {int(EXAMPLE_TOPIC[-5:])} ({EXAMPLE_QT}), seed {EXAMPLE_SEED}",
                   [("information_need", x["information_need"]),
                    (f"candidates (first {SHOWN_CANDIDATES} of {len(x['candidates'])})/",
                     x["candidates"][:SHOWN_CANDIDATES]),
                    ("ranking (output)", [str(i) for i in order]),
                    (f"first-stage top {TOP_SHOWN}/", top_n(before)), (f"reranked top {TOP_SHOWN}/", top_n(after))])


def examples(picks):
    """name -> LaTeX of the example shown under the prompt of that name."""
    from src.dspy_experiments.generation.generate_folder_grounded import doc_text

    topics = {t["ID"]: t for t in load_topics()}
    folders = load_folders()
    out = {}
    need = lambda t: build_query_text(topics[t], QUERY_TYPE_FIELDS[EXAMPLE_QT])  # noqa: E731
    out["topic"] = example(f"Example topic {int(EXAMPLE_TOPIC[-5:])}, {EXAMPLE_QT} (input of every query prompt)",
                           [("information_need", need(EXAMPLE_TOPIC))])
    for arm in ("docs", "filing", "ct"):
        parsed, _ = query_entry("hw", arm, EXAMPLE_TOPIC)
        out[arm] = example(f"Example output: topic {int(EXAMPLE_TOPIC[-5:])}", query_fields(arm, parsed))
        for split, topic in (("A", EXAMPLE_TOPIC), ("B", EXAMPLE_TOPIC_B)):
            parsed, program = query_entry("opt_cv", arm, topic)
            program_arm = {"docs": "docs", "filing": "filing", "ct": "core_themes"}[arm]
            if program != f"{program_arm}_{split}":
                raise SystemExit(f"{topic} {arm}: written by {program}, not program {split}")
            fields = ([("information_need", need(topic))] if topic != EXAMPLE_TOPIC else []) + query_fields(arm, parsed)
            out[f"{program_arm}_{split}"] = example(f"Example output: topic {int(topic[-5:])} (fold "
                                                    f"{'B' if split == 'A' else 'A'})", fields)
    web_topics = luna("web", "notes", "topics.json")
    out["webtopic"] = example(f"Example output: topic {int(EXAMPLE_TOPIC[-5:])}",
                              [("notes", web_topics[f"{EXAMPLE_TOPIC}|{EXAMPLE_QT}"]["notes"])])
    parsed = luna("web", "query_expansion", "2_core_themes_and_related_concepts",
                  f"{EXAMPLE_QT}.json")["topics"][EXAMPLE_TOPIC]["core_themes"]["parsed"]
    out["ctweb"] = example(f"Example output: topic {int(EXAMPLE_TOPIC[-5:])}", query_fields("ct", parsed))

    f = build_folder_fields(folders[EXAMPLE_FOLDER])
    out["folderin"] = example(f"Example folder {EXAMPLE_FOLDER} (input of every folder prompt; relevant to topic "
                              f"{int(EXAMPLE_TOPIC[-5:])})",
                              [("folder_label", f["folder_label"]), ("snc", f["snc"]),
                               ("meaning", f["parent_expanded_snc"]), ("scope_note", f["scope_note"] or "None"),
                               ("date_range", f"{f['start_date']} to {f['end_date']}")])
    hw = luna("hw", "folder_label_augmentation", "2_folder_context", "folders.json")["folders"][EXAMPLE_FOLDER]
    out["folder"] = example(f"Example output: folder {EXAMPLE_FOLDER}", folder_out(hw["parsed"]))
    for split in ("A", "B"):
        entry = luna("opt_cv", "folder_label_augmentation", "2_folder_context",
                     f"folders_{split}.json")["folders"][EXAMPLE_FOLDER]
        out[f"folder_{split}"] = example(f"Example output: folder {EXAMPLE_FOLDER}", folder_out(entry["parsed"]))
    raw = json.loads(luna("d2q", "raw.json")["folders"][EXAMPLE_FOLDER]["raw_response"])
    out["d2q"] = example(f"Example output: folder {EXAMPLE_FOLDER}",
                         [("facets", raw["facets"]), ("keywords", raw["keywords"]),
                          ("search_topics", raw["search_topics"])])
    web = luna("web", "folder_label_augmentation", "2_folder_context", "folders.json")["folders"][EXAMPLE_FOLDER]
    out["webfolder"] = example(f"Example output: label \u201c{web['web_label']}\u201d",
                               [("notes", luna("web", "notes", "folders.json")[web["web_label"]]["notes"])])
    out["folderweb"] = example(f"Example output: folder {EXAMPLE_FOLDER}", folder_out(web["parsed"]))

    ctx = rerank.Context()  # loads the collection (chdir to src/) for the documents' text and the candidates
    try:
        for set_dir, name in (("hw", "folderev"), ("web", "folderevweb")):
            entry = luna(set_dir, "folder_label_augmentation_with_evidence", "2_folder_context",
                         f"seed_{EXAMPLE_SEED}.json")["folders"][EXAMPLE_FOLDER]
            evidence = [doc_text(ctx.helper, d) for d in entry["evidence_docnos"]]
            fields = [("evidence_kind (input)", entry["evidence_source"]), ("evidence (input)/", evidence)]
            out[name] = example(f"Example: folder {EXAMPLE_FOLDER}, seed {EXAMPLE_SEED}",
                                (fields if name == "folderev" else []) + folder_out(entry["parsed"]))
        by_number = {p["pick"]: p for p in picks}
        for name, number in EXAMPLE_PICKS.items():
            out[name] = rerank_example(ctx, by_number[number], folders)
    finally:
        os.chdir(PROJECT_ROOT)
    return out


# --- prompts -------------------------------------------------------------------------------------------

def prompts():
    """name -> LaTeX of one prompt: its fields and its instruction, verbatim."""
    import src.dspy_experiments.signatures as sig
    from src.dspy_experiments.generation import web_notes

    own = lambda s: fields_tex(s) + listing(s.instructions)  # noqa: E731
    out = {"ctx": listing(CTX), "docs": own(sig.HypotheticalDocuments), "filing": own(sig.PredictFiling),
           "ct": own(sig.CoreThemes), "folder": own(sig.DescribeFolder),
           "folderev": own(sig.DescribeFolderWithEvidence),
           "d2q": own(sig.Doc2QueryFolder), "rerank": own(sig.RerankFolders),
           "reranklabel": own(sig.RerankFoldersByLabel), "webtopic": listing(web_notes.TOPIC_PROMPT),
           "webfolder": listing(web_notes.FOLDER_PROMPT),
           "ctweb": fields_tex_one(sig.CoreThemesWeb, "web_notes") + listing(sig.WEB_NOTES_QUERY),
           "folderweb": fields_tex_one(sig.DescribeFolderWeb, "web_notes") + listing(sig.WEB_NOTES_FOLDER)}
    for program in ("docs", "filing", "core_themes", "folder"):
        for split in ("A", "B"):
            out[f"{program}_{split}"] = listing(read(os.path.join(PROGRAMS_DIR, f"{program}_{split}.txt")))
    return {name: "\n".join(body) + "\n" for name, body in out.items()}


HEADER = "% Generated by src/dspy_experiments/build_best_results.py: do not edit.\n"


def main():
    cells, picks = Cells(), rerank.load_picks()
    reranked = rerank_rows(picks)
    out = {}
    for qt in QTS:
        out[f"tables/t1_query_{qt}"] = query_table(cells, qt)
        out[f"tables/t2_folder_{qt}"] = folder_table(cells, qt)
        out[f"tables/t3_rerank_{qt}"] = rerank_table(reranked[qt], qt)
        out[f"tables/t4_k5_{qt}"] = k5_table(cells, qt)
    out.update({f"figures/{name}": text for name, text in figures(picks).items()})
    out.update({f"prompts/{name}": text for name, text in prompts().items()})
    out.update({f"examples/{name}": text for name, text in examples(picks).items()})
    out.update({f"hard/{name}": text for name, text in hard_topics().items()})
    for name, body in out.items():
        write(os.path.join(OUT_DIR, f"{name}.tex"), HEADER + body)
    kinds = sorted({name.split("/")[0] for name in out})
    print(", ".join(f"{sum(n.startswith(k + '/') for n in out)} {k}" for k in kinds)
          + f" -> {os.path.relpath(OUT_DIR, PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
