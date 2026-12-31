"""LaTeX fragments for the storyline report (reports/llm_storyline/main.tex): every results table and the prompts.

Writes reports/llm_storyline/tables/<name>.tex, one per table or chart, and reports/llm_storyline/prompts.tex,
the appendix: every prompt behind a reported run, verbatim, read from signatures.py, web_notes.py and the GEPA
programs under data/llm_calls_luna/programs/.

Tables: nDCG@5, each cell the mean over seeds of the per-seed mean over the 45 topics (build_luna_tables.Runs),
3 decimals, bold the row maximum, no shading. Rows are T, TD and TDN blocks of the six CONFIGS; a row or column
with no run is left out. ColBERT rows keep build_luna_tables' dagger and footnote.

The summary table also tests the steps against each other (STEP_TESTS): per query type, the best cell of one step
against the best cell of the other, Wilcoxon signed-rank over the 45 topics (per-topic mean over seeds), Holm over
all the tests (compare_query_sets' helpers, as the compare_*.py reports).

Usage (project root):
  python3 -m src.dspy_experiments.build_storyline_tables
  cd reports/llm_storyline && latexmk -pdf main.tex
"""
import json
import os
import typing
from dataclasses import dataclass

from src.dspy_experiments.build_luna_tables import QT_TAGS, Runs
from src.dspy_experiments.common import CTX, LUNA_ROOT, PROJECT_ROOT
from src.dspy_experiments.stats import ALPHA, holm, paired, topic_means

METRIC = "ndcg_cut_5"
RUNS_DIR = os.path.join(PROJECT_ROOT, "all_runs_luna_untuned")
RERANK_DIR = os.path.join(PROJECT_ROOT, "runs_not_covered/all_runs_luna_rerank")
OUT_DIR = os.path.join(PROJECT_ROOT, "reports", "llm_storyline")
PROGRAMS_DIR = os.path.join(LUNA_ROOT, "programs")

QTS = ["T", "TD", "TDN"]
CONFIGS = ["W.TOFS.-.-", "W.TOFS.-.c", "W.TOFS.s---2.c", "-.----.-.b", "-.----.-.c", "-.----.-.e"]
COLBERT_ROWS = {"W.TOFS.-.-", "W.TOFS.-.c", "W.TOFS.s---2.c", "-.----.-.c"}
COLBERT_NOTE = ("$^\\dagger$ColBERT reads only 32 query tokens: in T and TD it sees the query and the start of an "
                "expansion, in TDN not even the whole query.")
IN_SAMPLE_NOTE = "$^\\ddagger$In-sample: the prompt was optimized on all 45 evaluation topics (an upper bound)."


def tex(s):
    """Plain text -> LaTeX text."""
    out = []
    for ch in s:
        out.append({"\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_",
                    "{": "\\{", "}": "\\}", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}",
                    "’": "'", "‘": "`", "“": "``", "”": "''", "—": "---", "–": "--", "…": "\\ldots{}"}.get(ch, ch))
    return "".join(out)


def code(config):
    return f"\\texttt{{{config.replace('-', '{-}')}}}"


# --- tables --------------------------------------------------------------------------------------------

@dataclass
class Col:
    group: str  # top header; consecutive columns with the same group and a sub-header share it
    tail: str  # '<table>.<column>[<set suffix>]' of the run behind it
    sub: str = ""
    prefix: str = "U5"
    insample: bool = False
    ref: bool = False  # a reference repeated from an earlier step: a row needs a run outside these


def fmt(value, bold):
    return "---" if value is None else (f"\\textbf{{{value:.3f}}}" if bold else f"{value:.3f}")


def mean_of(runs, name):
    stat = runs.stat(name)
    return None if stat is None else stat[0]


def header_rows(cols, first):
    """Header lines: one row, or a group row with \\cmidrules over a sub-header row."""
    mark = lambda c: "$^\\ddagger$" if c.insample else ""  # noqa: E731
    if not any(c.sub for c in cols):
        return [f"{first} & " + " & ".join(f"\\textbf{{{c.group}}}{mark(c)}" for c in cols) + " \\\\"]
    groups = []
    for c in cols:
        if groups and c.sub and groups[-1][1][0].sub and groups[-1][0] == c.group:
            groups[-1][1].append(c)
        else:
            groups.append((c.group, [c]))
    top, rules, sub, j = [], [], [], 3
    for name, members in groups:
        if members[0].sub:
            top.append(f"\\multicolumn{{{len(members)}}}{{c}}{{\\textbf{{{name}}}}}")
            rules.append(f"\\cmidrule(lr){{{j}-{j + len(members) - 1}}}")
            sub.extend(c.sub + mark(c) for c in members)
        else:
            top.append(f"\\textbf{{{name}}}{mark(members[0])}")
            sub.append("")
        j += len(members)
    return [f"{first} & " + " & ".join(top) + " \\\\", " ".join(rules), " & & " + " & ".join(sub) + " \\\\"]


def float_table(label, caption, tabular, notes):
    lines = ["\\begin{table}[htbp]", "\\centering", "\\footnotesize", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\resizebox{\\ifdim\\width>\\textwidth\\textwidth\\else\\width\\fi}{!}{%", *tabular, "}"]
    lines += [f"\\par\\smallskip{{\\scriptsize\\raggedright {note}\\par}}" for note in notes]
    return "\n".join(lines + ["\\end{table}", ""])


def grid(runs, cols, label, caption, configs=CONFIGS):
    """Rows: T/TD/TDN blocks of `configs`; bold the row maximum (as printed, so ties are all bold)."""
    run = lambda qt, cfg, c: f"{c.prefix}.{QT_TAGS[qt]}.{cfg}.{c.tail}"  # noqa: E731
    cols = [c for c in cols if any(runs.stat(run(qt, cfg, c)) for qt in QTS for cfg in configs)]
    body, shown = [], set()
    for qt in QTS:
        rows = []
        for cfg in configs:
            values = [mean_of(runs, run(qt, cfg, c)) for c in cols]
            if all(v is None for v, c in zip(values, cols) if not c.ref):
                continue
            best = max(round(v, 3) for v in values if v is not None)
            dagger = "$^\\dagger$" if cfg in COLBERT_ROWS else ""
            cells = [fmt(v, v is not None and round(v, 3) == best) for v in values]
            rows.append(f"{qt if not rows else ''} & {code(cfg)}{dagger} & " + " & ".join(cells) + " \\\\")
            shown.add(cfg)
        if rows:
            body += (["\\midrule"] if body else []) + rows
    tabular = [f"\\begin{{tabular}}{{ll{'r' * len(cols)}}}", "\\toprule", *header_rows(cols, "& \\textbf{Config}"),
               "\\midrule", *body, "\\bottomrule", "\\end{tabular}"]
    notes = ([COLBERT_NOTE] if shown & COLBERT_ROWS else []) + ([IN_SAMPLE_NOTE] if any(c.insample for c in cols)
                                                               else [])
    return float_table(label, caption, tabular, notes)


def baseline(runs):
    """Rows the configurations, columns T/TD/TDN; bold the best configuration per query type."""
    values = {(cfg, qt): mean_of(runs, f"U5.{QT_TAGS[qt]}.{cfg}.PLAIN.BASE") for cfg in CONFIGS for qt in QTS}
    best = {qt: max(round(values[cfg, qt], 3) for cfg in CONFIGS) for qt in QTS}
    dagger = lambda cfg: "$^\\dagger$" if cfg in COLBERT_ROWS else ""  # noqa: E731
    body = [f"{code(cfg)}{dagger(cfg)} & "
            + " & ".join(fmt(values[cfg, qt], round(values[cfg, qt], 3) == best[qt]) for qt in QTS) + " \\\\"
            for cfg in CONFIGS]
    tabular = ["\\begin{tabular}{lrrr}", "\\toprule", "\\textbf{Config} & \\textbf{T} & \\textbf{TD} & \\textbf{TDN} \\\\",
               "\\midrule", *body[:3], "\\midrule", *body[3:], "\\bottomrule", "\\end{tabular}"]
    return float_table("tab:baseline", "Plain query, plain folder label. Bold: best configuration per query type.",
                       tabular, [COLBERT_NOTE])


def hw_cv_all(group, tail_col, side):
    """A query column under the three query sets: hand-written, GEPA cross-validated, GEPA on all topics."""
    return [Col(group, f"{side}.{tail_col}", "HW"), Col(group, f"{side}.{tail_col}.QCV", "CV"),
            Col(group, f"{side}.{tail_col}.QALL", "ALL", insample=True)]


BASE = Col("Base", "PLAIN.BASE", ref=True)
EXPANSIONS = [("DOC", "DOC"), ("FL", "FL"), ("DOC+FL", "DOCFL"), ("CT", "CT")]


def tables(runs):
    t = {"t02_baseline": baseline(runs)}
    t["t03_query_aug"] = grid(runs, [BASE] + [Col(h, f"PLAIN.{c}") for h, c in EXPANSIONS], "tab:queryaug",
                              "Query augmentation on the plain folder label.")
    t["t04_flaug"] = grid(runs, [BASE, Col("FL-aug", "FLAUG.BASE")]
                          + [Col("+" + h, f"FLAUG.{c}") for h, c in EXPANSIONS[1:]], "tab:flaug",
                          "Folder label augmented from its classification (FL-aug).")
    t["t05_flev"] = grid(runs, [BASE, Col("FL-ev", "FLEV.BASE"), Col("+FL", "FLEV.FL"), Col("+CT", "FLEV.CT")],
                         "tab:flev", "Folder label augmented with document evidence (FL-ev), one index per seed.")
    t["t05b_flev_k5"] = grid(runs, [Col(h, f"FLEV.{c}", s, prefix=p)
                                    for h, c in (("FL-ev", "BASE"), ("+FL", "FL"), ("+CT", "CT"))
                                    for s, p in (("U5", "U5"), ("K5", "K5"))],
                             "tab:flevk5", "FL-ev grounded in the uniform (U5) or the uneven (K5) sample.")
    for side, head, label in (("PLAIN", None, "plain"), ("FLAUG", "FL-aug", "flaug"), ("FLEV", "FL-ev", "flev")):
        cols = [BASE] + ([Col(head, f"{side}.BASE")] if head else [])
        prefix = "" if side == "PLAIN" else "+"
        for h, c in EXPANSIONS:
            cols += hw_cv_all(prefix + h, c, side)
        name = {"PLAIN": "the plain folder label", "FLAUG": "FL-aug", "FLEV": "FL-ev"}[side]
        t[f"t06_gepa_query_{label}"] = grid(runs, cols, f"tab:gepaq{label}",
                                            f"GEPA-optimized query prompts on {name}: hand-written (HW), "
                                            "cross-validated (CV) and all-topics (ALL) query text.")
    cols = [BASE]
    for h, c in [("Plain query", "BASE")] + [("+" + h, c) for h, c in EXPANSIONS[1:]]:
        cols += [Col(h, f"{side}.{c}", s, insample=s == "ALL")
                 for side, s in (("FLAUG", "FL-aug"), ("FLOPTCV", "CV"), ("FLOPTALL", "ALL"))]
    t["t07_gepa_folder"] = grid(runs, cols, "tab:gepaf",
                                "GEPA-optimized folder prompt: FL-aug against the cross-validated (CV) and "
                                "all-topics (ALL) instructions; hand-written queries.")
    for col, head, label in (("BASE", "plain query", "plain"), ("FL", "+FL", "fl"), ("CT", "+CT", "ct")):
        cols = [BASE, Col("FL-aug", f"FLAUG.{col}", ref=True)] + [Col(h, f"{side}.{col}") for h, side in
                                                         (("D2Q", "FDQ"), ("D2Q+K", "FDQK"), ("D2Q+F", "FDQF"),
                                                          ("D2Q+K+F", "FDQKF"))]
        t[f"t08_d2q_{label}"] = grid(runs, cols, f"tab:d2q{label}", f"Doc2Query folder text, {head}.")
    t["t09_web_folder"] = grid(runs, [BASE, Col("FL-aug", "FLAUG.BASE", ref=True), Col("FL-web", "FW.BASE"),
                                      Col("+FL", "FW.FL"), Col("+CT", "FW.CT")], "tab:webf",
                               "Folder text written with web notes (FL-web); hand-written queries.")
    t["t09_web_query"] = grid(runs, [Col(head, f"{side}.CT{suffix}", sub)
                                     for side, head in (("PLAIN", "Plain label"), ("FLAUG", "FL-aug"),
                                                        ("FLEV", "FL-ev"), ("FW", "FL-web"))
                                     for suffix, sub in (("", "HW"), (".QWEB", "WEB"))], "tab:webq",
                              "Core Themes query (CT) written without (HW) or with (WEB) web notes, per folder side.")
    return t


# --- reranking -----------------------------------------------------------------------------------------

SIDE_NAMES = {"PLAIN": "Plain label", "FLAUG": "FL-aug", "FLWEB": "FL-web", "FLEV": "FL-ev"}
QUERY_NAMES = {"BASE": "plain", "DOCFL": "+DOC+FL", "CT": "+CT", "FL": "+FL"}


def load_picks():
    with open(os.path.join(LUNA_ROOT, "rerank_picks.json"), encoding="utf-8") as f:
        return json.load(f)["picks"]


def pick_query(p):
    return QUERY_NAMES[p["column"]] + (" (web)" if p["query_set"] == "web" else "")


def rerank_table(runs, reranked):
    body = []
    for p in load_picks():
        cells = []
        for qt in QTS:
            first, after = mean_of(runs, p["runs"][qt]), mean_of(reranked, p["runs"][qt] + ".RRN")
            top = max(round(v, 3) for v in (first, after) if v is not None)
            cells += [fmt(v, v is not None and round(v, 3) == top) for v in (first, after)]
        dagger = "$^\\dagger$" if p["config"] in COLBERT_ROWS else ""
        body.append(f"{p['pick']} & {SIDE_NAMES[p['table']]} & {code(p['config'])}{dagger} & {pick_query(p)} & "
                    + " & ".join(cells) + " \\\\")
    tabular = ["\\begin{tabular}{rlllrrrrrr}", "\\toprule",
               "& & & & \\multicolumn{2}{c}{\\textbf{T}} & \\multicolumn{2}{c}{\\textbf{TD}} & "
               "\\multicolumn{2}{c}{\\textbf{TDN}} \\\\",
               "\\cmidrule(lr){5-6} \\cmidrule(lr){7-8} \\cmidrule(lr){9-10}",
               "\\textbf{\\#} & \\textbf{Folder side} & \\textbf{Config} & \\textbf{Query} & 1st & RR & 1st & RR & "
               "1st & RR \\\\", "\\midrule", *body, "\\bottomrule", "\\end{tabular}"]
    return float_table("tab:rerank", "LLM listwise reranking of the top 20: first stage (1st) against reranked (RR). "
                       "Bold: the better of each pair.", tabular, [COLBERT_NOTE])


# --- summary -------------------------------------------------------------------------------------------

def cv_query(side, cols):
    return [(f"{side}.{c}.QCV", f"{SIDE_NAMES.get(side, side)} +{h} (CV query)") for h, c in cols]


# stage -> its own cells: [(run tail, how the winner is named)]; GEPA counts with cross-validated text only.
STAGES = [
    ("Baseline", [("PLAIN.BASE", "plain query")]),
    ("Query aug", [(f"PLAIN.{c}", f"+{h} query") for h, c in EXPANSIONS]),
    ("FL-aug", [("FLAUG.BASE", "FL-aug")] + [(f"FLAUG.{c}", f"FL-aug +{h}") for h, c in EXPANSIONS[1:]]),
    ("FL-ev", [("FLEV.BASE", "FL-ev"), ("FLEV.FL", "FL-ev +FL"), ("FLEV.CT", "FL-ev +CT")]),
    ("GEPA query", cv_query("PLAIN", EXPANSIONS) + cv_query("FLAUG", EXPANSIONS) + cv_query("FLEV", EXPANSIONS)),
    ("GEPA folder", [("FLOPTCV.BASE", "FL-opt CV")] + [(f"FLOPTCV.{c}", f"FL-opt CV +{h}")
                                                         for h, c in EXPANSIONS[1:]]),
    ("D2Q", [(f"{side}.{c}", f"{h}{q}") for side, h in (("FDQ", "D2Q"), ("FDQK", "D2Q+K"), ("FDQF", "D2Q+F"),
                                                        ("FDQKF", "D2Q+K+F"))
             for c, q in (("BASE", ""), ("FL", " +FL"), ("CT", " +CT"))]),
    ("Web", [("FW.BASE", "FL-web"), ("FW.FL", "FL-web +FL"), ("FW.CT", "FL-web +CT")]
     + [(f"{side}.CT.QWEB", f"{name} +CT (web query)") for side, name in
        (("PLAIN", "Plain label"), ("FLAUG", "FL-aug"), ("FLEV", "FL-ev"), ("FW", "FL-web"))]),
]

def best_per_stage(runs, reranked):
    """stage -> qt -> (value, config, what, run directory)"""
    out = {}
    for stage, cells in STAGES:
        out[stage] = {}
        for qt in QTS:
            names = [(f"U5.{QT_TAGS[qt]}.{cfg}.{tail}", cfg, what) for cfg in CONFIGS for tail, what in cells]
            found = [(mean_of(runs, name), cfg, what, os.path.join(RUNS_DIR, name)) for name, cfg, what in names]
            out[stage][qt] = max((f for f in found if f[0] is not None), key=lambda f: f[0])
    out["Rerank"] = {qt: max(((mean_of(reranked, p["runs"][qt] + ".RRN"), p["config"],
                               f"#{p['pick']} {SIDE_NAMES[p['table']]} {pick_query(p)}",
                               os.path.join(RERANK_DIR, p["runs"][qt] + ".RRN")) for p in load_picks()),
                             key=lambda f: f[0]) for qt in QTS}
    return out


# (step, the step it is tested against), in the order the summary table lists them under the step
STEP_TESTS = [("Query aug", "Baseline"), ("FL-aug", "Query aug"), ("FL-aug", "Baseline"), ("FL-ev", "FL-aug"),
              ("GEPA query", "FL-ev"), ("GEPA folder", "FL-aug"), ("D2Q", "Baseline"), ("Web", "FL-ev"),
              ("Web", "FL-aug"), ("Web", "Baseline"), ("Rerank", "Web"), ("Rerank", "Baseline")]


def step_tests(best):
    """(step, against, qt) -> (mean difference, wins, ties, losses, Holm-adjusted p) of the two best cells."""
    keys = [(a, b, qt) for a, b in STEP_TESTS for qt in QTS]
    raw = [paired(topic_means(best[a][qt][3], METRIC)[0], topic_means(best[b][qt][3], METRIC)[0])
           for a, b, qt in keys]
    adjusted = holm([r[4] for r in raw])
    return {k: (*r[:4], p) for k, r, p in zip(keys, raw, adjusted)}


def test_line(against, result):
    d, _, _, _, p = result
    verdict = "n.s." if p >= ALPHA else "\\textbf{wins}" if d > 0 else "\\textbf{loses}"
    p_text = "p<0.001" if p < 0.001 else f"p={p:.3f}"
    return f"vs {against}: ${d:+.3f}$, ${p_text}$ {verdict}"


BAR_COLORS = {"T": "barT", "TD": "barTD", "TDN": "barTDN"}


def summary_chart(best):
    stages = list(best)
    coords = ",".join(f"{{{s}}}" for s in stages)
    plots = [f"\\addplot[fill={BAR_COLORS[qt]}, draw=none] coordinates {{"
             + " ".join(f"({{{s}}},{best[s][qt][0]:.4f})" for s in stages) + f"}};" for qt in QTS]
    return "\n".join([
        "\\begin{figure}[htbp]", "\\centering", "\\begin{tikzpicture}", "\\begin{axis}[",
        "  ybar=1.5pt, bar width=6pt, width=\\textwidth, height=6.5cm, ymin=0, ymax=0.42, enlarge x limits=0.07,",
        f"  symbolic x coords={{{coords}}}, xtick=data, x tick label style={{rotate=30, anchor=east, font=\\footnotesize}},",
        "  ylabel={best nDCG@5}, ylabel style={font=\\footnotesize}, yticklabel style={font=\\footnotesize, "
        "/pgf/number format/fixed, /pgf/number format/precision=2},",
        "  ymajorgrids, grid style={black!12}, axis x line*=bottom, axis y line*=left,",
        "  legend style={at={(0.02,0.98)}, anchor=north west, font=\\footnotesize, draw=none, legend columns=3},",
        "  legend image code/.code={\\draw[#1] (0cm,-0.1cm) rectangle (0.25cm,0.12cm);},", "]",
        *plots, "\\legend{T, TD, TDN}", "\\end{axis}", "\\end{tikzpicture}",
        "\\caption{Best nDCG@5 of each step, over the six configurations and the step's own columns "
        "(GEPA: cross-validated text only).}", "\\label{fig:progression}", "\\end{figure}", ""])


def summary_table(best, tests):
    body = []
    for stage, per_qt in best.items():
        cells = []
        for qt in QTS:
            v, cfg, what, _ = per_qt[qt]
            lines = [f"\\textbf{{{v:.3f}}} {{\\scriptsize {code(cfg)}}}", f"{{\\scriptsize {tex(what)}}}"]
            lines += [f"{{\\scriptsize {test_line(b, tests[a, b, qt])}}}" for a, b in STEP_TESTS if a == stage]
            cells.append("\\newline".join(lines))
        body += (["\\addlinespace[4pt]"] if body else []) + [f"{stage} & " + " & ".join(cells) + " \\\\"]
    tabular = ["\\begin{tabular}{l" + ">{\\raggedright\\arraybackslash}p{4.4cm}" * 3 + "}", "\\toprule",
               "\\textbf{Step} & \\textbf{T} & \\textbf{TD} & \\textbf{TDN} \\\\", "\\midrule", *body,
               "\\bottomrule", "\\end{tabular}"]
    note = (f"\\textit{{vs}}: the difference to the other step's best cell for the same query type, and its Wilcoxon "
            f"signed-rank test over the 45 topics (per-topic nDCG@5, mean over seeds; two-sided, Holm over the "
            f"{len(tests)} tests). \\textbf{{wins}} / \\textbf{{loses}}: $p<{ALPHA}$ after Holm; n.s.: not "
            f"significant. Each best cell is picked on the same 45 topics, so a win is optimistic.")
    return float_table("tab:summary", "The best cell of each step: value, configuration and column, tested against "
                       "the steps it builds on.", tabular, [note])


# --- prompts appendix ----------------------------------------------------------------------------------

def type_text(annotation):
    if typing.get_origin(annotation) is typing.Literal:
        args = typing.get_args(annotation)
        return f"SNC code, {len(args)} allowed" if len(args) > 8 else " | ".join(args)
    if typing.get_origin(annotation) is list:
        inner = typing.get_args(annotation)[0]
        return f"list of {type_text(inner)}"
    return getattr(annotation, "__name__", str(annotation))


def fields_tex(signature):
    lines = []
    for kind, fields in (("in", signature.input_fields), ("out", signature.output_fields)):
        for name, field in fields.items():
            desc = (field.json_schema_extra or {}).get("desc", "")
            desc = "" if desc.startswith("${") else f": {tex(desc)}"
            lines.append(f"  \\item[\\textsf{{{kind}}}] \\texttt{{{tex(name)}}} "
                         f"({tex(type_text(field.annotation))}){desc}")
    return ["\\begin{fields}", *lines, "\\end{fields}"]


def listing(text):
    return ["\\begin{lstlisting}", text.strip("\n"), "\\end{lstlisting}"]


def prompt_section(title, label, used_in, body):
    return [f"\\subsection{{{title}}}", f"\\label{{{label}}}", f"\\textit{{Used in:}} {used_in}", "", *body, ""]


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def prompts():
    import src.dspy_experiments.signatures as sig
    from src.dspy_experiments.generation import web_notes

    out = ["% Generated by src/dspy_experiments/build_storyline_tables.py: do not edit.",
           "\\section{Hand-written prompts}", "\\label{app:prompts}", ""]
    out += prompt_section("Collection context", "pr:ctx", "every prompt (input \\texttt{collection\\_context})",
                          listing(CTX))
    hand = [
        ("HyDE documents (DOC)", "pr:docs", sig.HypotheticalDocuments,
         "\\S\\ref{sec:queryaug} (DOC, DOC+FL) and every later DOC column"),
        ("Filing (FL)", "pr:filing", sig.PredictFiling,
         "\\S\\ref{sec:queryaug} (FL, DOC+FL) and every later FL column"),
        ("Core Themes (CT)", "pr:ct", sig.CoreThemes, "\\S\\ref{sec:queryaug} (CT) and every later CT column"),
        ("Folder description (FL-aug)", "pr:folder", sig.DescribeFolder, "\\S\\ref{sec:flaug}"),
        ("Folder description with evidence (FL-ev)", "pr:folderev", sig.DescribeFolderWithEvidence,
         "\\S\\ref{sec:flev}; folders with no evidence use \\ref{pr:folder}"),
    ]
    for title, label, signature, used in hand:
        out += prompt_section(title, label, used, fields_tex(signature) + listing(signature.instructions))

    out += ["\\section{GEPA-optimized prompts}", "\\label{app:gepa}", ""]
    arms = [("docs", "HyDE documents", "pr:docs"), ("filing", "Filing", "pr:filing"),
            ("core_themes", "Core Themes", "pr:ct")]
    for arm, name, base in arms:
        for split in ("A", "B", "ALL"):
            used = ("\\S\\ref{sec:gepaq}, fold " + ("B" if split == "A" else "A") + " topics" if split != "ALL"
                    else "\\S\\ref{sec:gepaq}, all topics (in-sample)")
            text = read(os.path.join(PROGRAMS_DIR, f"{arm}_{split}.txt"))
            out += prompt_section(f"GEPA {name}, program {split}", f"pr:{arm}{split}", used,
                                  [f"Fields as in \\ref{{{base}}}.", ""] + listing(text))
    for split in ("A", "B", "ALL"):
        used = ("\\S\\ref{sec:gepaf} (CV), fold " + ("B" if split == "A" else "A") + " topics" if split != "ALL"
                else "\\S\\ref{sec:gepaf} (ALL, in-sample)")
        out += prompt_section(f"GEPA folder description, program {split}", f"pr:folder{split}", used,
                              ["Fields as in \\ref{pr:folder}.", ""]
                              + listing(read(os.path.join(PROGRAMS_DIR, f"folder_{split}.txt"))))

    out += ["\\section{Doc2Query, web and reranking prompts}", "\\label{app:later}", ""]
    out += prompt_section("Doc2Query folder text (D2Q)", "pr:d2q",
                          "\\S\\ref{sec:d2q}; N is set per run so the search topics are as long as FL-aug's text "
                          "(6--25). D2Q indexes the search topics; +K adds the keywords, +F the facets.",
                          fields_tex(sig.Doc2QueryFolder) + listing(sig.Doc2QueryFolder.instructions))
    out += prompt_section("Web notes for a topic", "pr:webtopic",
                          "\\S\\ref{sec:web} (WEB query text); OpenAI Responses API with web search, not DSPy",
                          listing(web_notes.TOPIC_PROMPT))
    out += prompt_section("Web notes for a folder label", "pr:webfolder",
                          "\\S\\ref{sec:web} (FL-web); OpenAI Responses API with web search, not DSPy",
                          listing(web_notes.FOLDER_PROMPT))
    out += prompt_section("Core Themes with web notes", "pr:ctweb", "\\S\\ref{sec:web} (WEB query text)",
                          ["The instruction of \\ref{pr:ct}, then the paragraph below; one more input field:",
                           *fields_tex_one(sig.CoreThemesWeb, "web_notes")] + listing(sig.WEB_NOTES_QUERY))
    out += prompt_section("Folder description with web notes", "pr:folderweb", "\\S\\ref{sec:web} (FL-web)",
                          ["The instruction of \\ref{pr:folder}, then the paragraph below; one more input field:",
                           *fields_tex_one(sig.DescribeFolderWeb, "web_notes")] + listing(sig.WEB_NOTES_FOLDER))
    out += prompt_section("Reranking, with documents", "pr:rerank",
                          "\\S\\ref{sec:rerank}, first stages that searched the sampled documents (\\texttt{W.TOFS})",
                          fields_tex(sig.RerankFolders) + listing(sig.RerankFolders.instructions))
    out += prompt_section("Reranking, by label", "pr:reranklabel",
                          "\\S\\ref{sec:rerank}, all-folder-label first stages",
                          fields_tex(sig.RerankFoldersByLabel) + listing(sig.RerankFoldersByLabel.instructions))
    return "\n".join(out) + "\n"


def fields_tex_one(signature, name):
    lines = fields_tex(signature)
    return [lines[0], *[ln for ln in lines[1:-1] if f"\\texttt{{{tex(name)}}}" in ln], lines[-1]]


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    runs, reranked = Runs(RUNS_DIR, METRIC), Runs(RERANK_DIR, METRIC)
    out = tables(runs)
    out["t10_rerank"] = rerank_table(runs, reranked)
    best = best_per_stage(runs, reranked)
    out["t11_summary_chart"] = summary_chart(best)
    out["t11_summary_best"] = summary_table(best, step_tests(best))
    for name, text in out.items():
        write(os.path.join(OUT_DIR, "tables", f"{name}.tex"), text)
    write(os.path.join(OUT_DIR, "prompts.tex"), prompts())
    print(f"{len(out)} tables and prompts.tex -> {os.path.relpath(OUT_DIR, PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
