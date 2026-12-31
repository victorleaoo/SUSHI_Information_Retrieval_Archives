"""reports/dissertation_plan.md §3, day 1: which topics improve, which don't, and why.

Per topic and query type, on the fixed configurations (STEPS): nDCG@5 at each step (mean over seeds), R@20, and
the share of seeds with a relevant folder in the top 20 / top 5; joined with what the topic's relevant folders
are like: how often the 5-per-box sample gives them their own documents (FL-ev's evidence_source over the 30
seeds) and how much of the topic's wording their catalogue label shares. Topics are grouped, and every final
ranking classified, by the thresholds below, fixed before the first look at the output. The hard topics (always
fail, partial, or a failing final W ranking) get a dossier: their relevant documents (document qrels) and whether
the sample holds them, the share of the topic's key terms each folder text carries, and what the final ranking
puts first instead (judged 0 or never judged).

Writes reports/analysis/day1_topics.md (tables to read) and day1_topics.csv (topic x query type x step).

Usage (project root): python3 -m src.dspy_experiments.analysis.topics
"""
import csv
import glob
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np
import scipy.stats as st
from nltk.stem import PorterStemmer

from src.dspy_experiments.build_luna_tables import QT_TAGS, TOPIC_IDS
from src.dspy_experiments.common import LUNA_ROOT, PROJECT_ROOT, evidence_path, load_folders, load_sample, load_topics
from src.dspy_experiments.stats import EPS, topic_means

MAIN = os.path.join(PROJECT_ROOT, "all_runs_luna_untuned")
RR = os.path.join(PROJECT_ROOT, "runs_not_covered/all_runs_luna_rerank")
OUT = os.path.join(PROJECT_ROOT, "reports", "analysis")
QRELS = os.path.join(PROJECT_ROOT, "qrels", "formal-folder-qrel.txt")
W, E, B = "W.TOFS.s---2.c", "-.----.-.e", "-.----.-.b"
# config -> [(step, run tail, root)]; a reranked step names its first stage in RR_OF
STEPS = {
    W: [("Base", "PLAIN.BASE", MAIN), ("+CT", "PLAIN.CT", MAIN), ("FL-aug", "FLAUG.BASE", MAIN),
        ("FL-aug+CT", "FLAUG.CT", MAIN), ("FW", "FW.BASE", MAIN), ("FW+CT", "FW.CT", MAIN),
        ("RR Base", "PLAIN.BASE.RRN", RR), ("RR FL-aug", "FLAUG.BASE.RRN", RR), ("RR FW", "FW.BASE.RRN", RR)],
    E: [("Base", "PLAIN.BASE", MAIN), ("+CT", "PLAIN.CT", MAIN), ("FL-aug", "FLAUG.BASE", MAIN),
        ("FL-aug+CT", "FLAUG.CT", MAIN), ("FL-ev", "FLEV.BASE", MAIN), ("FL-ev+CT", "FLEV.CT", MAIN),
        ("FL-ev+webCT", "FLEV.CT.QWEB", MAIN), ("FW", "FW.BASE", MAIN), ("FW+CT", "FW.CT", MAIN),
        ("RR FL-ev", "FLEV.BASE.RRN", RR), ("RR FL-ev+webCT", "FLEV.CT.QWEB.RRN", RR)],
    B: [("Base", "PLAIN.BASE", MAIN), ("+CT", "PLAIN.CT", MAIN), ("FL-aug", "FLAUG.BASE", MAIN),
        ("FL-aug+CT", "FLAUG.CT", MAIN), ("FL-ev", "FLEV.BASE", MAIN), ("FL-ev+CT", "FLEV.CT", MAIN),
        ("FW", "FW.BASE", MAIN), ("FW+CT", "FW.CT", MAIN), ("RR FW+CT", "FW.CT.RRN", RR)],
}
RR_OF = {"RR Base": "Base", "RR FL-aug": "FL-aug", "RR FW": "FW", "RR FL-ev": "FL-ev",
         "RR FL-ev+webCT": "FL-ev+webCT", "RR FW+CT": "FW+CT"}
# the step each step builds on (what "hurt by" compares with)
REF = {"+CT": "Base", "FL-aug": "Base", "FL-aug+CT": "FL-aug", "FL-ev": "FL-aug", "FL-ev+CT": "FL-ev",
       "FL-ev+webCT": "FL-ev+CT", "FW": "FL-aug", "FW+CT": "FW", **RR_OF}
FINAL = {W: "RR FW", E: "FL-ev+webCT", B: "RR FW+CT"}  # each config's best step in the storyline

# Thresholds on topic-level nDCG@5 (mean over T, TD, TDN), fixed before the first look.
ALWAYS_FAIL = 0.10  # below this at every step of every fixed config
SOLVED = 0.30       # the baseline already reaches it (W)
FIXED_BY = 0.15     # a step adds at least this over the step it builds on
HURT = -0.10        # a step loses at least this
OK = 0.10           # a final ranking at or above this is not a failure
RECALL_SHARE = 0.5  # below this share of seeds with a relevant folder in the top 20: a recall failure
# Catch-all folders: no classification, a top-level code alone (POL, INCO, ...), or the general political
# reports (POL 2 General Reports & Statistics, POL 2-1 Joint Weekas, POL 15-1 Head of State)
CATCH_ALL = {"POL 2", "POL 2-1", "POL 15-1"}


def catch_all(snc):
    return snc == "Unknown" or " " not in snc.strip() or snc in CATCH_ALL

STOP = set("a an and are as at be by for from has have in is it its of on or that the their this to was were "
           "with which who what when where how documents document find describe about any one more other such "
           "these those also not but into than then there they them can may might should would could will "
           "relevant information records".split())
_stem = PorterStemmer().stem


def terms(text):
    return {_stem(w) for w in re.findall(r"[a-z]+", (text or "").lower()) if len(w) > 2 and w not in STOP}


def qrels():
    rel = defaultdict(dict)
    with open(QRELS, encoding="utf-8") as f:
        for line in f:
            tid, _, fid, r = line.split()
            if int(r) > 0:
                rel[tid][fid] = int(r)
    return rel


def own_share():
    """folder -> share of the seeds whose sample gives it its own documents (FL-ev evidence_source 'own')."""
    paths = sorted(glob.glob(os.path.dirname(evidence_path(os.path.join(LUNA_ROOT, "hw"), 1)) + "/seed_*.json"))
    counts = Counter()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            counts.update(fid for fid, r in json.load(f)["folders"].items() if r.get("evidence_source") == "own")
    return {fid: counts[fid] / len(paths) for fid in load_folders()}, len(paths)


def rankings(run_dir):
    """[{topic: [folder, ...]}] per seed file under runs/ (the top 20)."""
    out = []
    for path in sorted(glob.glob(os.path.join(run_dir, "runs", "*.tsv"))):
        lists = defaultdict(list)
        with open(path, encoding="utf-8") as f:
            for line in f:
                tid, fid, rank, *_ = line.rstrip("\n").split("\t")
                lists[tid].append((int(rank), fid))
        out.append({t: [fid for _, fid in sorted(v)] for t, v in lists.items()})
    return out


def run_stats(run_dir, rel):
    """{topic: {ndcg5, r20, hit20, hit5, first}} over the run's seeds; None if the run is missing."""
    ndcg, n = topic_means(run_dir, "ndcg_cut_5")
    if ndcg is None:
        return None
    seeds = rankings(run_dir)
    out = {}
    for tid in TOPIC_IDS:
        r = rel[tid]
        tops = [s.get(tid, []) for s in seeds]
        firsts = [next((i + 1 for i, fid in enumerate(top) if fid in r), None) for top in tops]
        out[tid] = {"ndcg5": ndcg[tid],
                    "r20": float(np.mean([len(set(top) & set(r)) / len(r) for top in tops])),
                    "hit20": float(np.mean([f is not None for f in firsts])),
                    "hit5": float(np.mean([f is not None and f <= 5 for f in firsts])),
                    "first": float(np.median([f for f in firsts if f])) if any(firsts) else None}
    return out


def collect(rel):
    """{(config, step, qt): run_stats}"""
    data = {}
    for config, steps in STEPS.items():
        for step, tail, root in steps:
            for qt, tag in QT_TAGS.items():
                stats = run_stats(os.path.join(root, f"U5.{tag}.{config}.{tail}"), rel)
                if stats is None:
                    print(f"missing: U5.{tag}.{config}.{tail} under {os.path.relpath(root, PROJECT_ROOT)}")
                data[(config, step, qt)] = stats
    return data


def topic_value(data, config, step, tid, key="ndcg5"):
    """Mean over the query types that have the run."""
    vals = [data[(config, step, qt)][tid][key] for qt in QT_TAGS if data.get((config, step, qt))]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def failure(data, config, step, qt, tid):
    """ok / recall / ranking for one final ranking (recall judged on the step's first stage if reranked)."""
    s = data.get((config, step, qt))
    if not s:
        return "-"
    if s[tid]["ndcg5"] >= OK:
        return "ok"
    first = data.get((config, RR_OF.get(step, step), qt)) or s
    return "recall" if first[tid]["hit20"] < RECALL_SHARE else "ranking"


def group(data, tid):
    """(primary group, hurt flags) on the topic-level values; order of the checks = priority."""
    every = [topic_value(data, c, s, tid) for c, steps in STEPS.items() for s, _, _ in steps]
    every = [v for v in every if v is not None]
    base = topic_value(data, W, "Base", tid)
    fl = max(topic_value(data, W, s, tid) for s in ("FL-aug", "FW"))
    fl_any = max(topic_value(data, c, s, tid) - topic_value(data, c, "Base", tid)
                 for c in STEPS for s in ("FL-aug", "FW", "FL-ev") if topic_value(data, c, s, tid) is not None)
    rr = [(topic_value(data, c, s, tid) - topic_value(data, c, RR_OF[s], tid))
          for c, steps in STEPS.items() for s, _, _ in steps if s in RR_OF and topic_value(data, c, s, tid) is not None]
    hurt = [f"{c} {s}" for c, steps in STEPS.items() for s, _, _ in steps if s != "Base"
            and topic_value(data, c, s, tid) is not None
            and topic_value(data, c, s, tid) - topic_value(data, c, REF[s], tid) <= HURT]
    if max(every) < ALWAYS_FAIL:
        g = "always fail"
    elif base >= SOLVED:
        g = "solved at baseline"
    elif max(fl - base, fl_any) >= FIXED_BY:
        g = "fixed by folder text"
    elif rr and max(rr) >= FIXED_BY:
        g = "fixed by rerank"
    else:
        g = "partial"
    return g, hurt


# --- the hard-topic dossier: always fail, partial, and every topic whose final W ranking fails ---

DOC_QRELS = os.path.join(PROJECT_ROOT, "qrels", "formal-document-qrel.txt")
FIX_ORDER = os.path.join(PROJECT_ROOT, "all_runs_luna_fix", "order")
# Key terms: the topic's title words in fewer than KEY_DF_T of the collection's documents (title + summary), and
# its description words in fewer than KEY_DF_D; never Brazil (in nearly every document) or request wording.
KEY_DF_T, KEY_DF_D = 0.02, 0.005
GENERIC = set("brazil brazilian pleas want look mention exampl seen aspect discuss find have been peopl".split())
# runs the dossier follows: (name, config, step or None, run directory tail, root) per query type
DOSSIER_RUNS = [("W FW (first stage)", W, "FW"), ("W RR FW (final)", W, "RR FW"),
                ("W FL-ev, order fix", W, None), ("e FL-ev+webCT (final)", E, "FL-ev+webCT")]


def judged(path):
    """{topic: {folder or docno: relevance}}, the judged-0 entries included."""
    out = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            tid, _, x, r = line.split()
            out[tid][x.removesuffix(".pdf")] = int(r)
    return out


def samples():
    """{seed: sampled docnos} of the uniform 5-per-box sample, for the seeds FL-ev was generated on."""
    from src.data_loader import DataLoader  # pandas + the 31k-item metadata: only the dossier needs it
    seeds = sorted(int(re.search(r"seed_(\d+)\.json$", p).group(1)) for p in
                   glob.glob(os.path.dirname(evidence_path(os.path.join(LUNA_ROOT, "hw"), 1)) + "/seed_*.json"))
    cwd = os.getcwd()
    os.chdir(os.path.join(PROJECT_ROOT, "src"))  # DataLoader reads a cwd-relative RGdistribution.xlsx
    try:
        loader = DataLoader(PROJECT_ROOT)
    finally:
        os.chdir(cwd)
    return loader.items, {s: {d[-10:-4] for d in load_sample(s)["ExperimentSets"][0]["TrainingDocuments"]}
                          for s in seeds}


def desc_text(record):
    """A description record's searchable text, as run_generator.build_folder_label_augmentation_text."""
    p = (record or {}).get("parsed") or {}
    return " ".join(t for t in (p.get("core_themes") or "", ", ".join(p.get("related_concepts", []))) if t)


def folder_texts():
    """{version: {folder: [text, ...]}}: one text for FL-aug and FW, one per seed for FL-ev."""
    def load(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)["folders"]
    out = {name: {fid: [desc_text(r)] for fid, r in load(os.path.join(LUNA_ROOT, root, "folder_label_augmentation",
                                                                         "2_folder_context", "folders.json")).items()}
           for name, root in (("FL-aug", "hw"), ("FW", "web"))}
    out["FL-ev"] = defaultdict(list)
    for path in glob.glob(os.path.dirname(evidence_path(os.path.join(LUNA_ROOT, "hw"), 1)) + "/seed_*.json"):
        for fid, r in load(path).items():
            out["FL-ev"][fid].append(desc_text(r))
    return out


def key_terms(topic, df):
    title = {w for w in terms(topic["TITLE"]) if df[w] < KEY_DF_T and w not in GENERIC}
    desc = {w for w in terms(topic["DESCRIPTION"]) if df[w] < KEY_DF_D and w not in GENERIC}
    return sorted(title | desc, key=lambda w: df[w])


def kt_share(text, keys):
    return len(terms(text) & set(keys)) / len(keys) if keys else None


def cut(text, n):
    text = re.sub(r"\s+", " ", str(text or "")).replace("|", "/").strip()
    return text if len(text) <= n else text[:n - 1] + "…"


# per-seed runs the evidence split follows, and step gains: name -> (root, run tail after the query-type tag)
EVIDENCE_RUNS = {"W PLAIN": (MAIN, f"{W}.PLAIN.BASE"), "W FL-aug": (MAIN, f"{W}.FLAUG.BASE"),
                 "W FW": (MAIN, f"{W}.FW.BASE"), "W RR FW": (RR, f"{W}.FW.BASE.RRN"),
                 "W FL-aug, order fix": (FIX_ORDER, f"{W}.FLAUG.BASE"), "W FL-ev, order fix": (FIX_ORDER, f"{W}.FLEV.BASE"),
                 "e FL-aug": (MAIN, f"{E}.FLAUG.BASE"), "e FL-ev": (MAIN, f"{E}.FLEV.BASE"),
                 "e FL-ev+webCT": (MAIN, f"{E}.FLEV.CT.QWEB"), "b FL-ev+CT": (MAIN, f"{B}.FLEV.CT"),
                 "W FL-ev+web, order fix": (FIX_ORDER, f"{W}.FWEV.BASE"), "e FL-ev+web": (MAIN, f"{E}.FWEV.BASE"),
                 "e RR FL-ev": (RR, f"{E}.FLEV.BASE.RRN"),
                 "W FL-ev own-only, order fix": (FIX_ORDER, f"{W}.FLEVOWN.BASE"),
                 "e FL-ev own-only": (MAIN, f"{E}.FLEVOWN.BASE")}
EVIDENCE_GAINS = [("W FL-aug", "W PLAIN"), ("W FW", "W FL-aug"), ("W FL-ev, order fix", "W FL-aug, order fix"),
                  ("W FL-ev+web, order fix", "W FL-ev, order fix"), ("W RR FW", "W FW"), ("e FL-ev", "e FL-aug"),
                  ("e FL-ev+web", "e FL-ev"), ("e RR FL-ev", "e FL-ev"),
                  ("W FL-ev own-only, order fix", "W FL-ev, order fix"), ("e FL-ev own-only", "e FL-ev")]


def per_seed_ndcg(root, tail):
    """{(topic, seed): nDCG@5 mean over T/TD/TDN}; a seed-independent run gives every seed its one value."""
    out = defaultdict(list)
    for tag in QT_TAGS.values():
        run = os.path.join(root, f"U5.{tag}.{tail}")
        allfl = os.path.join(run, "AllFolderLabel_TopicsFolderMetrics.json")
        for path in [allfl] if os.path.exists(allfl) else glob.glob(os.path.join(run, "Random*_TopicsFolderMetrics.json")):
            seed = None if path == allfl else int(re.search(r"Random(\d+)_", path).group(1))
            with open(path, encoding="utf-8") as f:
                scores = json.load(f)
            for tid in TOPIC_IDS:
                out[(tid, seed)].append(scores.get(tid, {}).get("ndcg_cut_5", 0.0))
    return {k: float(np.mean(v)) for k, v in out.items()}


def check_flev_draw(sampled):
    """Every hw FL-ev seed file must be grounded in the searched sample: its own-evidence documents (every document
    of the draw it was written from) inside that seed's sample (E2b; check_luna and tests/test_sampling.py check it
    too)."""
    for path in glob.glob(os.path.dirname(evidence_path(os.path.join(LUNA_ROOT, "hw"), 1)) + "/seed_*.json"):
        seed = int(re.search(r"seed_(\d+)\.json$", path).group(1))
        with open(path, encoding="utf-8") as f:
            own = {d for r in json.load(f)["folders"].values() if r.get("evidence_source") == "own"
                   for d in r.get("evidence_docnos") or []}
        if not own <= sampled[seed]:
            raise SystemExit(f"hw FL-ev seed {seed} is grounded outside its pinned sample: rerun E2b")


def evidence_split(sampled, dq):
    """Markdown lines: per topic, seeds whose sample holds a relevant document vs seeds whose sample does not."""
    check_flev_draw(sampled)
    ev = {(t, s): bool({d for d, r in dq[t].items() if r > 0} & docs) for t in TOPIC_IDS for s, docs in sampled.items()}
    split = [t for t in TOPIC_IDS if 0 < sum(ev[(t, s)] for s in sampled) < len(sampled)]
    ndcg = {name: per_seed_ndcg(*where) for name, where in EVIDENCE_RUNS.items()}

    def value(name, t, s):
        return ndcg[name].get((t, s), ndcg[name].get((t, None)))

    def halves(f):  # per topic: (mean over the seeds with evidence, mean over the seeds without)
        return np.array([[np.mean([f(t, s) for s in sampled if ev[(t, s)] == side]) for side in (True, False)]
                         for t in split])

    def row(name, h):
        d = h[:, 0] - h[:, 1]
        return [name, len(d), h[:, 0].mean(), h[:, 1].mean(), d.mean(), f"{(d > EPS).sum()}/{(d < -EPS).sum()}",
                float(st.wilcoxon(d).pvalue) if np.any(np.abs(d) > EPS) else None]
    rows = [row(name, halves(lambda t, s, n=name: value(n, t, s))) for name in EVIDENCE_RUNS]
    gains = [row(f"Δ {a} − {b}", halves(lambda t, s, a=a, b=b: value(a, t, s) - value(b, t, s)))
             for a, b in EVIDENCE_GAINS]
    header = ["run", "topics", "seeds with a relevant doc sampled", "seeds without", "Δ", "W/L topics", "Wilcoxon p"]
    return ["## Evidence: does the sample hold a relevant document?", "",
            f"A relevant document (document qrels) is in the searched 5-per-box sample for "
            f"{np.mean(list(ev.values())):.0%} of the (topic, seed) pairs. Every run here, FL-ev and FL-ev+web "
            "included, is grounded in or searches that one pinned sample per seed (`common.load_sample`; E2b). Per "
            "topic, nDCG@5 (mean over T/TD/TDN) over the seeds whose sample holds one vs the seeds whose sample does "
            "not, on the topics that have both kinds of seeds; W/L and Wilcoxon over those topics (exploratory). "
            "ALLFL rankers search the labels only, so the sample reaches them through the FL-ev descriptions alone; "
            "e FL-aug never sees it (a control: Δ 0).", "",
            md_table(header, rows), "", "The gain of each step, split the same way:", "", md_table(header, gains), ""]


def dossier(data, rel, feats, topics, folders, label_text, hard, items, sampled, dq):
    """Markdown lines: one summary table over the hard topics, then one section per topic."""
    texts = folder_texts()
    fq = judged(QRELS)
    df_count = Counter(w for d in items.values() for w in terms(f"{d['title']} {d['summary']}"))
    df = defaultdict(float, {w: n / len(items) for w, n in df_count.items()})
    docs_of = defaultdict(list)
    for docno, d in items.items():
        docs_of[d["Sushi Folder"]].append(docno)
    final_tops = {qt: rankings(os.path.join(RR, f"U5.{tag}.{W}.FW.BASE.RRN")) for qt, tag in QT_TAGS.items()}
    first_tops = {qt: rankings(os.path.join(MAIN, f"U5.{tag}.{W}.FW.BASE")) for qt, tag in QT_TAGS.items()}
    flev_order = {qt: run_stats(os.path.join(FIX_ORDER, f"U5.{tag}.{W}.FLEV.BASE"), rel) for qt, tag in QT_TAGS.items()}

    def top_share(tops, tid, fid, k):
        hits = [fid in s.get(tid, [])[:k] for qt in QT_TAGS for s in tops[qt]]
        return float(np.mean(hits)) if hits else None

    def kt_of(version, fid, keys):
        vals = [kt_share(t, keys) for t in texts[version].get(fid, [])]
        return float(np.mean(vals)) if vals else None

    def rel_doc_sampled(tid):  # share of seeds with at least one relevant document in the sample
        docs = {d for d, r in dq[tid].items() if r > 0}
        return float(np.mean([bool(docs & s) for s in sampled.values()]))

    def on_topic(fid, keys):  # the folder's documents whose title + summary hold at least half the key terms
        n = sum((kt_share(f"{items[d]['title']} {items[d]['summary']}", keys) or 0) >= 0.5 for d in docs_of[fid])
        return f"{n}/{len(docs_of[fid])}"

    def judged_as(tid, fid):
        r = fq[tid].get(fid)
        return "unjudged" if r is None else f"rel {r}" if r else "judged 0"

    fails = lambda c, step, tid: "".join({"ok": "o", "recall": "r", "ranking": "k"}.get(  # noqa: E731
        failure(data, c, step, qt, tid), "-") for qt in QT_TAGS)
    keys_of = {tid: key_terms(topics[tid], df) for tid in hard}
    attract = {tid: Counter(f for qt in QT_TAGS for s in final_tops[qt] for f in s.get(tid, [])[:5]) for tid in hard}
    n_lists = len(QT_TAGS) * len(next(iter(final_tops.values())))

    md = ["## Hard topics: what the relevant folders hold, and what the final ranking prefers", "",
          f"The {len(hard)} topics that are partial or always fail, or whose final W ranking (W RR FW) fails on a "
          f"query type. Key terms = title words in < {KEY_DF_T:.0%} of the documents (title + summary), "
          f"description words in < {KEY_DF_D:.1%}; kt = share of the key terms a text contains (stemmed). "
          "rel doc sampled = share of the seeds whose 5-per-box sample holds at least one relevant document "
          "(document qrels). Shares in the top 5 / top 20 are over seeds × T/TD/TDN. Judged = the folder qrels "
          "(judged 0 = assessed, not relevant; unjudged = never assessed). On-topic docs = the folder's documents "
          "whose title + summary hold at least half the key terms, over all its documents.", "",
          md_table(["topic", "title", "group", "fail W/e", "key terms", "rel doc sampled", "kt label", "kt FL-aug",
                    "kt FW", "kt FL-ev", "W final top-1 attractor (share in top 5, judged)"],
                   [[tid[-5:], topics[tid]["TITLE"], feats[tid]["group"],
                     f"{fails(W, FINAL[W], tid)}/{fails(E, FINAL[E], tid)}", ", ".join(keys_of[tid]),
                     rel_doc_sampled(tid)]
                    + [max((v for v in (kt_share(label_text[f], keys_of[tid]) if version == "label" else
                                        kt_of(version, f, keys_of[tid]) for f in rel[tid]) if v is not None),
                           default=None) for version in ("label", "FL-aug", "FW", "FL-ev")]
                    + [(lambda f, n: f"{cut(folders.get(f, {}).get('label', f), 40)} ({n / n_lists:.2f}, "
                                     f"{judged_as(tid, f)})")(*attract[tid].most_common(1)[0])
                       if attract[tid] else "—"] for tid in hard]),
          "", "kt columns: the best relevant folder (max over the topic's relevant folders; FL-ev: mean over seeds).", ""]

    for tid in hard:
        t, keys = topics[tid], keys_of[tid]
        md += [f"### {tid}: {t['TITLE']} ({feats[tid]['group']})", "", f"*{t['DESCRIPTION']}*", "",
               f"Narrative: {cut(t['NARRATIVE'], 420)}", "",
               "Key terms (document frequency): " + (", ".join(f"{w} ({df[w]:.2%})" for w in keys) or "none"), ""]
        rows = []
        for name, config, step in DOSSIER_RUNS:
            for qt in QT_TAGS:
                s = (data.get((config, step, qt)) if step else flev_order[qt]) or {}
                s = s.get(tid) if s else None
                if not s:
                    continue
                rows.append([name, qt, s["ndcg5"], s["r20"], s["hit20"], s["hit5"], s["first"],
                             failure(data, config, step, qt, tid) if step == FINAL.get(config) else ""])
        md += [md_table(["run", "qt", "nDCG@5", "R@20", "seeds rel in top 20", "seeds rel in top 5",
                         "median rank 1st rel", "failure"], rows), ""]

        rel_docs = {d: r for d, r in dq[tid].items() if r > 0}
        frows = []
        for f in sorted(rel[tid], key=lambda f: (-rel[tid][f], f)):
            mine = [d for d in rel_docs if items.get(d, {}).get("Sushi Folder") == f]
            frows.append([f, rel[tid][f], folders[f]["snc"], cut(folders[f]["label"], 60), on_topic(f, keys), len(mine),
                          float(np.mean([bool(set(docs_of[f]) & s) for s in sampled.values()])),
                          float(np.mean([bool(set(mine) & s) for s in sampled.values()])),
                          kt_share(label_text[f], keys), kt_of("FL-aug", f, keys), kt_of("FW", f, keys),
                          kt_of("FL-ev", f, keys), top_share(first_tops, tid, f, 20), top_share(final_tops, tid, f, 5)])
        md += ["Relevant folders:", "",
               md_table(["folder", "rel", "snc", "label", "on-topic docs", "rel docs", "seeds sampled", "seeds rel doc sampled",
                         "kt label", "kt FL-aug", "kt FW", "kt FL-ev", "W FW top 20", "W final top 5"], frows), ""]

        drows = []
        for d in sorted(rel_docs, key=lambda d: (-rel_docs[d], d))[:10]:
            it = items.get(d, {})
            ts, ocr = terms(f"{it.get('title')} {it.get('summary')}"), terms(" ".join(it.get("ocr") or []))
            drows.append([d, it.get("Sushi Folder"), rel_docs[d], it.get("date"), cut(it.get("title"), 60),
                          cut(it.get("summary"), 180), float(np.mean([d in s for s in sampled.values()])),
                          ", ".join(w for w in keys if w in ts) or "-", ", ".join(w for w in keys if w in ocr) or "-"])
        md += [f"Relevant documents ({len(rel_docs)}; up to 10, rel 3 first):", "",
               md_table(["doc", "folder", "rel", "date", "title", "summary", "seeds sampled", "kt title+summary",
                         "kt OCR"], drows), ""]

        arows = [[f, n / n_lists, judged_as(tid, f), folders.get(f, {}).get("snc"),
                  cut(folders.get(f, {}).get("label", f), 60), on_topic(f, keys), kt_share(label_text.get(f, ""), keys),
                  kt_of("FW", f, keys)] for f, n in attract[tid].most_common(6)]
        md += ["What W RR FW puts in the top 5 most often:", "",
               md_table(["folder", "share of lists", "judged", "snc", "label", "on-topic docs", "kt label", "kt FW"],
                        arows), ""]
    return md


def spearman(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    rho, p = st.spearmanr(*zip(*pairs))
    return float(rho), float(p), len(pairs)


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join("—" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v) for v in r)
              + " |" for r in rows]
    return "\n".join(lines)


def main():
    rel, (own, n_seeds) = qrels(), own_share()
    topics = {t["ID"]: t for t in load_topics()}
    folders = load_folders()
    label_text = {fid: f"{f.get('label_parent_expanded') or f.get('label')} {f.get('scope_truncated') or ''}"
                  for fid, f in folders.items()}
    data = collect(rel)

    feats = {}
    for tid in TOPIC_IDS:
        r, t = rel[tid], topics[tid]
        tt, td = terms(t["TITLE"]), terms(f"{t['TITLE']} {t['DESCRIPTION']}")
        feats[tid] = {"nrel": len(r), "nrel3": sum(v == 3 for v in r.values()),
                      "own": float(np.mean([own[f] for f in r])),
                      "never_own": float(np.mean([own[f] == 0 for f in r])),
                      "catch": float(np.mean([catch_all(folders[f]["snc"]) for f in r])),
                      "ovl_T": max(len(tt & terms(label_text[f])) / max(len(tt), 1) for f in r),
                      "ovl_TD": max(len(td & terms(label_text[f])) / max(len(td), 1) for f in r),
                      "snc": Counter(folders[f]["snc"].split()[0] for f in r).most_common(1)[0][0]}
        feats[tid]["group"], feats[tid]["hurt"] = group(data, tid)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "day1_topics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["topic", "title", "qt", "config", "step", "ndcg5", "r20", "hit20", "hit5", "first", "nrel",
                    "catch", "own", "never_own", "ovl_T", "ovl_TD", "snc", "group"])
        for (config, step, qt), stats in data.items():
            for tid in TOPIC_IDS if stats else []:
                s, ft = stats[tid], feats[tid]
                w.writerow([tid, topics[tid]["TITLE"], qt, config, step, s["ndcg5"], s["r20"], s["hit20"], s["hit5"],
                            s["first"], ft["nrel"], ft["catch"], ft["own"], ft["never_own"], ft["ovl_T"], ft["ovl_TD"], ft["snc"],
                            ft["group"]])

    md = ["# Day 1: which topics improve, which don't, and why", "",
          "Generated by `src/dspy_experiments/analysis/topics.py`; the hand-written reading of the hard topics is "
          "`day1_hard_topics.md`. nDCG@5 per topic = mean over seeds; a topic "
          "value = mean over T, TD, TDN. Thresholds (fixed before looking): always fail < "
          f"{ALWAYS_FAIL} at every step of every fixed config; solved at baseline ≥ {SOLVED} (W Base); fixed by "
          f"folder text / by rerank: the step adds ≥ {FIXED_BY}; hurt: a step loses ≥ {-HURT}; a final ranking "
          f"fails below {OK}, as a recall failure when fewer than {RECALL_SHARE:.0%} of the seeds have a relevant "
          f"folder in the first stage's top 20. catch = share of the relevant folders that are catch-all (no SNC, a top-level code alone, POL 2 / 2-1 / 15-1); own = share of the {n_seeds} seeds in which a relevant folder has "
          "its own sampled documents (mean over the topic's relevant folders); ovl = best share of the topic's "
          "content words (stemmed) found in a relevant folder's catalogue label.", ""]

    groups = defaultdict(list)
    for tid in TOPIC_IDS:
        groups[feats[tid]["group"]].append(tid)
    order = ["solved at baseline", "fixed by folder text", "fixed by rerank", "partial", "always fail"]
    md += ["## Groups", "", md_table(
        ["group", "topics", "mean catch", "mean own", "mean ovl_T", "mean nrel", "W Base", f"W {FINAL[W]}", f"e {FINAL[E]}"],
        [[g, len(groups[g]), float(np.mean([feats[t]["catch"] for t in groups[g]])),
          float(np.mean([feats[t]["own"] for t in groups[g]])),
          float(np.mean([feats[t]["ovl_T"] for t in groups[g]])), float(np.mean([feats[t]["nrel"] for t in groups[g]])),
          float(np.mean([topic_value(data, W, "Base", t) for t in groups[g]])),
          float(np.mean([topic_value(data, W, FINAL[W], t) for t in groups[g]])),
          float(np.mean([topic_value(data, E, FINAL[E], t) for t in groups[g]]))] for g in order if groups[g]]), ""]

    md += ["## Final failures per query type", "",
           f"Final rankings: W {FINAL[W]}, e {FINAL[E]}, b {FINAL[B]}; counts over the 45 topics.", ""]
    rows = []
    for config in STEPS:
        for qt in QT_TAGS:
            c = Counter(failure(data, config, FINAL[config], qt, t) for t in TOPIC_IDS)
            rows.append([f"{config} {FINAL[config]}", qt, c["ok"], c["recall"], c["ranking"]])
    md += [md_table(["final", "qt", "ok", "recall failure", "ranking failure"], rows), ""]

    w_steps = ["Base", "+CT", "FL-aug", "FL-aug+CT", "FW", "RR Base", "RR FW"]
    e_steps = ["Base", "FL-aug", "FL-ev", "FL-ev+webCT"]
    md += ["## Per topic", "",
           "nDCG@5 (topic value). fail = final W / e failure per query type T, TD, TDN (o ok, r recall, k ranking).", ""]
    rows = []
    for g in order:
        for tid in sorted(groups[g], key=lambda t: -topic_value(data, W, FINAL[W], t)):
            ft = feats[tid]
            fails = "/".join("".join({"ok": "o", "recall": "r", "ranking": "k"}.get(failure(data, c, FINAL[c], qt, tid), "-")
                                     for qt in QT_TAGS) for c in (W, E))
            rows.append([tid[-5:], topics[tid]["TITLE"][:38], g, ft["nrel"], ft["catch"], ft["own"], ft["ovl_T"], ft["snc"]]
                        + [topic_value(data, W, s, tid) for s in w_steps]
                        + [topic_value(data, E, s, tid) for s in e_steps]
                        + [topic_value(data, W, "FW", tid, "r20"), fails, ", ".join(ft["hurt"]) or ""])
    md += [md_table(["topic", "title", "group", "nrel", "catch", "own", "ovl_T", "snc"] + [f"W {s}" for s in w_steps]
                    + [f"e {s}" for s in e_steps] + ["W FW R@20", "fail W/e", "hurt by"], rows), ""]

    def d(config, a, b):
        return [None if topic_value(data, config, a, t) is None else
                topic_value(data, config, a, t) - topic_value(data, config, b, t) for t in TOPIC_IDS]
    col = lambda key: [feats[t][key] for t in TOPIC_IDS]  # noqa: E731
    tests = [("Δ W FL-aug − Base", d(W, "FL-aug", "Base"), "own", col("own")),
             ("Δ W FL-aug − Base", d(W, "FL-aug", "Base"), "ovl_T", col("ovl_T")),
             ("Δ e FL-aug − Base", d(E, "FL-aug", "Base"), "ovl_T", col("ovl_T")),
             ("Δ e FL-ev − FL-aug", d(E, "FL-ev", "FL-aug"), "own", col("own")),
             ("Δ W FW − FL-aug", d(W, "FW", "FL-aug"), "ovl_T", col("ovl_T")),
             ("Δ W RR FW − FW", d(W, "RR FW", "FW"), "W FW R@20", [topic_value(data, W, "FW", t, "r20") for t in TOPIC_IDS]),
             ("Δ W RR FW − FW", d(W, "RR FW", "FW"), "W FW nDCG@5", [topic_value(data, W, "FW", t) for t in TOPIC_IDS]),
             ("W RR FW", [topic_value(data, W, "RR FW", t) for t in TOPIC_IDS], "nrel", col("nrel")),
             ("W Base", [topic_value(data, W, "Base", t) for t in TOPIC_IDS], "ovl_T", col("ovl_T")),
             ("W RR FW", [topic_value(data, W, "RR FW", t) for t in TOPIC_IDS], "catch", col("catch")),
             ("e FL-ev+webCT", [topic_value(data, E, "FL-ev+webCT", t) for t in TOPIC_IDS], "catch", col("catch")),
             ("Δ W FL-aug − Base", d(W, "FL-aug", "Base"), "catch", col("catch"))]
    rows = [[a, b, *spearman(x, y)] for a, x, b, y in tests]
    md += ["## What goes with the gains (Spearman over the 45 topics, exploratory)", "",
           md_table(["per-topic value", "against", "rho", "p", "n"], rows), ""]

    hard = groups["always fail"] + groups["partial"] + [
        t for g in order[:3] for t in groups[g] if any(failure(data, W, FINAL[W], qt, t) != "ok" for qt in QT_TAGS)]
    items, sampled = samples()
    dq = judged(DOC_QRELS)
    md += evidence_split(sampled, dq)
    md += dossier(data, rel, feats, topics, folders, label_text, hard, items, sampled, dq)
    with open(os.path.join(OUT, "day1_topics.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {os.path.relpath(OUT, PROJECT_ROOT)}/day1_topics.md and day1_topics.csv")


if __name__ == "__main__":
    main()
