"""reports/dissertation_plan.md §3, day 2: what the listwise reranker saw on the W first stages, and what it moved.

The reranker shows each of the top 20 candidates with its label, SNC meaning and scope note, plus the title and
summary of up to 3 of its documents in the seed's sample (rerank.candidate: the first 3 in the ECF's order). That
is rebuilt here per (topic, seed) and joined with the document qrels, so every candidate falls in one class:

  rel, rel doc shown      a relevant folder with a relevant document among the ones shown
  rel, other docs shown   a relevant folder whose shown documents hold no relevant one
  rel, no docs            a relevant folder with no sampled document (label, meaning and scope only)
  judged 0 / unjudged     the same split by documents shown or not

Per class: rank before and after, and how often it enters or leaves the top 5. Per (topic, seed, query type):
Δ nDCG@5 by whether the top 20 holds a relevant folder showing a relevant document. Per topic: the largest wins
and losses of W RR FW, and for a few of them the top 5 before and after, with what the reranker was shown.
Exploratory (no rule fixed in advance).

Writes reports/analysis/day2_rerank.md.

Usage (project root): python3 -m src.dspy_experiments.analysis.rerank_cases
"""
import json
import os
from collections import defaultdict

import numpy as np
import scipy.stats as st

from src.dspy_experiments.analysis.topics import (DOC_QRELS, MAIN, OUT, QRELS, RR, W, cut, judged, md_table,
                                                  rankings)
from src.dspy_experiments.build_luna_tables import QT_TAGS, TOPIC_IDS
from src.dspy_experiments.common import (PROJECT_ROOT, build_folder_fields, load_folders, load_sample, load_topics,
                                         normalize_field)

DOCS_PER_CANDIDATE = 3  # rerank.DOCS_PER_CANDIDATE
PICKS = {"RR Base": "PLAIN.BASE", "RR FL-aug": "FLAUG.BASE", "RR FW": "FW.BASE"}  # the W reranks
CASE_PICK = "RR FW"
N_WINS, N_LOSSES = 6, 6
CASES = 6               # topics shown in full: the 3 largest wins and the 3 largest losses
P2 = ["T18Eval-00012", "T18Eval-00008", "T18Eval-00027", "T18Eval-00017", "T18Eval-00031", "T18Eval-00032"]  # day 1
BUCKETS = [(1, 5), (6, 10), (11, 20)]
CLASSES = ["rel, rel doc shown", "rel, other docs shown", "rel, no docs", "judged 0, docs shown", "judged 0, no docs",
           "unjudged, docs shown", "unjudged, no docs"]


def shown_documents():
    """({seed: {folder: [docno, ...]}} of the first DOCS_PER_CANDIDATE documents the reranker showed, items)."""
    from src.data_loader import DataLoader
    cwd = os.getcwd()
    os.chdir(os.path.join(PROJECT_ROOT, "src"))  # DataLoader reads a cwd-relative RGdistribution.xlsx
    try:
        loader = DataLoader(PROJECT_ROOT)
    finally:
        os.chdir(cwd)
    seeds = sorted(int(n[len("Random"):-len("_TopicsFolderMetrics.json")]) for n in
                   os.listdir(os.path.join(RR, f"U5.T--.{W}.FW.BASE.RRN")) if n.endswith("_TopicsFolderMetrics.json"))
    out = {}
    for seed in seeds:
        per_folder = defaultdict(list)
        for doc in load_sample(seed)["ExperimentSets"][0]["TrainingDocuments"]:
            item = loader.items[doc[-10:-4]]
            if normalize_field(item.get("title")) or normalize_field(item.get("summary")):  # rerank.sampled_documents
                per_folder[item["Sushi Folder"]].append(doc[-10:-4])
        out[seed] = {f: d[:DOCS_PER_CANDIDATE] for f, d in per_folder.items()}
    return out, loader.items


def seed_runs(run_dir):
    """{seed: {topic: [folder, ...]}} and {seed: {topic: nDCG@5}}."""
    names = sorted(n for n in os.listdir(os.path.join(run_dir, "runs")) if n.startswith("Random"))
    seeds = [int(n[len("Random"):-len(".tsv")]) for n in names]
    ranks = dict(zip(seeds, rankings(run_dir)))  # rankings() reads runs/*.tsv in sorted order, as names
    ndcg = {}
    for s in seeds:
        with open(os.path.join(run_dir, f"Random{s}_TopicsFolderMetrics.json"), encoding="utf-8") as f:
            m = json.load(f)
        ndcg[s] = {t: m.get(t, {}).get("ndcg_cut_5", 0.0) for t in TOPIC_IDS}
    return ranks, ndcg


def klass(fq, dq, tid, fid, shown):
    r = fq[tid].get(fid)
    docs = shown.get(fid, [])
    if r is not None and r > 0:
        if any(dq[tid].get(d, 0) > 0 for d in docs):
            return CLASSES[0]
        return CLASSES[1] if docs else CLASSES[2]
    base = "judged 0" if r == 0 else "unjudged"
    return f"{base}, {'docs shown' if docs else 'no docs'}"


def load_pick(tail):
    before, after = {}, {}
    for qt, tag in QT_TAGS.items():
        before[qt] = seed_runs(os.path.join(MAIN, f"U5.{tag}.{W}.{tail}"))
        after[qt] = seed_runs(os.path.join(RR, f"U5.{tag}.{W}.{tail}.RRN"))
    return before, after


def movement(pick, fq, dq, shown):
    """{class: {n, before, after, enter5, leave5, in5_before, in5_after}} over (topic, seed, qt, candidate)."""
    before, after = pick
    acc = defaultdict(lambda: defaultdict(list))
    for qt in QT_TAGS:
        (rb, _), (ra, _) = before[qt], after[qt]
        for s in ra:
            for tid in TOPIC_IDS:
                b, a = rb[s].get(tid, []), ra[s].get(tid, [])
                pos_a = {f: i + 1 for i, f in enumerate(a)}
                for i, fid in enumerate(b[:20]):
                    c = acc[klass(fq, dq, tid, fid, shown[s])]
                    rb_, ra_ = i + 1, pos_a.get(fid, 21)
                    c["before"].append(rb_)
                    c["after"].append(ra_)
                    c["in5_before"].append(rb_ <= 5)
                    c["in5_after"].append(ra_ <= 5)
    rows = []
    for name in CLASSES:
        c = acc.get(name)
        if not c:
            continue
        n = len(c["before"])
        b5, a5 = np.array(c["in5_before"]), np.array(c["in5_after"])
        rows.append([name, n, float(np.mean(c["before"])), float(np.mean(c["after"])),
                     float(np.mean(np.array(c["after"]) - np.array(c["before"]))), float(b5.mean()), float(a5.mean()),
                     float((~b5 & a5).sum() / max((~b5).sum(), 1)), float((b5 & ~a5).sum() / max(b5.sum(), 1))])
    return rows


def by_start(pick, fq, shown):
    """Δ rank by first-stage rank bucket x relevant or not x documents shown or not: the control for the drift a
    reordering gives any low-ranked candidate."""
    before, after = pick
    acc = defaultdict(list)
    for qt in QT_TAGS:
        (rb, _), (ra, _) = before[qt], after[qt]
        for s in ra:
            for tid in TOPIC_IDS:
                pos_a = {f: i + 1 for i, f in enumerate(ra[s].get(tid, []))}
                for i, fid in enumerate(rb[s].get(tid, [])[:20]):
                    bucket = next(b for b in BUCKETS if b[0] <= i + 1 <= b[1])
                    rel = fq[tid].get(fid, 0) > 0
                    acc[(bucket, rel, bool(shown[s].get(fid)))].append(pos_a.get(fid, 21) - (i + 1))
    rows = []
    for bucket in BUCKETS:
        for rel in (True, False):
            docs, none = acc[(bucket, rel, True)], acc[(bucket, rel, False)]
            rows.append([f"{bucket[0]}-{bucket[1]}", "relevant" if rel else "not relevant", len(docs),
                         float(np.mean(docs)) if docs else None, len(none), float(np.mean(none)) if none else None])
    return rows


def evidence_cases(pick, fq, dq, shown):
    """Per (topic, seed, qt): ('rel doc shown' | 'rel, no rel doc shown' | 'no rel in top 20', Δ nDCG@5)."""
    before, after = pick
    out = []
    for qt in QT_TAGS:
        (rb, nb), (ra, na) = before[qt], after[qt]
        for s in ra:
            for tid in TOPIC_IDS:
                top = rb[s].get(tid, [])[:20]
                classes = {klass(fq, dq, tid, f, shown[s]) for f in top}
                kind = ("rel doc shown" if CLASSES[0] in classes else
                        "rel, no rel doc shown" if classes & set(CLASSES[1:3]) else "no rel in top 20")
                out.append((tid, s, qt, kind, na[s][tid] - nb[s][tid]))
    return out


def evidence_table(cases):
    rows = []
    for kind in ("rel doc shown", "rel, no rel doc shown", "no rel in top 20"):
        d = np.array([x[4] for x in cases if x[3] == kind])
        if len(d):
            rows.append([kind, len(d), float(d.mean()), float((d > 0).mean()), float((d < 0).mean())])
    return rows


def within_topic(cases):
    """Topics with both kinds of (seed, qt) among those with a relevant folder in the top 20: Δ with vs without a
    relevant document shown, and a Wilcoxon test over those topics."""
    per = defaultdict(lambda: defaultdict(list))
    for tid, _, _, kind, d in cases:
        if kind != "no rel in top 20":
            per[tid][kind].append(d)
    pairs = [(np.mean(v["rel doc shown"]), np.mean(v["rel, no rel doc shown"])) for v in per.values()
             if v["rel doc shown"] and v["rel, no rel doc shown"]]
    if not pairs:
        return None
    a, b = np.array(pairs).T
    p = st.wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
    return len(pairs), float(a.mean()), float(b.mean()), int((a > b).sum()), float(p)


def topic_table(pick, cases, fq):
    before, after = pick
    rows = {}
    for tid in TOPIC_IDS:
        d = [x[4] for x in cases if x[0] == tid]
        fs = np.mean([np.mean([before[qt][1][s][tid] for s in before[qt][1]]) for qt in QT_TAGS])
        rr = np.mean([np.mean([after[qt][1][s][tid] for s in after[qt][1]]) for qt in QT_TAGS])
        kinds = [x[3] for x in cases if x[0] == tid]
        rows[tid] = {"fs": float(fs), "rr": float(rr), "delta": float(np.mean(d)),
                     "shown": kinds.count("rel doc shown") / len(kinds),
                     "norel": kinds.count("no rel in top 20") / len(kinds), "nrel": len(fq[tid])}
    return rows


def candidate_line(i, fid, fq, dq, tid, shown, items, folders, before_rank=None):
    f = build_folder_fields(folders.get(fid, {}))
    r = fq[tid].get(fid)
    rel = "—" if r is None else str(r)
    docs = shown.get(fid, [])
    doc_txt = "; ".join(f"{'**' if dq[tid].get(d, 0) > 0 else ''}{cut(items[d].get('title') or items[d].get('summary'), 60)}"
                        f"{'**' if dq[tid].get(d, 0) > 0 else ''}" for d in docs) or "none"
    moved = "" if before_rank is None else f" (was {before_rank})"
    return [f"{i}{moved}", fid, rel, cut(f["folder_label"], 48), doc_txt]


def case(tid, pick, fq, dq, shown, items, folders, topics):
    """The (seed, qt) with the largest |Δ| in the topic's direction: top 5 before and after."""
    before, after = pick
    best = None
    for qt in QT_TAGS:
        for s in after[qt][1]:
            d = after[qt][1][s][tid] - before[qt][1][s][tid]
            if best is None or abs(d) > abs(best[2]):
                best = (qt, s, d)
    qt, s, d = best
    b, a = before[qt][0][s][tid], after[qt][0][s][tid]
    pos_b = {f: i + 1 for i, f in enumerate(b)}
    t = topics[tid]
    lines = [f"#### {tid[-5:]} {t['TITLE']} — {qt}, seed {s}: nDCG@5 {before[qt][1][s][tid]:.3f} → "
             f"{after[qt][1][s][tid]:.3f}", "",
             f"Description: {cut(t['DESCRIPTION'], 300)}", "",
             "Top 5 before (first stage):", "",
             md_table(["rank", "folder", "rel", "label", "documents shown (**relevant**)"],
                      [candidate_line(i + 1, f, fq, dq, tid, shown[s], items, folders) for i, f in enumerate(b[:5])]), "",
             "Top 5 after (reranked):", "",
             md_table(["rank", "folder", "rel", "label", "documents shown (**relevant**)"],
                      [candidate_line(i + 1, f, fq, dq, tid, shown[s], items, folders, pos_b.get(f))
                       for i, f in enumerate(a[:5])]), ""]
    missed = [f for f in b[:20] if fq[tid].get(f, 0) > 0 and f not in a[:5]]
    if missed:
        lines += ["Relevant folders in the top 20 left out of the reranked top 5:", "",
                  md_table(["rank before", "folder", "rel", "label", "documents shown (**relevant**)"],
                           [candidate_line(pos_b[f], f, fq, dq, tid, shown[s], items, folders) for f in missed]), ""]
    return lines


def main():
    fq, dq = judged(QRELS), judged(DOC_QRELS)
    shown, items = shown_documents()
    folders, topics = load_folders(), {t["ID"]: t for t in load_topics()}
    md = ["# Day 2: rerank case studies", "",
          "Generated by `src/dspy_experiments/analysis/rerank_cases.py`. The W reranks (RR Base, RR FL-aug, RR FW: "
          "`W.TOFS.s---2.c` first stages, reasoning off), 30 seeds × T/TD/TDN. Each candidate is shown with up to "
          f"{DOCS_PER_CANDIDATE} documents of the seed's sample; a document is relevant by the document qrels. "
          "Exploratory.", ""]
    picks = {name: load_pick(tail) for name, tail in PICKS.items()}
    md += ["## What the reranker moves, by what it was shown", "",
           "Every candidate of every first-stage top 20. Rank 21 = dropped below the top 20 (cannot happen: the "
           "reranker permutes the 20). enter 5 = share of the candidates outside the top 5 that the reranker moves "
           "in; leave 5 = share of those inside that it moves out.", ""]
    for name, pick in picks.items():
        md += [f"### {name}", "",
               md_table(["class", "candidates", "rank before", "rank after", "Δ rank", "in top 5 before",
                         "in top 5 after", "enter 5", "leave 5"], movement(pick, fq, dq, shown)), ""]
    md += ["## Δ nDCG@5 by whether a relevant document was shown", "",
           "Per (topic, seed, query type). rel doc shown = some relevant folder in the first-stage top 20 shows a "
           "relevant document; within topic = topics with both kinds of (seed, query type), mean Δ with vs "
           "without, Wilcoxon over those topics.", ""]
    all_cases = {}
    rows, within = [], []
    for name, pick in picks.items():
        cases = evidence_cases(pick, fq, dq, shown)
        all_cases[name] = cases
        rows += [[name, *r] for r in evidence_table(cases)]
        w = within_topic(cases)
        if w:
            within.append([name, *w])
    md += [md_table(["rerank", "case", "n", "mean Δ", "share up", "share down"], rows), "",
           md_table(["rerank", "topics", "Δ with rel doc shown", "Δ without", "topics higher with", "p"], within), ""]
    pick = picks[CASE_PICK]
    md += [f"### Control: Δ rank by first-stage rank ({CASE_PICK})", "",
           "Negative = moved up. Same starting ranks, with or without documents shown.", "",
           md_table(["rank before", "folder", "docs shown: n", "Δ rank", "no docs: n", "Δ rank"],
                    by_start(pick, fq, shown)), ""]
    rows = []
    for t in P2:
        cs = [x for x in all_cases[CASE_PICK] if x[0] == t]
        row = [t[-5:], cut(topics[t]["TITLE"], 36)]
        for kind in ("rel doc shown", "rel, no rel doc shown", "no rel in top 20"):
            d = [x[4] for x in cs if x[3] == kind]
            row += [len(d), float(np.mean(d)) if d else None]
        rows.append(row)
    md += [f"### Day 1's decoy topics (P2 and the decoys of P1), {CASE_PICK}", "",
           md_table(["topic", "title", "n rel doc shown", "Δ", "n rel, no rel doc", "Δ", "n no rel in 20", "Δ"], rows), ""]
    tt = topic_table(pick, all_cases[CASE_PICK], fq)
    order = sorted(TOPIC_IDS, key=lambda t: tt[t]["delta"])
    header = ["topic", "title", "relevant folders", "first stage", "reranked", "Δ", "share rel doc shown",
              "share no rel in top 20"]

    def trow(t):
        return [t[-5:], cut(topics[t]["TITLE"], 40), tt[t]["nrel"], tt[t]["fs"], tt[t]["rr"], f"{tt[t]['delta']:+.3f}",
                tt[t]["shown"], tt[t]["norel"]]
    md += [f"## {CASE_PICK}: the largest wins and losses per topic", "",
           "Mean over seeds and query types.", "",
           f"Wins ({N_WINS}):", "", md_table(header, [trow(t) for t in order[::-1][:N_WINS]]), "",
           f"Losses ({N_LOSSES}):", "", md_table(header, [trow(t) for t in order[:N_LOSSES]]), "",
           "Topics up / down / flat (|Δ| < 0.005): "
           f"{sum(tt[t]['delta'] >= 0.005 for t in TOPIC_IDS)} / {sum(tt[t]['delta'] <= -0.005 for t in TOPIC_IDS)}"
           f" / {sum(abs(tt[t]['delta']) < 0.005 for t in TOPIC_IDS)}. Spearman of Δ with the share of (seed, qt) "
           "with a relevant document shown: "
           f"{st.spearmanr([tt[t]['delta'] for t in TOPIC_IDS], [tt[t]['shown'] for t in TOPIC_IDS])[0]:+.2f}.", ""]
    md += [f"## {CASE_PICK}: case studies", "",
           "For each topic, the (seed, query type) with the largest change in the topic's direction. rel: folder "
           "qrel (— = never judged); (was n) = first-stage rank; relevant documents in bold.", ""]
    for t in order[::-1][:CASES // 2] + order[:CASES // 2]:
        md += case(t, pick, fq, dq, shown, items, folders, topics)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "day2_rerank.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {os.path.relpath(path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
