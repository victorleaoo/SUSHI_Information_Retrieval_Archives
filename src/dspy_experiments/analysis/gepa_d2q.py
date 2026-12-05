"""reports/dissertation_plan.md §3, day 2: why GEPA and Doc2Query did not beat the hand-written prompts.

GEPA (query arms DOC / FL / CT, and the folder prompt): what each program gained on its own validation topics
(the score it was chosen by), how that gain was spread over the validation examples, and what its text did on the
other fold's topics (CV) against the hand-written text, per fold program; the in-sample ALL program on its train and
validation topics. Doc2Query: how long its indexed text is and how many distinct terms it has against FL-aug's,
how much of each topic's key vocabulary its relevant folders' texts carry, and the per-topic Δ against FL-aug.
Exploratory (no rule fixed in advance).

Writes reports/analysis/day2_gepa_d2q.md.

Usage (project root): python3 -m src.dspy_experiments.analysis.gepa_d2q
"""
import json
import os
from collections import Counter, defaultdict

import numpy as np
import scipy.stats as st

from src.dspy_experiments.analysis.topics import (B, E, MAIN, OUT, W, cut, desc_text, key_terms, kt_share, md_table,
                                                  qrels, terms)
from src.dspy_experiments.build_luna_tables import QT_TAGS, TOPIC_IDS
from src.dspy_experiments.common import LUNA_ROOT, PROJECT_ROOT, load_json, load_topics
from src.dspy_experiments.compare_query_sets import EPS, topic_means

PROGRAMS = os.path.join(LUNA_ROOT, "programs")
ARMS = {"docs": "DOC", "filing": "FL", "core_themes": "CT"}
CONFIGS = {"W": W, "b": B, "e": E}
D2Q_SETS = {"D2Q": "d2q", "D2Q+K": "d2q_k", "D2Q+F": "d2q_f", "D2Q+KF": "d2q_kf"}
D2Q_TABLES = {"D2Q": "FDQ", "D2Q+K": "FDQK", "D2Q+F": "FDQF", "D2Q+KF": "FDQKF"}


def per_topic(tail):
    """{topic: nDCG@5 mean over T/TD/TDN of the mean over seeds}, None if a run is missing."""
    vals = [topic_means(os.path.join(MAIN, f"U5.{tag}.{tail}"), "ndcg_cut_5")[0] for tag in QT_TAGS.values()]
    if any(v is None for v in vals):
        return None
    return {t: float(np.mean([v[t] for v in vals])) for t in TOPIC_IDS}


def delta_row(name, new, ref, topics):
    if new is None or ref is None:
        return [name, len(topics), None, None, None]
    d = np.array([new[t] - ref[t] for t in topics])
    p = float(st.wilcoxon(d).pvalue) if np.any(np.abs(d) > EPS) else None
    return [name, len(topics), f"{d.mean():+.3f}", f"{(d > EPS).sum()}/{(d < -EPS).sum()}", p]


def words(text):
    return len(text.split())


def val_spread(report):
    """(examples, improved, worsened, share of the net gain from the 2 best examples) of chosen vs seed."""
    v = report.get("val_per_example") or {}
    seed, chosen = v.get("seed") or {}, v.get("chosen") or {}
    d = np.array([chosen[k] - seed[k] for k in seed if k in chosen])
    if not len(d):
        return None, None, None, None
    top2 = np.sort(d)[-2:].sum()
    return len(d), int((d > EPS).sum()), int((d < -EPS).sum()), float(top2 / d.sum()) if d.sum() > EPS else None


def gepa_query(md, folds):
    md += ["## GEPA query prompts", "",
           "val = the program's own validation topics × T/TD/TDN (the score GEPA chose it by; nDCG@10, the "
           "optimization metric). top-2 share = share of the net validation gain that its 2 best examples give. "
           "words = instruction length (hand-written → chosen).", ""]
    rows = []
    for arm in ARMS:
        hw = open(os.path.join(PROGRAMS, f"{arm}_hw.txt"), encoding="utf-8").read()
        for split in ("A", "B", "ALL"):
            r = load_json(os.path.join(PROGRAMS, f"{arm}_{split}_report.json"), None)
            if not r:
                continue
            text = open(os.path.join(PROGRAMS, f"{arm}_{split}.txt"), encoding="utf-8").read()
            n, up, down, top2 = val_spread(r)
            seed, chosen = float(r["seed_val_score"]), float(r["chosen"]["val_score"])
            rows.append([arm, split, len(r["val"]), seed, chosen, f"{chosen - seed:+.3f}", f"{up}/{down} of {n}", top2,
                         f"{words(hw)} → {words(text)}", r["metric_calls"], r["n_candidates"]])
    md += [md_table(["arm", "program", "val topics", "seed val", "chosen val", "val gain", "examples up/down",
                     "top-2 share", "words", "metric calls", "candidates"], rows), ""]
    md += ["Out of sample (CV) against the hand-written text, nDCG@5 on the plain label (mean over T/TD/TDN): "
           "program A writes fold B's topics and B writes A's; ALL is in-sample on all 45.", ""]
    rows = []
    for arm, col in ARMS.items():
        for cname, cfg in CONFIGS.items():
            hw, cv, al = (per_topic(f"{cfg}.PLAIN.{col}{s}") for s in ("", ".QCV", ".QALL"))
            for prog in ("A", "B"):
                rows.append(delta_row(f"{arm} {cname}: program {prog} (CV)", cv, hw, folds[prog]["apply_to"]))
            for part in ("train", "val"):
                rows.append(delta_row(f"{arm} {cname}: ALL on its {part} topics", al, hw, folds["ALL"][part]))
    md += [md_table(["comparison", "topics", "Δ nDCG@5", "W/L", "Wilcoxon p"], rows), ""]


def gepa_folder(md, folds):
    md += ["## GEPA folder prompt", "",
           "val = nDCG@10 of ALLFL BM25 on the plain queries of the program's validation topics (the optimization "
           "metric). `folder_out_of_sample.json`: the same metric on the other fold's topics, labels only / "
           "hand-written FL-aug / optimized.", ""]
    rows = []
    for split in ("A", "B", "ALL"):
        r = load_json(os.path.join(PROGRAMS, f"folder_{split}_report.json"), None)
        if r:
            seed, chosen = float(r["seed_val_score"]), float(r["chosen"]["val_score"])
            rows.append([split, len(r["val"]), seed, chosen, f"{chosen - seed:+.3f}", r["metric_calls"],
                         r["n_candidates"], r["chosen"].get("outside_step2")])
    md += [md_table(["program", "val topics", "seed val", "chosen val", "val gain", "metric calls", "candidates",
                     "descriptions outside the step-2 format"], rows), ""]
    oos = load_json(os.path.join(PROGRAMS, "folder_out_of_sample.json"), {})
    md += [md_table(["transfer", "labels only", "hand-written", "optimized", "topics better", "topics worse", "topics"],
                    [[k, v["labels_only"], v["hand_written"], v["optimized"], v["topics_better"], v["topics_worse"],
                      v["topics"]] for k, v in oos.items()]), ""]
    rows = []
    for cname, cfg in CONFIGS.items():
        ref, cv, al = (per_topic(f"{cfg}.{t}.BASE") for t in ("FLAUG", "FLOPTCV", "FLOPTALL"))
        for prog in ("A", "B"):
            rows.append(delta_row(f"{cname}: program {prog} (CV) − FL-aug", cv, ref, folds[prog]["apply_to"]))
        rows.append(delta_row(f"{cname}: ALL − FL-aug, all topics", al, ref, TOPIC_IDS))
    md += ["Retrieval (nDCG@5, plain query, mean over T/TD/TDN):", "",
           md_table(["comparison", "topics", "Δ nDCG@5", "W/L", "Wilcoxon p"], rows), ""]


def d2q(md):
    def load(root):
        with open(os.path.join(LUNA_ROOT, root, "folder_label_augmentation", "2_folder_context", "folders.json"),
                  encoding="utf-8") as f:
            return {fid: desc_text(r) for fid, r in json.load(f)["folders"].items()}
    texts = {"FL-aug": load("hw"), "FW": load("web"), **{name: load(root) for name, root in D2Q_SETS.items()}}
    rel, topics = qrels(), {t["ID"]: t for t in load_topics()}
    with open(os.path.join(PROJECT_ROOT, "data", "items_metadata", "itemsV1.2.json"), encoding="utf-8") as f:
        items = json.load(f)
    df_count = Counter(w for d in items.values() for w in terms(f"{d['title']} {d['summary']}"))
    df = defaultdict(float, {w: n / len(items) for w, n in df_count.items()})
    keys = {t: key_terms(topics[t], df) for t in TOPIC_IDS}
    base = {fid: terms(t) for fid, t in texts["FL-aug"].items()}
    rows = []
    for name, tx in texts.items():
        stems = {fid: terms(t) for fid, t in tx.items()}
        kt = [np.mean([kt_share(tx[f], keys[t]) or 0 for f in rel[t]]) for t in TOPIC_IDS if keys[t]]
        jac = [len(stems[f] & base[f]) / max(len(stems[f] | base[f]), 1) for f in tx if f in base]
        rows.append([name, float(np.mean([words(t) for t in tx.values()])), float(np.mean([len(s) for s in stems.values()])),
                     float(np.mean(jac)), float(np.mean(kt))])
    md += ["## Doc2Query folder text", "",
           "Per folder: words and distinct stems of the indexed text (description + concepts, or search topics + "
           "extras); overlap = Jaccard of its stems with FL-aug's; key terms = per topic, the share of its key terms "
           "(day 1's rare title/description words) in its relevant folders' texts, mean over topics.", "",
           md_table(["text", "words", "distinct stems", "overlap with FL-aug", "key-term share (relevant folders)"],
                    rows), ""]
    rows, lose = [], {}
    for cname, cfg in CONFIGS.items():
        ref = per_topic(f"{cfg}.FLAUG.BASE")
        for name, table in D2Q_TABLES.items():
            new = per_topic(f"{cfg}.{table}.BASE")
            rows.append(delta_row(f"{cname}: {name} − FL-aug", new, ref, TOPIC_IDS))
            if name == "D2Q" and new and ref:
                lose[cname] = {t: new[t] - ref[t] for t in TOPIC_IDS}
    md += ["Retrieval (nDCG@5, plain query, mean over T/TD/TDN):", "",
           md_table(["comparison", "topics", "Δ nDCG@5", "W/L", "Wilcoxon p"], rows), ""]
    # does losing a topic's key vocabulary explain losing the topic?
    dkt = {t: np.mean([(kt_share(texts["D2Q"][f], keys[t]) or 0) - (kt_share(texts["FL-aug"][f], keys[t]) or 0)
                       for f in rel[t]]) for t in TOPIC_IDS if keys[t]}
    rows = []
    for cname, d in lose.items():
        common = [t for t in dkt]
        rho, p = st.spearmanr([d[t] for t in common], [dkt[t] for t in common])
        worst = sorted(d, key=d.get)[:5]
        rows.append([cname, f"{rho:+.2f}", p, ", ".join(f"{t[-5:]} {cut(topics[t]['TITLE'], 28)} ({d[t]:+.2f})"
                                                        for t in worst)])
    md += ["Per topic: Spearman of D2Q − FL-aug (nDCG@5) with D2Q − FL-aug (key-term share of the relevant "
           "folders), and the 5 topics D2Q loses most:", "",
           md_table(["config", "ρ", "p", "largest losses"], rows), ""]
    sample = sorted(f for f in rel["T18Eval-00026"])[:1] + sorted(f for f in rel["T18Eval-00012"])[:1]
    md += ["Two relevant folders' texts side by side (00026 sesame, 00012 boat seizure):", ""]
    for fid in sample:
        md += [f"- **{fid}** FL-aug: {cut(texts['FL-aug'][fid], 420)}", f"  - D2Q+KF: {cut(texts['D2Q+KF'][fid], 420)}"]
    md += [""]


def main():
    folds = load_json(os.path.join(LUNA_ROOT, "folds.json"), {})["splits"]
    md = ["# Day 2: why GEPA and Doc2Query did not beat the hand-written prompts", "",
          "Generated by `src/dspy_experiments/analysis/gepa_d2q.py`. Exploratory.", ""]
    gepa_query(md, folds)
    gepa_folder(md, folds)
    d2q(md)
    path = os.path.join(OUT, "day2_gepa_d2q.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {os.path.relpath(path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
