"""BM25F field weights for TOGS, tuned as in EVIA (2026-12-29): all documents (A-), plain TD query, all 45 topics, BM25F
alone, a folder scores its best document, nDCG@10. Only the F field changed (label + scope note + the `g` gist), so F gets
a fine grid (pass 1) and the other fields one pass around the winner (pass 2). EVIA's weights are the starting point.

  python3 -m src.dspy_experiments.tuned.bm25f build
  python3 -m src.dspy_experiments.tuned.bm25f run --stage 1 --part 0 --parts 6     (one process per part; resumes)
  python3 -m src.dspy_experiments.tuned.bm25f show
"""
import argparse
import itertools
import json
import os
import sys
import time

import pandas as pd

from src.dspy_experiments.common import LUNA_ROOT, PROJECT_ROOT, folder_desc_path, load_json, log

SRC = os.path.join(PROJECT_ROOT, "src")
sys.path.insert(0, SRC)
OUT = os.path.join(PROJECT_ROOT, "data", "tuning_gist")
INDEX = os.path.join(OUT, "index_A_TOGS")
FIELDS = ["title", "ocr", "folderlabel", "summary"]
START = {"title": (3.0, 0.5), "ocr": (0.5, 0.4), "folderlabel": (1.3, 0.65), "summary": (1.0, 1.5)}  # EVIA's (w, c)
F_W = [0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.3, 2.0]
F_C = [0.1, 0.3, 0.5, 0.65, 0.85, 1.5]
OTHERS = {"title": ([1.0, 2.0, 4.0, 5.0], [0.3, 0.85, 1.5]), "ocr": ([0.25, 1.0, 2.0], [0.2, 0.65, 0.85]),
          "summary": ([0.5, 2.0, 3.0], [0.5, 0.85, 2.0])}


def topics():
    raw = load_json(os.path.join(SRC, "data_creation", "topics_output.txt"), None)
    clean = lambda s: "".join(ch for ch in s if (ch.isascii() and ch.isalnum()) or ch.isspace())  # BM25Model.search's
    return pd.DataFrame([{"qid": t["ID"], "query": clean(f"{t['TITLE']}. {t['DESCRIPTION']}")} for t in raw.values()])


def qrels():
    out = {}
    with open(os.path.join(PROJECT_ROOT, "qrels", "formal-folder-qrel.txt")) as f:
        for line in f:
            q, _, folder, rel = line.rstrip("\n").split("\t")
            out.setdefault(q, {})[folder] = int(rel)
    return out


def start_pt():
    import pyterrier as pt
    if not pt.java.started():
        pt.java.init()
    pt.java.set_log_level("ERROR")
    return pt


def build():
    os.chdir(SRC)
    from run_generator import RunGenerator
    pt = start_pt()
    g = RunGenerator()
    g.ecf = load_json(os.path.join(PROJECT_ROOT, "ecf", "random_generated", "ECF_ALL_TRAINING_SET.json"), None)
    g.current_searching_field = FIELDS
    g.folder_label_augmented = True
    folders = load_json(folder_desc_path(os.path.join(LUNA_ROOT, "hw")), None)["folders"]
    g._folder_label_augmentation_cache = {f: e for f, e in folders.items() if e.get("valid")}
    data = [{k: d[k] for k in ("docno", "folder", *FIELDS)} for d in g.prepare_training_data()]
    log(f"{len(data)} documents, {len({d['folder'] for d in data})} folders; F field of the first: "
        f"{data[0]['folderlabel'][:200]!r}")
    pt.IterDictIndexer(INDEX, meta={"docno": 20, "folder": 20}, text_attrs=FIELDS, meta_reverse=["docno"], overwrite=True,
                       fields=True).index(data)
    log("index built")


def settings(stage):
    if stage == 1:
        return [{**START, "folderlabel": wc} for wc in itertools.product(F_W, F_C)]
    if len(results(1)) < len(F_W) * len(F_C):
        raise SystemExit("pass 1 is not finished")
    base = best(1)
    out = [base]
    for field, (ws, cs) in OTHERS.items():
        out += [{**base, field: (w, base[field][1])} for w in ws] + [{**base, field: (base[field][0], c)} for c in cs]
    return out


def key(s):
    return "|".join(f"{s[f][0]},{s[f][1]}" for f in FIELDS)


def results(stage=None):
    out = {}
    for name in sorted(os.listdir(OUT)):
        if name.startswith("bm25f_") and name.endswith(".jsonl"):
            with open(os.path.join(OUT, name)) as f:
                for line in f:
                    if not line.endswith("\n"):
                        continue  # cut by a stop in the middle of a write: that setting runs again
                    r = json.loads(line)
                    if stage is None or r["stage"] == stage:
                        out[r["key"]] = r
    return out


def best(stage=None):
    k = max(results(stage).values(), key=lambda r: (round(r["ndcg10"], 6), r["key"]))["key"]  # the same winner every time
    return dict(zip(FIELDS, [tuple(map(float, p.split(","))) for p in k.split("|")]))


def winner():
    """{field: (w, c)}: the best setting, once both passes are complete."""
    done = results()
    if len(results(1)) < len(F_W) * len(F_C) or any(key(s) not in done for s in settings(2)):
        raise SystemExit("the BM25F tuning is not finished: run scripts/tune_bm25f.sh again")
    return best()


def run(stage, part, parts):
    import pytrec_eval
    pt = start_pt()
    index = pt.IndexFactory.of(os.path.join(INDEX, "data.properties"))
    q, rel = topics(), qrels()
    evaluator = pytrec_eval.RelevanceEvaluator(rel, {"ndcg_cut_10", "ndcg_cut_5"})
    done = results()
    todo = [s for i, s in enumerate(settings(stage)) if i % parts == part and key(s) not in done]
    for s in todo:
        t0 = time.time()
        controls = {f"{x}.{i}": s[f][j] for i, f in enumerate(FIELDS) for j, x in enumerate("wc")}
        df = pt.terrier.Retriever(index, wmodel="BM25F", controls=controls, metadata=["docno", "folder"],
                                  num_results=1000).transform(q)
        scores = {}
        for qid, folder, score in zip(df["qid"], df["folder"], df["score"]):
            by_folder = scores.setdefault(qid, {})
            by_folder[folder] = max(float(score), by_folder.get(folder, float("-inf")))
        m = evaluator.evaluate(scores)
        per_topic = {t: round(m[t]["ndcg_cut_10"], 5) if t in m else 0.0 for t in q["qid"]}
        row = {"stage": stage, "key": key(s), "ndcg10": sum(per_topic.values()) / len(per_topic),
               "ndcg5": sum(m[t]["ndcg_cut_5"] for t in m) / len(per_topic), "per_topic": per_topic}
        with open(os.path.join(OUT, f"bm25f_stage{stage}_part{part}.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        log(f"part {part}: {row['key']} nDCG@10 {row['ndcg10']:.4f} ({time.time() - t0:.0f}s)")
    log(f"part {part}: done")


def show():
    r = sorted(results().values(), key=lambda x: -x["ndcg10"])
    print(f"{len(r)} settings; key = title|ocr|F|summary, each w,c")
    for x in r[:12]:
        print(f"  stage {x['stage']}  {x['key']:<44} nDCG@10 {x['ndcg10']:.4f}  nDCG@5 {x['ndcg5']:.4f}")
    start = results().get(key(START))
    if start:
        print(f"  EVIA's weights: {start['key']} nDCG@10 {start['ndcg10']:.4f}  nDCG@5 {start['ndcg5']:.4f}")
    s1 = {tuple(map(float, x["key"].split("|")[2].split(","))): x["ndcg10"] for x in results(1).values()}
    print("  F weight (rows) x normalization (columns), nDCG@10:\n        " + " ".join(f"{c:>6}" for c in F_C))
    for w in F_W:
        print(f"  {w:>5} " + " ".join(f"{s1.get((w, c), float('nan')):6.3f}" for c in F_C))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["build", "run", "show"])
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    {"build": build, "run": lambda: run(a.stage, a.part, a.parts), "show": show}[a.what]()
