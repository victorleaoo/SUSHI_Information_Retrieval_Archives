"""Steps after the BM25F tuning (reports/tuned_runs_plan.md), on the 5 optimization samples, which are never reported.

  python3 -m src.dspy_experiments.tuned.fusion rankings   GPU, once: saves the rankings the next two read
  python3 -m src.dspy_experiments.tuned.fusion weights    chooses the final weights on `g` -> data/tuning_gist/weights.json
  python3 -m src.dspy_experiments.tuned.fusion ranks      compares the propagation variants, maximum rank 1, 2 and 3

The final weights follow EVIA: plain TD query, all 45 topics, nDCG@10. Each ranker of folder label search (b, c, e and the
equal-weight b + e) is fused with W.TOGS.---- (weight 1, no propagation). Equal scores: the smaller weight.
"""
import argparse
import os
import pickle
import sys
import warnings

import numpy as np

from src.dspy_experiments.common import PROJECT_ROOT, load_json, load_sample, log, save_json
from src.dspy_experiments.tuned import bm25f, plan

GRID = [0.35, 0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 8.0]
SAMPLES = os.path.join(plan.TUNING_DIR, "optimization_samples.json")
RANKINGS = os.path.join(plan.TUNING_DIR, "rankings.pkl")
KEYS = [(qt, q) for qt in plan.QUERY_TYPES for q in plan.QUERIES]


def optimization_samples(engine):
    """{seed: ECF}, drawn once and saved. data/raw/N1906 lost an empty folder on 2026-12-05 that took a sampling slot, so
    it is put back in memory; seed 1 must then give its pinned sample."""
    saved = load_json(SAMPLES, None)
    if saved is None:
        loader = engine.gen.loader
        loader.full_collection["N1906"].setdefault("(empty folder removed 2026-12-05)", [])
        docs = lambda ecf: ecf["ExperimentSets"][0]["TrainingDocuments"]
        if docs(loader.create_random_ecf(1, "uniform", docs_per_box=5)) != docs(load_sample(1)):
            raise SystemExit("this copy of data/raw does not draw the pinned sample of seed 1: stop and call Claude")
        saved = {str(s): loader.create_random_ecf(s, "uniform", docs_per_box=5) for s in plan.OPT_SEEDS}
        save_json(SAMPLES, saved)
        log(f"samples drawn and saved: {SAMPLES}")
    return {int(s): ecf for s, ecf in saved.items()}


def rankings():
    from src.dspy_experiments.tuned import worker
    from src.dspy_experiments.tuned.engine import TunedEngine, query_keys
    chosen = {f: list(wc) for f, wc in bm25f.winner().items()}
    log(f"BM25F weights (w, c): {chosen}")
    engine, keys = TunedEngine(chosen), query_keys()
    samples = optimization_samples(engine)  # first: a wrong draw must stop before the long part
    out = {"bm25f": chosen, "topics": engine.topic_ids, "folders": {}, "docs": {}, "seen": {}, "relations": {}}
    for text in "fg":
        lists = engine.folder_lists(text, plan.RANKERS, set(keys.values()), None, f"[{text}]")
        out["folders"][text] = {(r, k): lists[(r, q)] for r in plan.RANKERS for k, q in keys.items()}
    for seed, ecf in samples.items():
        out["relations"][seed] = engine.use_sample(ecf)
        out["seen"][seed] = sorted({d.split("/")[1] for d in ecf["ExperimentSets"][0]["TrainingDocuments"]})
        for text in "fg":
            docs = engine.document_rankings(text, set(keys.values()), None, f"[seed {seed}][{text}]")
            out["docs"][(seed, text)] = {k: [worker.document_scores(d) for d in docs[q]] for k, q in keys.items()}
    with open(RANKINGS + ".tmp", "wb") as f:
        pickle.dump(out, f)
    os.replace(RANKINGS + ".tmp", RANKINGS)
    log(f"saved {RANKINGS}")


class Scorer:
    """nDCG and AP^u per topic of a list of rankings (all 45 topics; AP^u is NaN where it is not defined)."""

    def __init__(self, topics):
        import pytrec_eval
        sys.path.insert(0, os.path.join(PROJECT_ROOT, "web_app"))
        import utils_ap
        self.ua, self.topics, self.rel = utils_ap, topics, utils_ap.load_qrels()
        self.ev = pytrec_eval.RelevanceEvaluator(bm25f.qrels(), {"ndcg_cut_5", "ndcg_cut_10"})

    def ndcg(self, lists, k):
        m = self.ev.evaluate({t: {f: float(-i) for i, f in enumerate(x)} for t, x in zip(self.topics, lists)})
        return np.array([m[t][f"ndcg_cut_{k}"] if t in m else 0.0 for t in self.topics])

    def apu(self, lists, seen):
        return np.array([self.ua.uap(x[:20], self.rel[t], seen) if self.rel[t] - seen else np.nan
                         for t, x in zip(self.topics, lists)], dtype=float)


def load_rankings():
    if not os.path.isfile(RANKINGS):
        raise SystemExit(f"{RANKINGS} does not exist: run `fusion rankings` first")
    with open(RANKINGS, "rb") as f:
        data = pickle.load(f)
    if data["bm25f"] != {f: list(wc) for f, wc in bm25f.winner().items()}:
        raise SystemExit("the BM25F weights changed after `fusion rankings`: run it again")
    return data


def choose(grid, scores):
    """(the weight with the highest score, whether it is at an end of the grid). Equal scores: the smaller weight."""
    best = max(range(len(grid)), key=lambda i: (round(scores[i], 6), -grid[i]))
    return grid[best], best in (0, len(grid) - 1)


def tune_weights():
    from src.dspy_experiments.tuned import worker
    data = load_rankings()
    topics, score, key = data["topics"], Scorer(data["topics"]), ("TD", "-")
    docs = {s: [worker.ranked_folders(df) for df in data["docs"][(s, "g")][key]] for s in plan.OPT_SEEDS}
    print("\nFinal weight of folder label search (`g`) against W.TOGS.---- (weight 1)")
    print(f"plain TD query, 5 samples, nDCG@10. Document search alone: "
          f"{np.mean([score.ndcg(docs[s], 10).mean() for s in plan.OPT_SEEDS]):.4f}\n")
    print("weight " + "".join(f"{w:>8}" for w in GRID) + "   best   ALLFL alone")
    final, table, at_end = {}, {}, []
    for r in plan.RANKERS:
        lists = data["folders"]["g"][(r, key)]
        rows = [float(np.mean([score.ndcg(worker.fuse(topics, docs[s], lists, w, "g"), 10).mean() for s in plan.OPT_SEEDS]))
                for w in GRID]
        final[r], end = choose(GRID, rows)
        at_end += [r] if end else []
        table[r] = dict(zip(map(str, GRID), rows))
        print(f"{'b+e' if r == 'y' else r:<7}" + "".join(f"{x:8.4f}" for x in rows)
              + f"{final[r]:>7}   {score.ndcg(lists, 10).mean():.4f}")
    save_json(plan.WEIGHTS_PATH, {
        "tuned_on": "g, as EVIA: plain TD query, all 45 topics, nDCG@10; BM25F on all documents, the final weights on "
                    f"W.TOGS.---- over the U5 samples {list(plan.OPT_SEEDS)}",
        "bm25f": data["bm25f"], "final": final, "plain_label_final": plan.PLAIN_FINAL, "scores": table})
    print(f"\nsaved {plan.WEIGHTS_PATH}")
    if at_end:
        print(f"ATTENTION: the best weight is at an end of the range for {', '.join(at_end)}. Show this to Claude.")


_JOB = None  # (rankings, weights, scorer): read by the worker processes, which are copies of this one

VARIANTS = [(None, 0)] + [(rel, k) for rel in plan.RELATIONS for k in plan.MAX_RANKS]
SYSTEMS = (None, *plan.BLOCK3_RANKERS)


def _rank_job(text, seed, key):
    """{variant: {system: (nDCG@5 per topic, AP^u per topic)}} of one text, sample and query."""
    from src.dspy_experiments.tuned import worker
    data, tuned, score = _JOB
    docs, seen, out = data["docs"][(seed, text)][key], set(data["seen"][seed]), {}
    for rel, k in VARIANTS:
        base = [worker.ranked_folders(df, data["relations"][seed], rel, k) for df in docs]
        out[(rel, k)] = {}
        for r in SYSTEMS:
            weight = plan.PLAIN_FINAL if text == "f" else tuned["final"].get(r)
            x = base if r is None else worker.fuse(data["topics"], base, data["folders"][text][(r, key)], weight, text)
            out[(rel, k)][r] = score.ndcg(x, 5), score.apu(x, seen)
    return out


def compare_ranks(workers):
    global _JOB
    from src.dspy_experiments.tuned import worker
    data = load_rankings()
    _JOB = data, plan.load_weights(), Scorer(data["topics"])
    print("\nPropagation variants on the 5 optimization samples: mean over T and TD, the 4 query texts and the samples.")
    print("Change against the same run without propagation: nDCG@5 / MAP^u")
    with worker.Pool(workers) as pool:
        futures = {t: [pool.submit(_rank_job, t, s, k) for s in plan.OPT_SEEDS for k in KEYS] for t in "fg"}
        for text, jobs in futures.items():
            jobs = [f.result() for f in jobs]
            mean = {}
            for v in VARIANTS:
                mean[v] = {}
                for r in SYSTEMS:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)  # topics without an unseen relevant folder
                        u = np.nanmean([j[v][r][1] for j in jobs], axis=0)
                    mean[v][r] = np.mean([j[v][r][0] for j in jobs]), np.nanmean(u)
            base = mean[(None, 0)]
            print(f"\n{'text ' + text:<16}" + "".join(f"{'W alone' if r is None else 'W + ' + text + r:>18}" for r in SYSTEMS))
            print(f"{'no propagation':<16}" + "".join(f"{a:>10.3f} /{u:6.3f}" for a, u in base.values()))
            for (rel, k), row in mean.items():
                if rel:
                    print(f"{plan.RELATIONS[rel][0]}{k:<13}" + "".join(
                        f"{a - base[r][0]:>+10.3f} /{u - base[r][1]:+6.3f}" for r, (a, u) in row.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["rankings", "weights", "ranks"])
    ap.add_argument("--workers", type=int, default=6, help="ranks: number of processes")
    args = ap.parse_args()
    {"rankings": rankings, "weights": tune_weights, "ranks": lambda: compare_ranks(args.workers)}[args.what]()
