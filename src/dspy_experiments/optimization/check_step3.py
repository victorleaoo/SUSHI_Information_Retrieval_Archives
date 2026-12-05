"""Step 3 checks: the scorer agrees with the normal pipeline, is fast enough, and is deterministic.

The reference pipeline is running_experiments.py (exact-MaxSim ColBERT), which produced the reported
runs, not run_new_experiments.py's PLAID runs.

Usage (project root):
  python -m src.dspy_experiments.optimization.check_step3 \
      --sense-topic <submarine topic ID> --sense-expansion "DEFENSE AFFAIRS: MILITARY ASSISTANCE"
"""
import argparse
import os
import statistics
import tempfile
import time

from src.dspy_experiments.common import LUNA_ROOT, load_sample, log
from src.dspy_experiments.optimization.scorer import MultiSeedScorer
from src.dspy_experiments import running_experiments as rx


def equivalence(scorer, seed=7, qf="TD"):
    """Seed 7 through running_experiments' Engine (W.TOFS.s---2.c and -.----.-.b) vs the scorer."""
    eng = rx.Engine(os.path.join(LUNA_ROOT, "hw"), tempfile.mkdtemp(prefix="check_step3_"))
    eng.gen.ecf = load_sample(seed)
    data = eng.training_data(allfl=False, folder_aug=None)
    eng.gen.relations = eng.gen.create_folder_relations_for_expansion(data)
    q = (qf, None)
    raw = {r: eng.raw_rankings(rx.DOC_RANKERS[r], data, {q}, "[equivalence]") for r in rx.W}
    allfl = eng.allfl_lists({"c": {q}, "b": {q}}, None, "[equivalence]")
    w_ref = {r["Id"]: r["RankedList"]
             for r in eng.derive_doc(rx.CONFIGS["W.TOFS.s---2.c"], raw, q, allfl[("c", q)])}
    b_ref = {r["Id"]: r["RankedList"] for r in allfl[("b", q)]}
    worst = 0.0
    for arm, ref, mine_of in (("W.TOFS.s---2.c", w_ref, lambda m: m["w_top10"][seed]),
                              ("-.----.-.b", b_ref, lambda m: m["bm25_top10"])):
        diffs, same = [], 0
        for t in sorted(scorer.qrels):
            mine = scorer.score(t, qf, "", use_cache=False)
            p = scorer.ndcg10(t, ref[t])
            m = mine["w_per_seed"][seed] if arm.startswith("W") else mine["allfl_bm25"]
            diffs.append(abs(p - m))
            same += ref[t][:10] == mine_of(mine)
        log(f"Equivalence {arm} (seed {seed}, {qf}): identical top 10 for {same}/{len(diffs)} topics; "
            f"nDCG@10 |diff| mean {statistics.mean(diffs):.4f}, max {max(diffs):.4f}")
        worst = max(worst, max(diffs))
    return worst


def speed(scorer, n=20):
    topics = sorted(scorer.qrels)
    t0 = time.time()
    for i in range(n):
        t = topics[i % len(topics)]
        scorer.score(t, "TD", f"speed test {i} {scorer.topics[topics[-1 - i % len(topics)]]['TITLE']}",
                     use_cache=False)
    per_call = (time.time() - t0) / n
    log(f"Speed: {per_call:.2f} s per score() call")
    return per_call


def determinism(scorer):
    t = sorted(scorer.qrels)[0]
    a = scorer.score(t, "TDN", "determinism check", use_cache=False)
    b = scorer.score(t, "TDN", "determinism check", use_cache=False)
    same = a["w_top10"] == b["w_top10"] and a["bm25_top10"] == b["bm25_top10"]
    log(f"Determinism: {'identical' if same else 'DIFFERENT'} rankings for the same query")
    return same


def sense(scorer, topic, expansion):
    for qf in ("T", "TD", "TDN"):
        plain, expanded = scorer.score(topic, qf, ""), scorer.score(topic, qf, expansion)
        log(f"Sense ({topic}, {qf}): plain {plain['score']:.3f} -> expanded {expanded['score']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sense-topic")
    ap.add_argument("--sense-expansion", default="DEFENSE AFFAIRS: MILITARY ASSISTANCE")
    args = ap.parse_args()
    scorer = MultiSeedScorer()
    equivalence(scorer)
    speed(scorer)
    determinism(scorer)
    if args.sense_topic:
        sense(scorer, args.sense_topic, args.sense_expansion)


if __name__ == "__main__":
    main()
