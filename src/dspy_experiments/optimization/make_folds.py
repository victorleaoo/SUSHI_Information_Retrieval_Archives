"""Step 3: per-topic baselines and the topic folds.

Writes data/llm_calls_luna/folds.json:
  baseline : per topic, the unexpanded score for T, TD, TDN and their mean
  splits   : A, B and ALL, each with GEPA's train and val topics; A and B also list the
             topics their optimized prompt is later applied to (the other fold)

Usage (project root):
  python -m src.dspy_experiments.optimization.make_folds
"""
import statistics

from src.dspy_experiments.common import LUNA_ROOT, log, save_json
from src.dspy_experiments.optimization.scorer import OPT_SEEDS, SCORER_VERSION, MultiSeedScorer

QFS = ("T", "TD", "TDN")
FOLDS_PATH = f"{LUNA_ROOT}/folds.json"


def by_baseline(topic_ids, baseline):
    """Hardest topic first; the topic ID breaks ties, so the order is deterministic."""
    return sorted(topic_ids, key=lambda t: (baseline[t]["mean"], t))


def train_val(topic_ids, baseline):
    """Every third topic in baseline order goes to validation: about 2/3 train, 1/3 val,
    with easy and hard topics on both sides."""
    ordered = by_baseline(topic_ids, baseline)
    val = ordered[1::3]
    return {"train": [t for t in ordered if t not in val], "val": val}


def make_splits(baseline):
    ordered = by_baseline(list(baseline), baseline)
    fold = {"A": ordered[0::2], "B": ordered[1::2]}          # alternate: 23 and 22 topics
    splits = {}
    for name, other in (("A", "B"), ("B", "A")):
        splits[name] = {**train_val(fold[name], baseline), "apply_to": sorted(fold[other])}
    splits["ALL"] = {**train_val(ordered, baseline), "apply_to": []}
    return splits


def main():
    scorer = MultiSeedScorer()
    baseline = {}
    for i, t in enumerate(sorted(scorer.qrels), 1):
        scores = {qf: scorer.score(t, qf, "") for qf in QFS}
        baseline[t] = {**{qf: round(s["score"], 4) for qf, s in scores.items()},
                       **{f"{qf}_w": round(s["w"], 4) for qf, s in scores.items()},
                       **{f"{qf}_allfl_bm25": round(s["allfl_bm25"], 4) for qf, s in scores.items()}}
        baseline[t]["mean"] = round(statistics.mean(baseline[t][qf] for qf in QFS), 4)
        log(f"{i}/{len(scorer.qrels)} {t}: baseline {baseline[t]['mean']:.3f}")

    splits = make_splits(baseline)
    for name, s in splits.items():
        topics = s["train"] + s["val"]
        log(f"{name}: {len(s['train'])} train + {len(s['val'])} val topics, mean baseline "
            f"{statistics.mean(baseline[t]['mean'] for t in topics):.3f}")
    save_json(FOLDS_PATH, {"scorer_version": SCORER_VERSION, "opt_seeds": list(OPT_SEEDS),
                           "rule": "sort by mean baseline; folds alternate; every third topic of "
                                   "each split (in baseline order) is validation",
                           "baseline": baseline, "splits": splits})
    log(f"Wrote {FOLDS_PATH}")


if __name__ == "__main__":
    main()
