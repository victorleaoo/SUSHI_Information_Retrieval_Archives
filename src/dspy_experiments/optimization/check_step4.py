"""Step 4 checks: one table of the 9 runs, and an early out-of-sample test.

For each arm, the fold-A program is applied to fold-B topics (and B to A), with the 5-seed scorer,
next to the hand-written instruction on the same topics. This costs about 800 LLM calls in total
and previews, before Step 6, whether the optimized prompts generalize.

Writes to data/llm_calls_luna/programs/:
  transfer_check.json            mean W, B and (W + B) / 2 per arm and direction: plain, hand-written, optimized
  transfer_check_examples.jsonl  every transfer example: topic, formulation, which prompt, model
                                 output, expansion and its scores (appended per run of this script)

Usage (project root):
  python -m src.dspy_experiments.optimization.check_step4 [--no-transfer]
"""
import argparse
import json
import os
import statistics
from datetime import datetime

import dspy

from src.dspy_experiments import lm as _lm  # noqa: F401
from src.dspy_experiments.common import LUNA_ROOT, load_json, log, save_json
from src.dspy_experiments.optimization.feedback import OBJECTIVE
from src.dspy_experiments.optimization.query_programs import (ARMS, PROGRAMS_DIR, load_program,
                                                              make_examples)
from src.dspy_experiments.optimization.run_log import instruction_id
from src.dspy_experiments.optimization.scorer import MultiSeedScorer

EXAMPLES_PATH = os.path.join(PROGRAMS_DIR, "transfer_check_examples.jsonl")


def runs_table():
    print(f"{'run':<18}{'objective':>10}{'seed val':>9}{'chosen':>8}{'gain':>8}{'cands':>7}"
          f"{'found at':>10}{'min':>6}")
    for arm in ARMS:
        for split in ("A", "B", "ALL"):
            r = load_json(os.path.join(PROGRAMS_DIR, f"{arm}_{split}_report.json"), None)
            if r is None:
                print(f"{arm + '_' + split:<18}  (not run)")
                continue
            gain = r["chosen"]["val_score"] - r["seed_val_score"]
            found = r["chosen"]["found_at_call"] / r["budget"]     # share of the budget used when found
            print(f"{arm + '_' + split:<18}{OBJECTIVE[arm]:>10}{r['seed_val_score']:>9.3f}{r['chosen']['val_score']:>8.3f}"
                  f"{gain:>+8.3f}{r['n_candidates']:>7}{found:>10.0%}{r['minutes']:>6.0f}"
                  + ("   <- still improving" if r["chosen"]["candidate"] > 0 and found >= 0.75 else ""))


def mean_scores(program, topic_ids, scorer, label):
    """Mean W, B and (W + B) / 2 of a program's expansions over the topics' 3 formulations.
    Every example is also appended to transfer_check_examples.jsonl."""
    examples = make_examples(topic_ids)
    preds = program.batch(examples, num_threads=8, max_errors=len(examples), disable_progress_bar=True)
    rs = []
    with open(EXAMPLES_PATH, "a", encoding="utf-8") as f:
        for ex, p in zip(examples, preds):
            expansion = (getattr(p, "expansion", "") or "").strip()
            r = scorer.score(ex.topic_id, ex.qf, expansion)
            rs.append(r)
            outputs = {k: v for k, v in dict(p.items() if hasattr(p, "items") else {}).items()
                       if k not in ("expansion", "instruction")}
            f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **label,
                                "topic_id": ex.topic_id, "qf": ex.qf,
                                "instruction_id": instruction_id(getattr(p, "instruction", "") or ""),
                                "w": round(r["w"], 4), "allfl_bm25": round(r["allfl_bm25"], 4),
                                "score": round(r["score"], 4), "outputs": outputs,
                                "expansion": expansion}, ensure_ascii=False, default=str) + "\n")
    return {k: round(statistics.mean(r[k] for r in rs), 4) for k in ("w", "allfl_bm25", "score")}


def transfer(scorer, splits):
    out = {}
    for arm, (cls, _) in ARMS.items():
        for split, other in (("A", "B"), ("B", "A")):
            path = os.path.join(PROGRAMS_DIR, f"{arm}_{split}.json")
            if not os.path.exists(path):
                continue
            targets, key = splits[split]["apply_to"], OBJECTIVE[arm]
            plain = {k: round(statistics.mean(scorer.score(t, qf, "")[k] for t in targets
                                              for qf in ("T", "TD", "TDN")), 4)
                     for k in ("w", "allfl_bm25", "score")}
            run = f"{arm}_{split}->{other}"
            hand = mean_scores(cls(), targets, scorer, {"run": run, "prompt": "hand_written"})
            opt = mean_scores(load_program(arm, split), targets, scorer, {"run": run, "prompt": "optimized"})
            out[run] = {"objective": key, "plain": plain, "hand_written": hand, "optimized": opt}
            log(f"{arm}: trained on {split}, tested on {other}, objective {key}: plain {plain[key]:.3f}, "
                f"hand-written {hand[key]:.3f}, optimized {opt[key]:.3f}   "
                f"(W {hand['w']:.3f} -> {opt['w']:.3f}, B {hand['allfl_bm25']:.3f} -> {opt['allfl_bm25']:.3f})")
    save_json(os.path.join(PROGRAMS_DIR, "transfer_check.json"), out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-transfer", action="store_true")
    args = ap.parse_args()
    runs_table()
    if not args.no_transfer:
        splits = load_json(os.path.join(LUNA_ROOT, "folds.json"), None)["splits"]
        with dspy.track_usage() as usage:
            transfer(MultiSeedScorer(), splits)
        log(f"Tokens: {usage.get_total_tokens()}")


if __name__ == "__main__":
    main()
