"""Step 4: optimize the three query prompts with GEPA (3 arms x splits A, B, ALL = 9 runs).

Builds the scorer once, then runs the requested arm/split pairs one after another. Each run:
  1. GEPA from the hand-written instruction, stopping after --budget metric calls (default 800);
     new instructions are proposed with the generalizing reflection prompt (reflection.py)
  2. keeps the candidate with the best validation score
  3. writes programs/{arm}_{split}.json (DSPy program), .txt (instruction), _report.json

While it runs, programs/run_logs/{arm}_{split}/ records every metric call, every reflection
prompt and reply, and every instruction tried (see run_log.py); GEPA's own checkpoint is in
programs/gepa_logs/{arm}_{split}/.

A finished run is skipped, so the same command resumes a long job. An interrupted GEPA run
resumes from its log_dir. To extend a finished run, move its .json away and rerun with a larger
--budget: GEPA continues from its saved state instead of starting over. To stop a run cleanly,
create the file programs/gepa_logs/{arm}_{split}/gepa.stop.

Usage (project root):
  python -m src.dspy_experiments.optimization.optimize_query --arms filing --splits A --budget 60 \
      --tag pilot --show-feedback
  nohup python -m src.dspy_experiments.optimization.optimize_query --arms filing core_themes docs \
      --splits A B ALL > data/llm_calls_luna/logs/step4.out 2>&1 &
"""
import argparse
import os
import time
import traceback

import dspy

from src.dspy_experiments import lm as _lm  # noqa: F401  (configures DSPy: task LM, adapter, cache)
from src.dspy_experiments.common import LUNA_ROOT, load_json, log, save_json
from src.dspy_experiments.lm import REFLECTION_LM, TASK_LM
from src.dspy_experiments.optimization.feedback import MAX_LISTED, OBJECTIVE, make_metric
from src.dspy_experiments.optimization.query_programs import (ARMS, PROGRAMS_DIR, instruction_of,
                                                              make_examples, program_inputs,
                                                              the_predictor)
from src.dspy_experiments.optimization.reflection import PROMPT_TEMPLATE, make_proposer
from src.dspy_experiments.optimization.run_log import RunTrace, instruction_id
from src.dspy_experiments.optimization.scorer import OPT_SEEDS, SCORER_VERSION, MultiSeedScorer

FOLDS_PATH = os.path.join(LUNA_ROOT, "folds.json")


def lm_settings(lm):
    return {"model": lm.model, **{k: v for k, v in lm.kwargs.items() if isinstance(v, (str, int, float, bool))}}


def per_example(res, i, valset):
    """Validation score of candidate i on each (topic, formulation)."""
    out = {}
    for k, v in res.val_subscores[i].items():
        ex = valset[k] if isinstance(k, int) and k < len(valset) else None
        out[f"{ex.topic_id}|{ex.qf}" if ex else str(k)] = round(v, 4)
    return out


def run_one(arm, split, splits, scorer, budget, threads, tag, show_feedback=False):
    name = f"{arm}_{split}" + (f"_{tag}" if tag else "")
    out = os.path.join(PROGRAMS_DIR, name)
    if os.path.exists(f"{out}.json"):
        log(f"{name}: already done, skipping")
        return
    train_ids, val_ids = splits[split]["train"], splits[split]["val"]
    trainset, valset = make_examples(train_ids), make_examples(val_ids)
    student = ARMS[arm][0]()
    seed_signature = the_predictor(student).signature
    log_dir = os.path.join(PROGRAMS_DIR, "gepa_logs", name)       # GEPA's state is saved here
    resumed = os.path.exists(os.path.join(log_dir, "gepa_state.bin"))

    trace = RunTrace(name)
    trace.event(f"{'RESUMING' if resumed else 'START'}: GEPA on {len(train_ids)} train / {len(val_ids)} val "
                f"topics ({len(trainset)} / {len(valset)} examples), budget {budget} metric calls, "
                f"objective {OBJECTIVE[arm]}, {threads} threads")
    save_json(trace.path("config.json"), {
        "name": name, "arm": arm, "split": split, "budget": budget, "threads": threads,
        "objective": OBJECTIVE[arm], "max_listed": MAX_LISTED, "scorer_version": SCORER_VERSION,
        "opt_seeds": list(OPT_SEEDS), "task_lm": lm_settings(TASK_LM),
        "reflection_lm": lm_settings(REFLECTION_LM), "reflection_prompt": PROMPT_TEMPLATE, "gepa_log_dir": log_dir, "resumed": resumed,
        "train": train_ids, "val": val_ids, "seed_instruction": seed_signature.instructions,
        "seed_instruction_id": instruction_id(seed_signature.instructions)})
    # What the task model receives for one example (instruction + inputs), rendered by the adapter.
    first = trainset[0]
    save_json(trace.path("task_prompt.json"), {
        "topic_id": first.topic_id, "qf": first.qf,
        "messages": dspy.settings.adapter.format(seed_signature, demos=[],
                                                 inputs=program_inputs(arm, first.information_need))})

    metric = make_metric(scorer, arm, trace)     # docs: W only; filing, core_themes: (W + B) / 2
    gepa = dspy.GEPA(metric=metric, reflection_lm=REFLECTION_LM, instruction_proposer=make_proposer(REFLECTION_LM),
                     max_metric_calls=budget,
                     num_threads=threads, seed=0, track_stats=True, log_dir=log_dir)
    if show_feedback:   # pilot: print what the reflection model will read for the first training topic
        for ex in make_examples(train_ids[:1]):
            fb = metric(ex, student(**ex.inputs()), None, "pilot", None).feedback
            trace.event(f"feedback ({ex.topic_id}, {ex.qf}): {fb}")
    t0 = time.time()
    trace.start(REFLECTION_LM)
    try:
        with dspy.track_usage() as usage:
            optimized = gepa.compile(student, trainset=trainset, valset=valset)
    except BaseException as e:
        trace.event(f"STOPPED by {e!r}; rerun the same command to resume\n{traceback.format_exc()}")
        raise
    finally:
        trace.stop()
    res = optimized.detailed_results

    # Every candidate, best validation score first; keep the best.
    cands = []
    for i in sorted(range(len(res.candidates)), key=lambda i: -res.val_aggregate_scores[i]):
        text = instruction_of(res.candidates[i])
        cands.append({"candidate": i, "val_score": round(res.val_aggregate_scores[i], 4),
                      "parents": res.parents[i], "found_at_call": res.discovery_eval_counts[i],
                      "instruction_id": instruction_id(text), "instruction": text})
    chosen = res.best_idx
    program = res.candidates[chosen]

    os.makedirs(PROGRAMS_DIR, exist_ok=True)
    program.save(f"{out}.json")
    with open(f"{out}.txt", "w", encoding="utf-8") as f:
        f.write(instruction_of(program).strip() + "\n")
    trace.candidates_md(cands, res.parents, chosen)
    save_json(f"{out}_report.json", {
        "arm": arm, "split": split, "objective": OBJECTIVE[arm], "train": train_ids, "val": val_ids,
        "seed_val_score": round(res.val_aggregate_scores[0], 4),
        "chosen": {"candidate": chosen, "val_score": round(res.val_aggregate_scores[chosen], 4),
                   "found_at_call": res.discovery_eval_counts[chosen]},
        "budget": budget,
        "n_candidates": len(res.candidates),
        "metric_calls": res.total_metric_calls, "full_val_evals": res.num_full_val_evals,
        "minutes": round((time.time() - t0) / 60, 1),
        "resumed": resumed,          # if true, minutes and tokens cover only the last session
        "tokens": usage.get_total_tokens(),
        "val_per_example": {"seed": per_example(res, 0, valset), "chosen": per_example(res, chosen, valset)},
        "run_log_dir": trace.dir,
        "candidates": cands,
    })
    trace.event(f"seed {res.val_aggregate_scores[0]:.4f} -> chosen #{chosen} "
                f"{res.val_aggregate_scores[chosen]:.4f}, found at call {res.discovery_eval_counts[chosen]} of {budget} "
                f"({len(res.candidates)} candidates)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["filing", "core_themes", "docs"], choices=list(ARMS))
    ap.add_argument("--splits", nargs="+", default=["A", "B", "ALL"], choices=["A", "B", "ALL"])
    ap.add_argument("--budget", type=int, default=800, help="metric calls per run (pilot: 60)")
    ap.add_argument("--show-feedback", action="store_true", help="print the feedback for one topic first")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tag", default="", help="suffix for output names, e.g. pilot")
    args = ap.parse_args()

    splits = load_json(FOLDS_PATH, None)["splits"]
    scorer = MultiSeedScorer()
    for arm in args.arms:
        for split in args.splits:
            run_one(arm, split, splits, scorer, args.budget, args.threads, args.tag, args.show_feedback)


if __name__ == "__main__":
    main()
