"""Step 5: optimize experiment 3's folder instruction with GEPA (splits A, B, ALL).

The describing model sees only each folder's catalogue fields (label, SNC, meaning, scope note,
dates): no documents and no evidence.

No detail specific to a research topic may reach the instruction. The reflection model is asked for
general guidance with REFLECTION_TEMPLATE (not GEPA's default prompt, which asks for "all niche and
domain specific factual information"), and every candidate is checked by the guard afterwards.

Each run:
  1. gepa.optimize with a custom adapter (FolderPromptAdapter): every proposed instruction is scored by
     re-describing all folders and ranking the split's topics on the all-folder-label BM25 index
  2. guard check of every candidate (guard.py); the best-scoring candidate that passes is kept
  3. writes programs/folder_{split}.txt (the instruction) and folder_{split}_report.json

GEPA's state and log are in programs/gepa_logs/folder_{split}/ (run_log.txt: GEPA's iteration log;
candidates.json: every candidate's text; reflections.jsonl: every reflection prompt and reply).

A finished run is skipped. An interrupted run resumes from its run_dir. To extend a finished run,
move its .txt away and rerun with a larger --proposals. To stop a run cleanly, create the file
programs/gepa_logs/folder_{split}/gepa.stop.

Usage (project root):
  python -m src.dspy_experiments.optimization.optimize_folder --splits A --proposals 2 --tag pilot --show-feedback
  nohup python -m src.dspy_experiments.optimization.optimize_folder --splits A B ALL \
      > data/llm_calls_luna/logs/step5.out 2>&1 &
"""
import argparse
import json
import os
import time
from datetime import datetime

import dspy
import gepa
from gepa.core.adapter import EvaluationBatch
from gepa.utils import MaxCandidateProposalsStopper

from src.dspy_experiments import lm as _lm  # noqa: F401  (configures DSPy: task LM, adapter, cache)
from src.dspy_experiments.common import LUNA_ROOT, load_json, log, save_json
from src.dspy_experiments.lm import REFLECTION_LM
from src.dspy_experiments.optimization.folder_scorer import FolderSide, description_checks, instruction_id
from src.dspy_experiments.optimization.guard import Guard
from src.dspy_experiments.optimization.query_programs import PROGRAMS_DIR
from src.dspy_experiments.signatures import DescribeFolder

COMPONENT = "describe_folder"
FOLDS_PATH = os.path.join(LUNA_ROOT, "folds.json")
# Ends every feedback record; the full request is in REFLECTION_TEMPLATE.
FOLDER_GUARD = ("The folder-describing model never sees this research topic: the new instruction must not name "
                "anything specific to it or to the folders above.")
# GEPA's default reflection prompt with the task explained and its last paragraph (put "all niche and
# domain specific factual information" into the instruction) replaced by a request for general guidance.
REFLECTION_TEMPLATE = """I provided an assistant with the following instructions to perform a task for me:
```
<curr_param>
```

The assistant describes one folder of an archive at a time from the folder's catalogue entry alone (label, subject code, the code's meaning, scope note, dates); it never sees the folder's documents. Every folder is described this way, the descriptions are indexed with the folder labels, and researchers' queries are searched against them. The following are research topics searched against the descriptions the instruction above produced, with the relevant folders that ranked too low, the non-relevant folders that ranked above them, and feedback on retrieval:
```
<side_info>
```

Your task is to write a new instruction for the assistant.

Read the examples and the feedback, and work out what kind of folder description would have let the relevant folders match queries like these: what to say about a folder's subject, how specific to be, which kinds of terms to list. The assistant never sees research topics, and the new instruction will describe every folder of the archive and be judged on research topics you have not seen, so it must be general:
- Give guidance for describing any folder of an archive of this kind from its catalogue entry. Do not write rules that fit only the topics or folders in these examples.
- Do not name anything specific to these research topics or to the folders and descriptions shown: no persons, organizations, places, events, commodities, products, diseases, technologies, programs or agreements taken from them, not even as examples. Refer only to kinds of things (for example "ministries", "assistance programs", "bilateral negotiations").
- Do not write subject codes (such as "POL 23-9") or folder labels, and do not copy wording from the topics, the labels or the descriptions shown. Say what the examples have in common in your own words.
- Keep the form of the assistant's output: a paragraph beginning "This folder contains" of about the same length, and a list of terms of about the same size. The outputs are checked against it.
- Keep the rule against inventing specific documents, telegram numbers or incidents that the catalogue entry and the historical record do not support.

Provide the new instruction within ``` blocks."""


# ---------------------------------------------------------------- GEPA plumbing
def make_reflect(log_path):
    """gepa calls the reflection model with a prompt string; REFLECTION_LM is a dspy.LM.
    Every call is appended to log_path: the prompt GEPA built and the reply.

    The pool is closed first: its connection sat idle through a description pass (about 5 minutes),
    and on this network (WSL2) an idle HTTPS connection is dropped silently. Reusing it hangs until
    the 600 s read timeout (seen in the pilot: a 30 s reflection took 10.5 minutes)."""
    def reflect(prompt):
        REFLECTION_LM.close()
        t0 = time.time()
        out = (REFLECTION_LM(messages=prompt) if isinstance(prompt, list) else REFLECTION_LM(prompt))[0]
        log(f"reflection: {time.time() - t0:.0f} s")
        text = out if isinstance(out, str) else out.get("text", "")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "prompt": prompt,
                                "reply": text}, ensure_ascii=False, default=str) + "\n")
        return text
    return reflect


class FolderPromptAdapter:
    propose_new_texts = None          # gepa's reflective proposer, with REFLECTION_TEMPLATE

    def __init__(self, side, seed_instruction):
        self.side, self.seed = side, seed_instruction

    def evaluate(self, batch, candidate, capture_traces=False):
        instruction = candidate[COMPONENT]
        results = [self.side.score(instruction, t) for t in batch]      # batch = topic IDs
        records = ([self.side.reflective_record(instruction, t, self.seed, FOLDER_GUARD) for t in batch]
                   if capture_traces else None)
        return EvaluationBatch(outputs=[r["rankings"]["TD"][:10] for r in results],
                               scores=[r["score"] for r in results], trajectories=records)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {c: list(eval_batch.trajectories) for c in components_to_update}


def run_one(split, splits, side, guard, proposals, minibatch, tag, show_feedback=False):
    name = f"folder_{split}" + (f"_{tag}" if tag else "")
    out = os.path.join(PROGRAMS_DIR, name)
    if os.path.exists(f"{out}.txt"):
        log(f"{name}: already done, skipping")
        return
    train_ids, val_ids = splits[split]["train"], splits[split]["val"]
    seed = DescribeFolder.instructions
    adapter = FolderPromptAdapter(side, seed)
    run_dir = os.path.join(PROGRAMS_DIR, "gepa_logs", name)
    resumed = os.path.exists(os.path.join(run_dir, "gepa_state.bin"))
    os.makedirs(run_dir, exist_ok=True)
    log(f"{name}: {'RESUMING ' if resumed else ''}GEPA on {len(train_ids)} train / {len(val_ids)} val topics, "
        f"{proposals} proposals (GEPA's log: {run_dir}/run_log.txt)")
    if show_feedback:
        log("feedback for the first training topic:\n" +
            json.dumps(side.reflective_record(seed, train_ids[0], seed, FOLDER_GUARD), indent=2, ensure_ascii=False))
    t0 = time.time()
    with dspy.track_usage() as usage:
        res = gepa.optimize(seed_candidate={COMPONENT: seed}, trainset=train_ids, valset=val_ids,
                            adapter=adapter, reflection_lm=make_reflect(os.path.join(run_dir, "reflections.jsonl")),
                            reflection_prompt_template=REFLECTION_TEMPLATE, reflection_minibatch_size=minibatch,
                            stop_callbacks=[MaxCandidateProposalsStopper(proposals)],
                            run_dir=run_dir, seed=0, display_progress_bar=True)

    # Guard: every candidate, best validation score first; keep the best that passes.
    checks = []
    for i in sorted(range(len(res.candidates)), key=lambda i: -res.val_aggregate_scores[i]):
        text = res.candidates[i][COMPONENT]
        verdict = guard.check(text, train_ids + val_ids, side.qrels, DescribeFolder)
        checks.append({"candidate": i, "val_score": round(res.val_aggregate_scores[i], 4),
                       "parents": res.parents[i], "found_at_call": res.discovery_eval_counts[i],
                       "instruction_id": instruction_id(text), **description_checks(text), **verdict})
        if not verdict["ok"]:
            log(f"{name}: guard rejects candidate {i} (val {res.val_aggregate_scores[i]:.4f}): "
                f"codes {verdict['codes']}, words {verdict['words'][:5]}, phrases {verdict['phrases'][:5]}")
    chosen = next(c["candidate"] for c in checks if c["ok"])     # candidate 0 (hand-written) always passes
    instruction = res.candidates[chosen][COMPONENT].strip()

    os.makedirs(PROGRAMS_DIR, exist_ok=True)
    with open(f"{out}.txt", "w", encoding="utf-8") as f:
        f.write(instruction + "\n")
    found = res.discovery_eval_counts[chosen] / max(res.total_metric_calls or 1, 1)
    save_json(f"{out}_report.json", {
        "split": split, "train": train_ids, "val": val_ids, "proposals": proposals, "minibatch": minibatch,
        "seed_val_score": round(res.val_aggregate_scores[0], 4),
        "seed_instruction_id": instruction_id(seed), "seed_descriptions": description_checks(seed),
        "gepa_best": {"candidate": res.best_idx, "val_score": round(res.val_aggregate_scores[res.best_idx], 4)},
        "chosen": {"candidate": chosen, "val_score": round(res.val_aggregate_scores[chosen], 4),
                   "instruction_id": instruction_id(instruction), "found_at_share": round(found, 3),
                   **description_checks(instruction)},
        "n_candidates": len(res.candidates), "n_rejected": sum(not c["ok"] for c in checks),
        "metric_calls": res.total_metric_calls,
        "minutes": round((time.time() - t0) / 60, 1),
        "resumed": resumed,          # if true, minutes and tokens cover only the last session
        "tokens": usage.get_total_tokens(),
        "run_dir": run_dir,
        "candidates": checks,
    })
    log(f"{name}: seed {res.val_aggregate_scores[0]:.4f} -> chosen #{chosen} {res.val_aggregate_scores[chosen]:.4f} "
        f"of {len(res.candidates)} candidates ({sum(not c['ok'] for c in checks)} rejected by the guard)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["A", "B", "ALL"], choices=["A", "B", "ALL"])
    ap.add_argument("--proposals", type=int, default=10, help="proposed instructions per run (pilot: 2)")
    ap.add_argument("--minibatch", type=int, default=5, help="training topics per reflection step")
    ap.add_argument("--threads", type=int, default=24, help="parallel LLM calls when describing folders")
    ap.add_argument("--tag", default="", help="suffix for output names, e.g. pilot")
    ap.add_argument("--show-feedback", action="store_true")
    args = ap.parse_args()

    splits = load_json(FOLDS_PATH, None)["splits"]
    side, guard = FolderSide(threads=args.threads), Guard()
    for split in args.splits:
        run_one(split, splits, side, guard, args.proposals, args.minibatch, args.tag, args.show_feedback)


if __name__ == "__main__":
    main()
