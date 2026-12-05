"""Step 6: folder descriptions from the optimized folder instructions, in the same JSON shapes as Step 2.

  opt_cv : one description set per fold program, folder_A and folder_B; running_experiments searches
           each topic on the index of the program trained on the OTHER fold (program A -> fold B
           topics, program B -> fold A topics, as folds.json's apply_to): the out-of-sample set
  opt_all: one set from folder_ALL, searched by every topic (in-sample)
Every program describes every folder: a topic's ranking needs all folders indexed.

Writes, like generate_folder_side.py and generate_folder_grounded.py do for hw:
  data/llm_calls_luna/<target>/folder_label_augmentation/2_folder_context/folders[_<split>].json
      (running_experiments' FLOPTCV / FLOPTALL)
  with --evidence, per seed, descriptions grounded in that seed's sampled documents:
  data/llm_calls_luna/<target>/folder_label_augmentation_with_evidence/2_folder_context/seed_<s>[_<split>].json
      (FLEVOPTCV / FLEVOPTALL)
  data/llm_calls_luna/<target>/usage/folder_side[_evidence].json
The _<split> suffix is only on opt_cv's files (A, B). Every record's `program` names the program that
wrote it (folder_A, folder_ALL, ...); the audit at the end checks it.

Instructions: programs/folder_<split>.txt (optimize_folder's result). The evidence prompt needs it
transferred: programs/folder_<split>_evidence.txt, the same text with its "no documents" sentence
replaced by DescribeFolderWithEvidence's evidence rules (hand-written: review before use). Folders
with no evidence at all are described with folder_<split>.txt itself.

Checks, as in generate_query_opt: by default (--checks structural) a description only has to be
usable (parsed, non-empty paragraph and concepts). --checks step2 also holds Step 2's ok_folder
lengths, which GEPA changed: folder_B writes 90-130 words and 8-15 terms, and 636 of its 1336
descriptions in the GEPA pass fail ok_folder, so Refine would push them back to the hand-written
length. Valid descriptions are kept on a rerun, so an interrupted run resumes with the same command;
a file is never resumed with other checks.

Usage (project root):
  nohup python -m src.dspy_experiments.optimization.generate_folder_opt --target opt_cv \
      > data/llm_calls_luna/logs/folders_opt_cv.out 2>&1 &
  nohup python -m src.dspy_experiments.optimization.generate_folder_opt --target opt_all \
      > data/llm_calls_luna/logs/folders_opt_all.out 2>&1 &
  python -m src.dspy_experiments.optimization.generate_folder_opt --target opt_cv --evidence --status
  nohup python -m src.dspy_experiments.optimization.generate_folder_opt --target opt_cv --evidence \
      --seeds 1 42 100 300 333 > data/llm_calls_luna/logs/grounded_opt_cv.out 2>&1 &
  python -m src.dspy_experiments.optimization.generate_folder_opt --target opt_cv --audit-only
"""
import argparse
import os

import dspy

from src.dspy_experiments.common import (LUNA_ROOT, evidence_path, folder_desc_path, load_folders, load_json, log,
                                         save_json)
from src.dspy_experiments.generation.generate_folder_grounded import RANDOM_SEED_LIST, generate_seeds, status
from src.dspy_experiments.generation.generate_folder_side import FOLDER_CHECKS, generate

PROGRAMS_DIR = os.path.join(LUNA_ROOT, "programs")
PROGRAMS = {"opt_cv": ["A", "B"], "opt_all": ["ALL"]}  # target -> the fold programs that write it


def file_split(target, split):
    """The split in the file name: only a cross-validated set has one file per program."""
    return split if len(PROGRAMS[target]) > 1 else None


def instruction(split, evidence=False):
    path = os.path.join(PROGRAMS_DIR, f"folder_{split}{'_evidence' if evidence else ''}.txt")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} is missing" + ("" if evidence else ": run optimize_folder first"))
    with open(path, encoding="utf-8") as f:
        return f.read().strip()  # optimize_folder writes the chosen instruction stripped, plus a final newline


def files(target, evidence, seeds):
    """[(program, path)] of every file the target has or will have."""
    root = os.path.join(LUNA_ROOT, target)
    out = []
    for split in PROGRAMS[target]:
        fs = file_split(target, split)
        if evidence:
            out += [(f"folder_{split}", evidence_path(root, s, fs)) for s in seeds]
        else:
            out.append((f"folder_{split}", folder_desc_path(root, fs)))
    return out


def audit(target, evidence, seeds):
    """Every file generated so far must have every folder, each written by the file's program.
    Returns True when nothing is wrong; invalid descriptions are counted (those folders keep their
    plain label in the runs) but are not an error, nor is a file not generated yet."""
    folders = load_folders()
    wrong, missing, invalid, absent = [], [], 0, []
    for program, path in files(target, evidence, seeds):
        name = os.path.basename(path)
        data = load_json(path, None)
        if data is None:
            absent.append(name)
            continue
        have = data["folders"]
        missing += [(name, fid) for fid in folders if fid not in have]
        wrong += [(name, fid, e.get("program")) for fid, e in have.items() if e.get("program") != program]
        invalid += sum(not e.get("valid") for e in have.values())
    ok = not wrong and not missing
    log(f"Audit {target}{' --evidence' if evidence else ''}: {'OK' if ok else 'FAILED'} | "
        f"{len(absent)} files not generated yet {absent[:4]} | {len(wrong)} descriptions from the wrong program "
        f"{wrong[:3]} | {len(missing)} folders missing {missing[:3]} | {invalid} invalid (plain label used for them)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=list(PROGRAMS))
    ap.add_argument("--evidence", action="store_true",
                    help="per-seed descriptions grounded in each seed's sampled documents (FLEVOPT*)")
    ap.add_argument("--seeds", nargs="+", type=int, default=RANDOM_SEED_LIST, help="with --evidence")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--checks", default="structural", choices=list(FOLDER_CHECKS),
                    help="when a description counts as valid: usable (default) or Step 2's format and lengths")
    ap.add_argument("--status", action="store_true",
                    help="with --evidence: per program, the seeds generated and the folders missing; no LLM calls")
    ap.add_argument("--audit-only", action="store_true", help="check the files already written; no LLM calls")
    args = ap.parse_args()
    root = os.path.join(LUNA_ROOT, args.target)

    if args.status:
        if not args.evidence:
            ap.error("--status is for --evidence; without it, --audit-only reports the files")
        for split in PROGRAMS[args.target]:
            print(f"\n=== folder_{split}")
            status(lambda s, fs=file_split(args.target, split): evidence_path(root, s, fs), args.seeds,
                   load_folders())
        return
    if not args.audit_only:
        with dspy.track_usage() as usage:
            gen = None  # the collection, loaded once for every program
            for split in PROGRAMS[args.target]:
                program, fs = f"folder_{split}", file_split(args.target, split)
                if args.evidence:
                    gen = generate_seeds(args.seeds, lambda s, fs=fs: evidence_path(root, s, fs), program,
                                         instruction(split, evidence=True), instruction(split), args.threads,
                                         args.checks, gen)
                else:
                    generate(folder_desc_path(root, fs), program, instruction(split), args.threads,
                             checks=args.checks)
        save_json(os.path.join(root, "usage", f"folder_side{'_evidence' if args.evidence else ''}.json"),
                  usage.get_total_tokens())
    raise SystemExit(0 if audit(args.target, args.evidence, args.seeds) else 1)


if __name__ == "__main__":
    main()
