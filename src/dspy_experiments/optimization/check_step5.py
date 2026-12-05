"""Step 5 checks: one table of the 3 runs, an early out-of-sample test, and descriptions side by side.

The out-of-sample test scores fold A's instruction on fold B topics (and B on A) against the hand-written
instruction, on the all-folder-label BM25 index. Both sets of descriptions are already cached from
the GEPA runs, so it makes no LLM calls (a missing cache file is an error, not a new description pass).

Writes data/llm_calls_luna/programs/folder_out_of_sample.json.

Usage (project root):
  python -m src.dspy_experiments.optimization.check_step5
  python -m src.dspy_experiments.optimization.check_step5 --show-folders <folder id> <folder id> ...
"""
import argparse
import os
import statistics

from src.dspy_experiments.common import LUNA_ROOT, load_json, log, save_json
from src.dspy_experiments.optimization.folder_scorer import FolderSide, first_words
from src.dspy_experiments.optimization.query_programs import PROGRAMS_DIR
from src.dspy_experiments.signatures import DescribeFolder

QFS = ("T", "TD", "TDN")


def instruction(split):
    path = os.path.join(PROGRAMS_DIR, f"folder_{split}.txt")
    return open(path, encoding="utf-8").read().strip() if os.path.exists(path) else None


def runs_table():
    print(f"{'run':<12}{'seed val':>9}{'chosen':>8}{'gain':>8}{'cands':>7}{'rejected':>9}{'found at':>10}"
          f"{'failed':>8}{'outside S2':>11}{'min':>6}")
    for split in ("A", "B", "ALL"):
        r = load_json(os.path.join(PROGRAMS_DIR, f"folder_{split}_report.json"), None)
        if r is None:
            print(f"folder_{split:<5}  (not run)")
            continue
        gain = r["chosen"]["val_score"] - r["seed_val_score"]
        found = r["chosen"]["found_at_share"]
        failed, outside = r["chosen"].get("failed_outputs", "?"), r["chosen"].get("outside_step2", "?")
        print(f"folder_{split:<5}{r['seed_val_score']:>9.3f}{r['chosen']['val_score']:>8.3f}{gain:>+8.3f}"
              f"{r['n_candidates']:>7}{r['n_rejected']:>9}{found:>10.0%}{failed:>8}{outside:>11}"
              f"{r['minutes']:>6.0f}"
              + ("   <- still improving" if r["chosen"]["candidate"] > 0 and found >= 0.75 else ""))
    print("failed = descriptions of the chosen instruction indexed with the label only (output not parsed); "
          "about 20 or more means the instruction breaks the output format.\noutside S2 = descriptions that "
          "fail Step 2's format check (ok_folder), which Step 6's Refine enforces; compare with the report's "
          "seed_descriptions.")


def out_of_sample(side, splits, baseline):
    seed, out = DescribeFolder.instructions, {}
    for split, other in (("A", "B"), ("B", "A")):
        text = instruction(split)
        if text is None:
            continue
        targets = splits[split]["apply_to"]
        labels_only = statistics.mean(baseline[t][f"{qf}_allfl_bm25"] for t in targets for qf in QFS)
        hand = statistics.mean(side.score(seed, t)["score"] for t in targets)
        opt = statistics.mean(side.score(text, t)["score"] for t in targets)
        better = sum(side.score(text, t)["score"] > side.score(seed, t)["score"] for t in targets)
        worse = sum(side.score(text, t)["score"] < side.score(seed, t)["score"] for t in targets)
        out[f"folder_{split}->{other}"] = {"labels_only": round(labels_only, 4), "hand_written": round(hand, 4),
                                           "optimized": round(opt, 4), "topics_better": better,
                                           "topics_worse": worse, "topics": len(targets)}
        log(f"trained on {split}, tested on {other}: labels only {labels_only:.3f}, hand-written "
            f"descriptions {hand:.3f}, optimized {opt:.3f} ({better}/{len(targets)} topics better, "
            f"{worse} worse)")
    save_json(os.path.join(PROGRAMS_DIR, "folder_out_of_sample.json"), out)


def show(side, folder_ids):
    versions = [("hand-written", DescribeFolder.instructions)] + \
               [(f"optimized {s}", instruction(s)) for s in ("A", "B", "ALL") if instruction(s)]
    for fid in folder_ids:
        print(f"\n=== {fid}: {side.folder_name(fid)}")
        for name, text in versions:
            d = side.describe_all(text).get(fid, {})
            print(f"--- {name}\n{first_words(d.get('core_themes'), 150)}\n"
                  f"concepts: {', '.join(d.get('related_concepts', []))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-folders", nargs="*", default=None)
    args = ap.parse_args()
    folds = load_json(os.path.join(LUNA_ROOT, "folds.json"), None)
    side = FolderSide(can_describe=False)
    if args.show_folders:
        show(side, args.show_folders)
        return
    runs_table()
    out_of_sample(side, folds["splits"], folds["baseline"])


if __name__ == "__main__":
    main()
