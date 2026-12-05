"""
merge_renamed_runs.py
---------------------
One-off, for a checkout that had run folders before the rename commit (8b091480) was pulled: git renamed
only the tracked files (info.json and the aggregates) to the new folder names (RUN_NOTATION.md §5), so the
untracked ones (the per-seed *_TopicsFolderMetrics.json, which running_experiments reads as its resume
marker, and runs/) stayed in a folder with the old name. This moves them into the new-name folder.

For every folder of all_runs_luna/ and all_runs_luna_rerank/ whose name is an old LLM name
(run_names.old_to_new parses it):
  - no new-name folder yet: the folder is renamed (as rename_luna_runs.py does);
  - a new-name folder exists: every entry of the old folder missing from the new one is moved into it, a
    directory present in both (runs/) is merged the same way, and the old folder is removed once empty. An
    entry present in both with different content is left in the old folder and reported (nothing is
    overwritten); an identical file is dropped from the old folder.
The rerank runs' info.json `first_stage` field is left as it is (rename_luna_runs.py rewrites it).

Dry run by default: prints what it would do.

    python3 scripts/merge_renamed_runs.py            # dry run
    python3 scripts/merge_renamed_runs.py --apply
"""

import argparse
import filecmp
import os
import shutil
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from run_names import is_llm_name, old_to_new  # noqa: E402

ROOTS = ["all_runs_luna", "all_runs_luna_rerank"]


def merge(src, dst, apply, conflicts):
    """Moves src's entries missing from dst into it (recursively for directories); returns entries moved."""
    moved = 0
    for entry in sorted(os.listdir(src)):
        s, d = os.path.join(src, entry), os.path.join(dst, entry)
        if not os.path.exists(d):
            moved += 1
            if apply:
                shutil.move(s, d)
        elif os.path.isdir(s) and os.path.isdir(d):
            moved += merge(s, d, apply, conflicts)
            if apply and not os.listdir(s):
                os.rmdir(s)
        elif os.path.isfile(s) and os.path.isfile(d) and filecmp.cmp(s, d, shallow=False):
            if apply:
                os.remove(s)
        else:
            conflicts.append(s)
    return moved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    renamed = merged = moved = 0
    conflicts = []
    for root in ROOTS:
        root_dir = os.path.join(PROJECT_ROOT, root)
        if not os.path.isdir(root_dir):
            continue
        for name in sorted(os.listdir(root_dir)):
            path = os.path.join(root_dir, name)
            if not os.path.isdir(path) or name.startswith((".", "_")) or is_llm_name(name):
                continue
            try:
                new = old_to_new(name)
            except (ValueError, KeyError, IndexError):
                continue                                   # a no-LLM baseline name: not renamed
            target = os.path.join(root_dir, new)
            if not os.path.exists(target):
                renamed += 1
                if args.apply:
                    os.rename(path, target)
                continue
            merged += 1
            moved += merge(path, target, args.apply, conflicts)
            if args.apply and not os.listdir(path):
                os.rmdir(path)
    verb = "" if args.apply else "would be "
    print(f"{renamed} old-name folders {verb}renamed, {merged} {verb}merged into their new-name folder "
          f"({moved} entries {verb}moved)")
    if conflicts:
        print(f"{len(conflicts)} entries differ from the new-name folder's and stay where they are, e.g.:")
        for c in conflicts[:10]:
            print(f"  {os.path.relpath(c, PROJECT_ROOT)}")
    if not args.apply:
        print("dry run: nothing changed (rerun with --apply)")


if __name__ == "__main__":
    main()
