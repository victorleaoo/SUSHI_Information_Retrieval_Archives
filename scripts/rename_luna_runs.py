"""
rename_luna_runs.py
-------------------
One-off: rename the run folders of all_runs_luna/ and all_runs_luna_rerank/ from the descriptive LLM codes
(...FLEV.CT.QCV.RRN) to the single-character notation of RUN_NOTATION.md §5 (...gv.--G-P.R), and rewrite
the `first_stage` field of the reranked runs' info.json to the new name.

Dry run by default: prints the mapping and checks it (one-to-one, no clash with existing folders).
Writes the mapping to RUN_NAME_MAPPING_LUNA.tsv (project root) either way.

    python3 scripts/rename_luna_runs.py            # dry run
    python3 scripts/rename_luna_runs.py --apply    # rename

The TREC run files under <run>/runs/ keep the old name in their run-tag column; nothing reads it.
"""

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from run_names import is_llm_name, old_to_new  # noqa: E402

ROOTS = ["all_runs_luna", "all_runs_luna_rerank"]
MAPPING_FILE = os.path.join(PROJECT_ROOT, "RUN_NAME_MAPPING_LUNA.tsv")


def plan():
    moves = []  # (root, old, new)
    for root in ROOTS:
        root_dir = os.path.join(PROJECT_ROOT, root)
        for name in sorted(os.listdir(root_dir)):
            if not os.path.isdir(os.path.join(root_dir, name)) or name.startswith((".", "_")):
                continue
            if is_llm_name(name):
                continue                                     # already renamed
            moves.append((root, name, old_to_new(name)))
    return moves


def check(moves):
    news = [(r, n) for r, _, n in moves]
    if len(set(news)) != len(news):
        raise SystemExit("mapping is not one-to-one")
    for root, old, new in moves:
        if os.path.exists(os.path.join(PROJECT_ROOT, root, new)):
            raise SystemExit(f"target exists: {root}/{new}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    moves = plan()
    check(moves)
    if not moves:
        print("nothing to rename")
        return
    with open(MAPPING_FILE, "w", encoding="utf-8") as f:   # only when there is something left to rename
        f.write("root\told_name\tnew_name\n")
        for root, old, new in moves:
            f.write(f"{root}\t{old}\t{new}\n")
    for root, old, new in moves[:5]:
        print(f"{root}/{old}  ->  {new}")
    print(f"... {len(moves)} folders to rename; mapping in {os.path.relpath(MAPPING_FILE, PROJECT_ROOT)}")
    if not args.apply:
        print("dry run: pass --apply to rename")
        return

    for root, old, new in moves:
        os.rename(os.path.join(PROJECT_ROOT, root, old), os.path.join(PROJECT_ROOT, root, new))

    rerank_dir = os.path.join(PROJECT_ROOT, "all_runs_luna_rerank")
    fixed = 0
    for name in os.listdir(rerank_dir):
        info_path = os.path.join(rerank_dir, name, "info.json")
        if not os.path.isfile(info_path):
            continue
        with open(info_path, encoding="utf-8") as f:
            info = json.load(f)
        first = info.get("first_stage")
        if first and not is_llm_name(first):
            info["first_stage"] = old_to_new(first)
            with open(info_path, "w", encoding="utf-8") as f:
                json.dump(info, f, indent=2)
                f.write("\n")
            fixed += 1
    print(f"renamed {len(moves)} folders; rewrote first_stage in {fixed} info.json files")


if __name__ == "__main__":
    main()
