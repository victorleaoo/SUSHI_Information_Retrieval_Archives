"""
rename_runs_six.py
------------------
Renames the run folders to the six-element notation of the paper (Table tab:runkey of
paper_analysis/sections/methodology.tex; codec: src/run_names.py), 2026-12-27.

  - all_runs_luna/  U5.TD-.W.TOFS.s---2.c.gv.--G-P.-  ->  U5.TD-GP.W.TOVS.s--2.vc
  - all_runs/       only element 5 changes, as printed in the EVIA paper: U5.TD-.W.TOFS.s---2.c -> U5.TD-.W.TOFS.s--2.c
  - the equal-weight fusions lose the `1`: ....x1.g-.-----.-  ->  ....gx
  - all_runs_luna_rerank/ and the answers of data/llm_calls_luna/rerank/: the first stage's name plus `.R`
  - left-out runs move, under their former names, to runs_not_covered/<group>/ (gitignored)

Dry run by default. --apply writes RUN_NAME_MAPPING_SIX.tsv (every move) and runs_not_covered/NOT_COVERED.tsv, then moves.
--restore GROUP puts one group back where it was (handbook, hyde, equal_weight_fusion, colbert_embeddings_fusion, baselines). --refresh moves the
folders of an earlier --apply to where the current codec puts them.

    python3 scripts/rename_runs_six.py [--apply | --undo | --refresh | --restore GROUP]

Nothing inside the run folders changes, except `first_stage` in the reranked runs' info.json. The ranking files
(runs/*.tsv) keep the name the run had when it was made in their last column; nothing reads it.
"""

import argparse
import collections
import csv
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import run_names as rn  # noqa: E402

ANSWERS = "data/llm_calls_luna/rerank"           # the reranker's answers, one folder per reranked run
ROOTS = ("all_runs", "all_runs_luna", "all_runs_luna_rerank", ANSWERS)
ASIDE = os.path.relpath(rn.NOT_COVERED_ROOT, PROJECT_ROOT)
MAPPING = os.path.join(PROJECT_ROOT, "RUN_NAME_MAPPING_SIX.tsv")
LIST = os.path.join(rn.NOT_COVERED_ROOT, "NOT_COVERED.tsv")
FIELDS = ("old_path", "new_path", "group", "note")
NOTES = {
    "handbook": "Filing with the Records Classification Handbook entries: no query code",
    "hyde": "hypothetical documents, alone or with Filing: no query code",
    "equal_weight_fusion": "documents + folder label ColBERT at weight 1.0: its name is taken by the run at weight 0.65",
    "colbert_embeddings_fusion": "n1, ColBERT + embeddings over the folder labels: worse than embeddings alone",
}


def full(path):
    return os.path.join(PROJECT_ROOT, path)


def destination(root, name):
    """(new path, group or '', note) of a run folder; the paths are relative to the project root."""
    if root == "all_runs":
        if name.split(".")[1] == "T--DOC":
            return f"{ASIDE}/baselines/{name}", "baselines", "baseline with hypothetical documents: no query code"
        try:
            return f"{root}/{rn.legacy_to_evia(name)}", "", ""
        except ValueError:
            return (f"{ASIDE}/baselines/{name}", "baselines",
                    "exact and similar SNC propagation together: alternatives of one character")
    group = rn.not_covered_group(name)
    if group and root == ANSWERS:
        return f"{root}/{name}", "", ""                      # the answers stay where they are
    if group:
        return f"{ASIDE}/{group}/{name}", group, NOTES[group]
    new = rn.llm_to_six(name)
    if rn.nine_part(new) != name:
        raise SystemExit(f"{name} -> {new} does not read back")
    return f"{root}/{new}", "", ""


def plan():
    rows = []
    for root in ROOTS:
        if not os.path.isdir(full(root)):
            continue
        for name in sorted(os.listdir(full(root))):
            if not os.path.isdir(full(f"{root}/{name}")) or name.count(".") < 5:
                continue
            if root != "all_runs" and not rn.is_llm_name(name):
                if rn.nine_part(name) or root == ANSWERS:
                    continue                                 # already renamed, or answers under older names
                raise SystemExit(f"unexpected run name: {root}/{name}")
            new, group, note = destination(root, name)
            if new != f"{root}/{name}":
                rows.append(dict(zip(FIELDS, (f"{root}/{name}", new, group, note))))
    check_targets(r["new_path"] for r in rows)
    return rows


def check_targets(paths):
    targets = collections.Counter(paths)
    twice = [t for t, k in targets.items() if k > 1]
    exist = [t for t in targets if os.path.exists(full(t))]
    if twice or exist:
        raise SystemExit(f"targets used twice: {twice[:3]}; targets that exist: {exist[:3]}")


def refresh(apply):
    rows, moves = [], []
    for r in read_mapping():
        root, name = r["old_path"].rsplit("/", 1)
        new, group, note = destination(root, name) if root in ROOTS else (r["old_path"], "", "")
        if new != r["new_path"]:
            moves.append((r["new_path"], new))
        if new != r["old_path"]:
            rows.append(dict(zip(FIELDS, (r["old_path"], new, group, note))))
    check_targets(new for _, new in moves)
    for (a, b), n in collections.Counter((os.path.dirname(a), os.path.dirname(b)) for a, b in moves).items():
        print(f"{n:5d}  {a} -> {b}")
    if not apply:
        print("dry run: add --apply")
        return
    move(moves)
    write_tables(rows)
    print(f"moved {len(moves)} folders")


def write_tables(rows):
    os.makedirs(rn.NOT_COVERED_ROOT, exist_ok=True)
    write_tsv(MAPPING, rows, FIELDS)
    write_tsv(LIST, [r for r in rows if r["group"]], ("group", "new_path", "old_path", "note"))


def write_tsv(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def move(pairs):
    for old, new in pairs:
        os.makedirs(os.path.dirname(full(new)), exist_ok=True)
        os.rename(full(old), full(new))


def fix_first_stages(root, convert):
    n = 0
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        path = os.path.join(root, name, "info.json")
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            info = json.load(f)
        first = info.get("first_stage")
        if first and convert(first) != first:
            info["first_stage"] = convert(first)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(info, f, indent=2)
                f.write("\n")
            n += 1
    return n


def read_mapping():
    with open(MAPPING, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--undo", action="store_true", help="move every folder back to its former path")
    ap.add_argument("--refresh", action="store_true", help="re-file an earlier --apply with the current codec")
    ap.add_argument("--restore", metavar="GROUP", help="move one group of runs_not_covered/ back to its former root")
    args = ap.parse_args()
    if args.undo or args.restore:
        rows = [r for r in read_mapping() if (args.undo or r["group"] == args.restore) and os.path.exists(full(r["new_path"]))]
        move((r["new_path"], r["old_path"]) for r in rows)
        if args.undo:
            fix_first_stages(full("all_runs_luna_rerank"), lambda n: rn.nine_part(n) or n)
        print(f"moved {len(rows)} folders back")
        return
    if args.refresh:
        refresh(args.apply)
        return
    rows = plan()
    groups = collections.Counter(r["group"] or "renamed in " + os.path.dirname(r["old_path"]) for r in rows)
    for g, n in groups.most_common():
        print(f"{n:5d}  {g}")
    if not args.apply:
        print("dry run: pass --apply to rename")
        return
    if not rows:
        return
    write_tables((read_mapping() if os.path.isfile(MAPPING) else []) + rows)      # after the earlier renames
    move((r["old_path"], r["new_path"]) for r in rows)
    n = fix_first_stages(full("all_runs_luna_rerank"), lambda n: n if rn.not_covered_group(n) else rn.folder_name(n))
    print(f"moved {len(rows)} folders; rewrote first_stage in {n} info.json files")


if __name__ == "__main__":
    main()
