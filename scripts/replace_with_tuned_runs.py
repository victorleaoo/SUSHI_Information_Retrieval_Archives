"""One-off (2026-12-30): the tuned runs replace the runs made with the EVIA weights, under the names of the paper's table.

  python3 scripts/replace_with_tuned_runs.py            what it would do; changes nothing
  python3 scripts/replace_with_tuned_runs.py --apply    do it (safe to repeat: finished parts are skipped)
  python3 scripts/replace_with_tuned_runs.py --undo     put every folder and name back

1. In all_runs_luna_tuned/: the runs with the `n` text get `N` in element 4 (TODS -> TONS), also in their info.json and in
   the last column of their rankings.
2. The 8 W.TOFS.s--2.fc runs (T and TD, 4 queries) are copied from all_runs_luna/ under their current names. They use the
   plain label, so no tuned weight reaches them, and the tuned set does not have them.
3. all_runs_luna/ -> all_runs_luna_untuned/, all_runs_luna_rerank/ -> runs_not_covered/, all_runs_luna_tuned/ ->
   all_runs_luna/. Nothing is deleted.

Every rename, copy and move is written to runs_not_covered/MOVES_2026-12-30.tsv, which --undo reads.
"""
import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
from src.dspy_experiments.tuned import plan  # noqa: E402
from src.run_names import parse_run  # noqa: E402

JOURNAL = os.path.join(ROOT, "runs_not_covered", "MOVES_2026-12-30.tsv")
TUNED, LUNA, UNTUNED = "all_runs_luna_tuned", "all_runs_luna", "all_runs_luna_untuned"
MOVES = [(LUNA, UNTUNED), ("all_runs_luna_rerank", "runs_not_covered/all_runs_luna_rerank"), (TUNED, LUNA)]
OLD_QUERY = {"-": "--", "R": "F-", "G": "G-", "W": "I-"}
WORKERS = 6


def full(*parts):
    return os.path.join(ROOT, *parts)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_atomic(path, text):
    with open(f"{path}.part", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(f"{path}.part", path)


def set_name(folder, name, info):
    """info.json, and the run's name in the last column of its rankings."""
    for file in os.listdir(os.path.join(folder, "runs")):
        path = os.path.join(folder, "runs", file)
        with open(path, encoding="utf-8") as f:
            rows = [line.rstrip("\n").rsplit("\t", 1) for line in f]
        if any(tag != name for _, tag in rows):
            write_atomic(path, "".join(f"{row}\t{name}\n" for row, _ in rows))
    write_atomic(os.path.join(folder, "info.json"), json.dumps(info, indent=2))


def swap_letter(name, new):
    return name.replace(".TODS.", ".TONS.") if new else name.replace(".TONS.", ".TODS.")


def rename(job):
    """Rename one `n` run inside `root`. The folder moves last, so an interrupted run is found and done again."""
    root, old, new, letter = job
    folder = os.path.join(root, old)
    set_name(folder, new, {**read_json(os.path.join(folder, "info.json")), "name": new, "document_text": letter})
    os.rename(folder, os.path.join(root, new))


def copy_plain(job):
    source, target, name = job
    part = f"{target}.part"
    shutil.rmtree(part, ignore_errors=True)
    shutil.copytree(source, part)
    p = parse_run(name)
    like = read_json(os.path.join(os.path.dirname(target), name[:-2] + "fe", "info.json"))     # same run, other ranker
    assert like["final_weight"] == plan.PLAIN_FINAL and like["document_text"] == "F"
    set_name(part, name, {**like, "name": name, "ranker": p["ranker"]})
    os.rename(part, target)


def work():
    root = full(TUNED)
    renames = [n for n in sorted(os.listdir(root)) if ".TODS." in n and n.split(".")[-1][0] == "n"]
    copies = [(f"U5.{qt}{OLD_QUERY[q]}.W.TOFS.s--2.fc", f"U5.{qt}{q}.W.TOFS.s--2.fc") for qt in ("T--", "TD-") for q in "-RGW"]
    copies = [(a, b) for a, b in copies if not os.path.isdir(os.path.join(root, b))]
    return root, renames, copies


def apply(do):
    if not os.path.isdir(full(TUNED)):
        print(f"{TUNED}/ does not exist: already applied")
        return
    root, renames, copies = work()
    print(f"rename in {TUNED}/: {len(renames)}" + (f"  e.g. {renames[0]} -> {swap_letter(renames[0], True)}" if renames else ""))
    print(f"copy from {LUNA}/: {len(copies)}" + (f"  e.g. {copies[0][0]} -> {copies[0][1]}" if copies else ""))
    for a, b in MOVES:
        print(f"move: {a}/ -> {b}/")
    clash = [swap_letter(n, True) for n in renames if os.path.exists(os.path.join(root, swap_letter(n, True)))]
    missing = [a for a, _ in copies if not os.path.isdir(full(LUNA, a))]
    exists = [b for _, b in MOVES[:2] if os.path.exists(full(b))]
    if clash or missing or exists:
        raise SystemExit(f"stopped, nothing changed. Names already used: {clash[:3]}; not found: {missing}; already there: {exists}")
    if not do:
        return
    new = not os.path.isfile(JOURNAL)
    with open(JOURNAL, "a", encoding="utf-8") as f:        # written before the work: --undo skips what was not done
        f.write("action\tfrom\tto\n" if new else "")
        f.writelines(f"rename\t{n}\t{swap_letter(n, True)}\n" for n in renames)
        f.writelines(f"copy\t{a}\t{b}\n" for a, b in copies)
        f.writelines(f"move\t{a}\t{b}\n" for a, b in MOVES)
    with ProcessPoolExecutor(WORKERS) as pool:
        list(pool.map(rename, [(root, n, swap_letter(n, True), "N") for n in renames], chunksize=4))
        list(pool.map(copy_plain, [(full(LUNA, a), os.path.join(root, b), b) for a, b in copies]))
    bad = [n for n in os.listdir(root) if os.path.isdir(os.path.join(root, n)) and parse_run(n) is None]
    if bad:
        raise SystemExit(f"names outside the notation, folders not moved: {bad[:5]}")
    for a, b in MOVES:
        os.rename(full(a), full(b))
    print("done")


def undo():
    with open(JOURNAL, encoding="utf-8") as f:
        rows = [line.rstrip("\n").split("\t") for line in f][1:]
    for _, a, b in reversed([r for r in rows if r[0] == "move"]):
        if os.path.isdir(full(b)) and not os.path.exists(full(a)):
            os.rename(full(b), full(a))
            print(f"moved back: {a}/")
    root = full(TUNED)
    with ProcessPoolExecutor(WORKERS) as pool:
        back = [(root, b, a, "D") for act, a, b in rows if act == "rename" and os.path.isdir(os.path.join(root, b))]
        list(pool.map(rename, back, chunksize=4))
    copies = [b for act, _, b in rows if act == "copy" and os.path.isdir(os.path.join(root, b))]
    for b in copies:                                       # the originals are in all_runs_luna/
        shutil.rmtree(os.path.join(root, b))
    os.remove(JOURNAL)
    print(f"renamed back: {len(back)}; copies removed: {len(copies)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--undo", action="store_true")
    a = ap.parse_args()
    undo() if a.undo else apply(a.apply)
