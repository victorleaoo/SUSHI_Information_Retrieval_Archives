"""Checks for the equal-weight ALLFL fusion runs (reports/allfl_fusion_runs.md). No GPU, no LLM.

  parity <dir>   every ranking and metrics file in <dir> (existing runs recomputed by the current code) equals the
                 one saved in all_runs_luna_untuned/
  complete       every expected run folder exists in all_runs_luna_untuned/ with all its seeds, rankings and aggregates;
                 with --summaries also the web app's seed_ndcg5.json / seed_ap20.json

The expected texts are the ones ALLFL BM25 (-.----.-.b) has in all_runs_luna_untuned/, per query type. Exit code 1 on any
problem.

  python3 -m src.dspy_experiments.allfl_fusion_check complete --summaries
"""
import argparse
import glob
import json
import os
import sys

from src.dspy_experiments.common import PROJECT_ROOT
from src.run_names import nine_part, run_dir

RUNS = os.path.join(PROJECT_ROOT, "all_runs_luna_untuned")
ALLFL = [f"-.----.-.{k}" for k in ("x1", "y1", "z1", "n1")]
HYBRID = [f"W.TOFS.s---2.{k}" for k in ("x1", "y1", "z1", "n1", "b1", "c1", "e1")]
QUERY_TYPES = ("T--", "TD-")
N_SEEDS = 30


def ranking(path):
    """The saved ranking without its last column, the run's name (old names in runs from before the renaming)."""
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t")[:4] for line in f]


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def parity(root):
    n, unsaved, problems = 0, 0, []
    for path in sorted(glob.glob(os.path.join(root, "U5.*", "runs", "*.tsv"))):
        name, seed = path.split(os.sep)[-3], os.path.basename(path)[:-4]
        saved = run_dir(RUNS, name)
        metrics = f"{seed}_TopicsFolderMetrics.json"
        if not os.path.isfile(os.path.join(saved, "runs", f"{seed}.tsv")):
            unsaved += 1  # W.TOFS.s---2.- was never run with 5 of the go texts: nothing to compare with
            continue
        n += 1
        if ranking(path) != ranking(os.path.join(saved, "runs", f"{seed}.tsv")):
            problems.append(f"{name} {seed}: another ranking")
        elif load(os.path.join(root, name, metrics)) != load(os.path.join(saved, metrics)):
            problems.append(f"{name} {seed}: same top 20, other metrics")
    if n < 850:  # every existing b, c, e, W.TOFS.s---2.- and W.TOFS.s---2.c run, on one seed
        problems.append(f"only {n} rankings compared, expected 850")
    return f"{n} recomputed rankings equal to all_runs_luna_untuned/ were expected ({unsaved} more have no saved run)", problems


def complete(summaries):
    n, problems = 0, []
    for qt in QUERY_TYPES:
        keys = sorted(filter(None, map(nine_part, os.listdir(RUNS))))
        texts = [key.split(f"U5.{qt}.-.----.-.b.")[1] for key in keys if key.startswith(f"U5.{qt}.-.----.-.b.")]
        for config in ALLFL + HYBRID:
            for text in texts:
                n += 1
                run = f"U5.{qt}.{config}.{text}"
                # an ALLFL run has one ranking, unless its folder text is written from each seed's sample
                source = run_dir(RUNS, f"U5.{qt}.-.----.-.b.{text}")
                single = config in ALLFL and os.path.isfile(os.path.join(source, "runs", "AllFolderLabel.tsv"))
                prefix, expected = ("AllFolderLabel", 1) if single else ("Random", N_SEEDS)
                d = run_dir(RUNS, run)
                found = (len(glob.glob(os.path.join(d, f"{prefix}*_TopicsFolderMetrics.json"))),
                         len(glob.glob(os.path.join(d, "runs", f"{prefix}*.tsv"))))
                if found != (expected, expected):
                    problems.append(f"{run}: {found[0]} metrics and {found[1]} rankings, expected {expected}")
                    continue
                needed = ["topics_values.json", "topics_mean_margin.json"]
                if summaries:
                    needed += ["seed_ap20.json"] + ([] if single else ["seed_ndcg5.json"])
                problems += [f"{run}: no {f}" for f in needed if not os.path.isfile(os.path.join(d, f))]
    return f"{n} run folders expected", problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("parity").add_argument("dir")
    sub.add_parser("complete").add_argument("--summaries", action="store_true")
    args = ap.parse_args()
    title, problems = parity(args.dir) if args.what == "parity" else complete(args.summaries)
    for p in problems[:20]:
        print(f"  PROBLEM {p}")
    if len(problems) > 20:
        print(f"  ... and {len(problems) - 20} more")
    print(f"{args.what}: {title}, {len(problems)} problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
