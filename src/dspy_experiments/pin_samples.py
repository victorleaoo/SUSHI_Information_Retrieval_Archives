"""Pin the U5 sample of every seed to a file, so no experiment draws it again.

DataLoader.create_random_ecf(seed, 'uniform', docs_per_box=5) builds the collection from os.listdir on data/raw,
whose order is the filesystem's: another copy of data/raw (the lab server's, made with scp -r) draws another
sample for the same seed, and 24 hw FL-ev seed files were grounded in it (reports/analysis/day2_findings.md §0).
This writes ecf/random_generated/ECF_UNIFORM_Random_Seed_<seed>.json with the draw exactly as this copy gives it,
in its document order (which the reranker's 'first 3 documents' and the evidence pools depend on), after checking
that it holds the same documents as the January ECF_RANDOM_<seed>.json (saved sorted). Every experiment then
reads it through common.load_sample. Refuses to overwrite a pinned file that differs.

Usage (project root): python3 -m src.dspy_experiments.pin_samples [--check]
"""
import argparse
import os
import sys

from src.dspy_experiments.common import (ECF_DIR, PROJECT_ROOT, load_json, log, save_json, training_docs_sha256,
                                         uniform_ecf_path)

SRC_DIR = os.path.join(PROJECT_ROOT, "src")


def draws():
    """{seed: ECF} as this copy of data/raw draws them."""
    sys.path.insert(0, SRC_DIR)
    cwd = os.getcwd()
    os.chdir(SRC_DIR)  # DataLoader reads a cwd-relative RGdistribution.xlsx
    try:
        from data_loader import DataLoader
        from run_generator import RANDOM_SEED_LIST
        loader = DataLoader(PROJECT_ROOT)
        return {s: loader.create_random_ecf(s, "uniform", docs_per_box=5) for s in RANDOM_SEED_LIST}
    finally:
        os.chdir(cwd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare the pinned files with this copy's draws, write nothing")
    args = ap.parse_args()
    bad = 0
    for seed, ecf in draws().items():
        docs = ecf["ExperimentSets"][0]["TrainingDocuments"]
        january = load_json(os.path.join(ECF_DIR, f"ECF_RANDOM_{seed}.json"), None)
        if january is None or sorted(january["ExperimentSets"][0]["TrainingDocuments"]) != sorted(docs):
            log(f"seed {seed}: this copy's draw differs from ECF_RANDOM_{seed}.json; not pinned")
            bad += 1
            continue
        path = uniform_ecf_path(seed)
        pinned = load_json(path, None)
        if pinned is not None:
            same = pinned["ExperimentSets"][0]["TrainingDocuments"] == docs
            bad += not same
            log(f"seed {seed}: pinned file {'matches' if same else 'DIFFERS from'} this copy's draw")
            continue
        if args.check:
            log(f"seed {seed}: not pinned yet")
            continue
        ecf["ExperimentName"] = f"ECF uniform w/ Random Seed {seed} (pinned)"
        ecf["pinned"] = {"source": "DataLoader.create_random_ecf(seed, 'uniform', docs_per_box=5) on the laptop's "
                                   "data/raw (unchanged since 2026-01-20)",
                         "same_documents_as": f"ECF_RANDOM_{seed}.json", "training_docs_sha256": training_docs_sha256(ecf)}
        save_json(path, ecf)
        log(f"seed {seed}: pinned {len(docs)} documents -> {os.path.relpath(path, PROJECT_ROOT)}")
    if bad:
        raise SystemExit(f"{bad} seeds differ: this copy of data/raw does not give the pinned samples")


if __name__ == "__main__":
    main()
