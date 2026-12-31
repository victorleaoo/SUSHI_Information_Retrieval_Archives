"""
build_seed_summaries.py
-----------------------
Writes two summaries into every run folder, so a copy of the runs can leave the large per-seed files out:

  seed_ndcg5.json  the per-topic nDCG@5 of each seed, the only part of Random*_TopicsFolderMetrics.json the
                   web app reads (1.25 GB over all runs; the summaries are ~22 KB per run).
  seed_ap20.json   the per-topic AP@20 and AP^u of each seed (utils_ap.py), from the saved rankings runs/*.tsv
                   (LLM runs; for the baselines, which saved no rankings, src/legacy_ap20.py writes it).
                   Values rounded to 6 decimals.

    cd web_app && python3 build_seed_summaries.py           # write / refresh every summary
    cd web_app && python3 build_seed_summaries.py --missing # only the runs that lack a summary (new runs)
    cd web_app && python3 build_seed_summaries.py --check   # verify summaries against the seed files / rankings

Values are written with json's float repr, so they read back bit-identical (seed-independence compares them
exactly).
"""

import argparse
import json
import multiprocessing
import os
import sys

import numpy as np

import utils_ap as ua
import utils_runs as ur


def summary_of(path):
    seeds = {os.path.basename(f).split("_")[0]: ur._topic_vector(f) for f in ur._seed_files(path)}
    return {"metric": "ndcg_cut_5", "topics": ur.TOPIC_KEYS,
            "seeds": {s: [None if np.isnan(x) else float(x) for x in v] for s, v in seeds.items()}}


def _round(v):
    return None if v is None else round(v, 6)


def ap_summary_of(info, rel, seen):
    out = ua.run_summary(info.path, info.name, rel, seen)
    if out is not None:
        out["seeds"] = {k: {m: [_round(x) for x in vals] for m, vals in d.items()} for k, d in out["seeds"].items()}
    return out


def _sync(target, summary, check):
    """Write the summary (check=False) or compare it with the file; returns "ok", "bad"."""
    if check:
        try:
            with open(target, encoding="utf-8") as f:
                return "ok" if json.load(f) == summary else "bad"
        except (OSError, ValueError):
            return "bad"
    with open(target, "w", encoding="utf-8") as f:
        json.dump(summary, f, separators=(",", ":"))
    return "ok"


def _summarize(job):
    """Write or check the summaries of one run: {"ndcg": n, "ap": n, "bad": n} and the lines to print."""
    info, check = job
    counts, lines, jobs = {"ndcg": 0, "ap": 0, "bad": 0}, [], []
    if ur._seed_files(info.path):             # AllFolderLabel / OfficialECF runs have no seed files to summarize
        jobs.append(("ndcg", ur.SEED_SUMMARY, summary_of(info.path)))
    n_rankings = len(ua.run_seeds(info.path))
    if n_rankings and n_rankings < info.n_seed_files:
        # a copy that keeps only some rankings: never overwrite the full summary
        lines.append(f"SKIP {info.name}: {n_rankings} saved rankings for {info.n_seed_files} seeds")
    else:
        ap_sum = ap_summary_of(info, REL, SEEN)
        if ap_sum is not None:                # LLM runs with saved rankings
            jobs.append(("ap", ua.AP_SUMMARY, ap_sum))
    for kind, fname, summary in jobs:
        if _sync(os.path.join(info.path, fname), summary, check) == "bad":
            counts["bad"] += 1
            lines.append(f"MISSING or STALE {info.name}/{fname}")
        counts[kind] += 1
    return counts, lines


REL, SEEN = None, None                        # qrels and sample files, loaded before the workers start


def main():
    global REL, SEEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare existing summaries with the seed files")
    ap.add_argument("--missing", action="store_true", help="write only the summaries that do not exist yet")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    REL, SEEN = ua.load_qrels(), ua.SeenCache()
    infos = [info for _, info in sorted(ur.scan_runs().items())]
    if args.missing:
        infos = [i for i in infos if not (
            os.path.isfile(os.path.join(i.path, ua.AP_SUMMARY))
            and (os.path.isfile(os.path.join(i.path, ur.SEED_SUMMARY)) or not ur._seed_files(i.path)))]
    counts = {"ndcg": 0, "ap": 0, "bad": 0}
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for one, lines in pool.imap(_summarize, [(i, args.check) for i in infos], chunksize=8):
            for k in counts:
                counts[k] += one[k]
            if lines:
                print("\n".join(lines))
    verb = "checked" if args.check else "written"
    print(f"{counts['ndcg']} {ur.SEED_SUMMARY} and {counts['ap']} {ua.AP_SUMMARY} {verb}"
          + (f"; {counts['bad']} missing or stale" if args.check else ""))
    if args.check:
        sys.exit(1 if counts["bad"] else 0)


if __name__ == "__main__":
    main()
