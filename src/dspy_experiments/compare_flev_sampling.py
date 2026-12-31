"""FLEV grounded in the uneven sample (K5) against FLEV grounded in the uniform one (U5).

Both use the hand-written evidence prompt, the same evidence rule (all of the folder's own documents, else
at most 5 from same SNC, similar SNC, same box) and the same 30 seeds; only the sample the evidence is drawn
from differs: U5 takes 5 documents per box, K5 the ecf/random_generated/ECF_UNEVEN files (630 documents,
44 in one box down to 1 in many). Per topic (mean over the seeds both have, 45 pairs), on the FLEV
cells (ALLFL rows b, c, e; plain query, +FL, +CT; T, TD, TDN; every query set):

  sampling   K5 FLEV - U5 FLEV   does the skewed sample change what the evidence descriptions are worth?
  evidence   K5 FLEV - FLAUG     what evidence adds when grounded in the uneven sample
             U5 FLEV - FLAUG     the same under the uniform sample (as in folder_sides_decision.md)

FLAUG's ALLFL runs search no sampled document, so they are the reference for both samplings. Also
tabulates where each sampling's evidence came from (the seed files' evidence_source) and the uneven
samples themselves. Test: Wilcoxon signed-rank, Holm-corrected within each (comparison, query type).

Writes <runs>/flev_uneven_vs_uniform[_<metric>].md and prints its summary. No LLM call, no run.

Usage (project root):
  python -m src.dspy_experiments.compare_flev_sampling
  python -m src.dspy_experiments.compare_flev_sampling --metric ndcg_cut_10
"""
import argparse
import os
from collections import Counter

import numpy as np

from src.dspy_experiments.build_luna_tables import ALLFL_ROWS, QT_TAGS
from src.dspy_experiments.check_luna import random_seed_list
from src.dspy_experiments.common import LUNA_ROOT, PROJECT_ROOT, SAMPLINGS, evidence_path, load_json, uneven_ecf_path
from src.dspy_experiments.compare_folder_sides import (FLEV_COLUMNS, breakdown, cell_tables, compare, run_dir,
                                                       seeds_of, summary, summary_row)

HW = os.path.join(LUNA_ROOT, "hw")
SOURCES = [("own", "own folder"), ("same_snc", "same SNC"), ("similar_snc", "similar SNC"), ("same_box", "same box")]
U5, K5 = SAMPLINGS["uniform"], SAMPLINGS["uneven"]


def common_seeds(runs):
    """Seeds both FLEV samplings have run (read off one cell)."""
    cell = lambda prefix: run_dir(runs, "T", ALLFL_ROWS[0], "FLEV", "BASE", "hw", prefix)  # noqa: E731
    return sorted(seeds_of(cell(K5)) & seeds_of(cell(U5)))


def spread(values, fmt="{:.0f}"):
    if not values:
        return "—"
    return f"{fmt.format(np.mean(values))} ({fmt.format(min(values))}–{fmt.format(max(values))})"


def evidence_mix(sampling, seeds):
    """{source: [folders per seed]} and [mean evidence documents per folder, per seed] from the seed files."""
    counts, docs = {s: [] for s, _ in SOURCES}, []
    for seed in seeds:
        data = load_json(evidence_path(HW, seed, sampling=sampling), None)
        if data is None:
            continue
        folders = data["folders"].values()
        c = Counter(v.get("evidence_source") for v in folders)
        for s, _ in SOURCES:
            counts[s].append(c.get(s, 0))
        docs.append(float(np.mean([len(v.get("evidence_docnos") or []) for v in folders])))
    return counts, docs


def uneven_samples(seeds):
    """Per seed of the ECF_UNEVEN files: documents, boxes and folders with a document, the largest box."""
    out = {"documents": [], "boxes": [], "folders": [], "largest box": []}
    for seed in seeds:
        ecf = load_json(uneven_ecf_path(seed), None)
        if ecf is None:
            continue
        docs = ecf["ExperimentSets"][0]["TrainingDocuments"]
        boxes = Counter(d.split("/")[0] for d in docs)
        out["documents"].append(len(docs))
        out["boxes"].append(len(boxes))
        out["folders"].append(len({"/".join(d.split("/")[:2]) for d in docs}))
        out["largest box"].append(max(boxes.values()))
    return out


def gain_by_qt(u5_rows, k5_rows):
    """Mean gain over FLAUG per query type, for each sampling."""
    lines = ["| query type | U5 FLEV − FLAUG | K5 FLEV − FLAUG | difference |", "|---|---|---|---|"]
    for qt in QT_TAGS:
        u = summary([r for r in u5_rows if r["qt"] == qt])
        k = summary([r for r in k5_rows if r["qt"] == qt])
        cols = [f"{s['mean']:+.4f}" if s else "—" for s in (u, k)]
        cols.append(f"{k['mean'] - u['mean']:+.4f}" if u and k else "—")
        lines.append(f"| {qt} | " + " | ".join(cols) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(PROJECT_ROOT, "all_runs_luna_untuned"))
    ap.add_argument("--metric", default="ndcg_cut_5")
    args = ap.parse_args()
    runs, metric = args.runs, args.metric

    seeds = common_seeds(runs)
    sel = seeds or None  # no K5 run yet: every comparison with K5 comes out empty
    sampling_rows = compare(runs, metric, "FLEV", "FLEV", ALLFL_ROWS, FLEV_COLUMNS, sel, (K5, U5))
    k5_rows = compare(runs, metric, "FLEV", "FLAUG", ALLFL_ROWS, FLEV_COLUMNS, sel, (K5, U5))
    u5_rows = compare(runs, metric, "FLEV", "FLAUG", ALLFL_ROWS, FLEV_COLUMNS, sel)

    lines = [f"# FLEV: uneven (K5) against uniform (U5) sampling ({metric})", "",
             "Same hand-written evidence prompt and evidence rule; only the sample the evidence is drawn from "
             "differs. Each topic's value is its mean over the seeds both samplings have run "
             f"({len(seeds)}: {', '.join(map(str, seeds)) or 'none yet'}).", "",
             "## Summary", "",
             "| comparison | cells | mean Δ | up | sig. wins | sig. losses |", "|---|---|---|---|---|---|",
             summary_row("**K5 FLEV − U5 FLEV (what the uneven sample changes)**", summary(sampling_rows)),
             summary_row("K5 FLEV − FLAUG (what evidence adds, uneven sample)", summary(k5_rows)),
             summary_row("U5 FLEV − FLAUG (what evidence adds, uniform sample)", summary(u5_rows)),
             "", "K5 FLEV − U5 FLEV by query set and by ALLFL ranker:", ""]
    lines += breakdown(sampling_rows, "set", "query set") + [""] + breakdown(sampling_rows, "config", "ALLFL row")
    lines += ["", "Evidence gain over FLAUG by query type (mean over the FLEV cells):", ""]
    lines += gain_by_qt(u5_rows, k5_rows)

    lines += ["", "## Where the evidence came from", "",
              "Folders per evidence source in the hw seed files, mean over seeds (min–max); a folder without its "
              "own sampled document falls back to the next source.", "",
              "| sampling | seeds | " + " | ".join(name for _, name in SOURCES) + " | evidence docs per folder |",
              "|---|---|" + "---|" * len(SOURCES) + "---|"]
    for sampling, prefix in SAMPLINGS.items():
        counts, docs = evidence_mix(sampling, random_seed_list())
        lines.append(f"| {prefix} ({sampling}) | {len(docs)} | " + " | ".join(spread(counts[s]) for s, _ in SOURCES)
                     + f" | {spread(docs, '{:.2f}')} |")
    samples = uneven_samples(random_seed_list())
    lines += ["", f"The uneven samples ({len(samples['documents'])} ECF_UNEVEN files), per seed: "
              + "; ".join(f"{k} {spread(v)}" for k, v in samples.items()) + ". The uniform ones take 5 documents "
              "from each of the 126 boxes."]

    lines += cell_tables("K5 FLEV − U5 FLEV on the FLEV cells", sampling_rows, "K5 FLEV", "U5 FLEV")
    lines += cell_tables("K5 FLEV − FLAUG on the FLEV cells", k5_rows, "K5 FLEV", "FLAUG")
    lines += cell_tables("U5 FLEV − FLAUG on the FLEV cells", u5_rows, "U5 FLEV", "FLAUG")

    suffix = "" if metric == "ndcg_cut_5" else f"_{metric}"
    out = os.path.join(runs, f"flev_uneven_vs_uniform{suffix}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    end = next(i for i, line in enumerate(lines) if line.startswith("## Where the evidence"))
    print("\n".join(lines[:end]))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
