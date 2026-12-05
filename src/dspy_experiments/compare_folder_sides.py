"""Is a 30-seed evidence generation with the optimized folder instructions worth it?

FLEVOPTCV / FLEVOPTALL (evidence descriptions written with the optimized instructions) cost a new
30-seed generation per fold program. Their cheap proxy is already run: FLOPTCV / FLOPTALL against
FLAUG is the same change of instruction without the per-seed evidence. So this compares, per topic
(mean over seeds, 45 pairs), the folder-side tables on the cells FLEV has (ALLFL rows b, c, e; plain
query, +FL, +CT; T, TD, TDN; every query set):

  cv          FLOPTCV  - FLAUG   out-of-sample: the decision
  all         FLOPTALL - FLAUG   in-sample (folder_ALL was chosen on all 45 topics): the upper bound
  every cell  both, on every FLOPT cell, doc-side and hybrid rows included (context)
  evidence    FLEV - FLAUG       what evidence adds with the hand-written instruction (context)
  opt vs ev   FLOPTCV - FLEV     whether one optimized description set already matches evidence
  pilot       FLEVOPTCV - FLEV (and FLEVOPTALL - FLEV) on the seeds both have, once a pilot is run;
              FLEVOPTCV's overrides the rest

Test: Wilcoxon signed-rank, Holm-corrected within each (comparison, query type). Also shows
check_step5's earlier out-of-sample test (programs/folder_out_of_sample.json: ALLFL BM25 only), and
what a regeneration costs, from the hw evidence files.

Decision (--min-gain, default 0.01):
  strength of a comparison on the FLEV cells
    strong: mean delta >= --min-gain and more significant wins than losses
    weak:   mean delta > 0, not strong;   none: otherwise
  GO     cv strong
  PILOT  cv weak and all not none: generate a few seeds of FLEVOPTCV, run them, rerun this script
  NO-GO  otherwise
  With FLEVOPTCV runs, the pilot decides: GO if FLEVOPTCV - FLEV has mean delta >= --min-gain and no
  significant loss, else NO-GO.

Writes <runs>/folder_sides_decision[_<metric>].md and prints its summary. No LLM call, no run.

Usage (project root):
  python -m src.dspy_experiments.compare_folder_sides
  python -m src.dspy_experiments.compare_folder_sides --metric ndcg_cut_10 --min-gain 0.005
"""
import argparse
import datetime as dt
import glob
import os
import statistics
from collections import defaultdict

import numpy as np

from src.dspy_experiments.build_luna_tables import (ALLFL_ROWS, BLOCKS, FULL_SETS, QT_TAGS, QUERY_FREE, QUERY_SETS,
                                                    run_seeds)
from src.dspy_experiments.common import LUNA_ROOT, PROJECT_ROOT, load_json
from src.dspy_experiments.compare_query_sets import ALPHA, holm, paired, topic_means

FLEV_COLUMNS = [("BASE", "plain query"), ("FL", "+FL"), ("CT", "+CT")]
FLOPT_COLUMNS = FLEV_COLUMNS[:2] + [("DOCFL", "+DOC+FL")] + FLEV_COLUMNS[2:]
OOS_PATH = os.path.join(LUNA_ROOT, "programs", "folder_out_of_sample.json")
HW_EVIDENCE = os.path.join(LUNA_ROOT, "hw", "folder_label_augmentation_with_evidence", "2_folder_context")
PILOT_SEEDS = 5  # what the PILOT verdict suggests generating
PROGRAMS = {"CV": 2, "ALL": 1}  # description sets per seed: folder_A + folder_B, or folder_ALL


def run_dir(runs, qt, config, table, col, query_set, prefix="U5"):
    return os.path.join(runs, f"{prefix}.{QT_TAGS[qt]}.{config}.{table}.{col}{QUERY_SETS[query_set][0]}")


def seeds_of(path):
    return set(run_seeds(path)) if os.path.isdir(path) else set()


def cells(configs, columns, sets=FULL_SETS):
    """(query set, config, column, header) for every cell, plain-query columns with hw only."""
    return [(s, config, col, header) for s in sets for config in configs for col, header in columns
            if s == "hw" or col not in QUERY_FREE]


def compare(runs, metric, a, b, configs, columns, seeds=None, prefixes=("U5", "U5"), sets=FULL_SETS):
    """Rows of table a - table b, Holm-corrected within each query type. prefixes: the samplings of a
    and b (compare_flev_sampling: K5 FLEV against U5 FLEV). sets: the query sets compared (default the
    full ones, which every table has)."""
    rows = []
    for qt in QT_TAGS:
        family = []
        for query_set, config, col, header in cells(configs, columns, sets):
            va, _ = topic_means(run_dir(runs, qt, config, a, col, query_set, prefixes[0]), metric, seeds)
            vb, _ = topic_means(run_dir(runs, qt, config, b, col, query_set, prefixes[1]), metric, seeds)
            family.append({"qt": qt, "set": query_set, "config": config, "column": header, "a": va, "b": vb,
                           "d": paired(va, vb) if va and vb else None})
        tested = [r for r in family if r["d"]]
        for r, p in zip(tested, holm([r["d"][4] for r in tested])):
            r["p"] = p
        rows += family
    return rows


def summary(rows):
    done = [r for r in rows if r["d"]]
    if not done:
        return None
    return {"cells": len(done), "of": len(rows), "mean": float(np.mean([r["d"][0] for r in done])),
            "up": sum(r["d"][0] > 0 for r in done),
            "wins": sum(r["p"] < ALPHA and r["d"][0] > 0 for r in done),
            "losses": sum(r["p"] < ALPHA and r["d"][0] < 0 for r in done)}


def strength(s, min_gain):
    if not s:
        return "missing"
    if s["mean"] >= min_gain and s["wins"] > s["losses"]:
        return "strong"
    return "weak" if s["mean"] > 0 else "none"


def pilot_seeds(runs, table):
    cell = lambda t: run_dir(runs, "T", ALLFL_ROWS[0], t, "BASE", "hw")  # noqa: E731
    return sorted(seeds_of(cell(table)) & seeds_of(cell("FLEV")))


def generation_minutes():
    """(seeds measured, folders per seed, minutes per seed) of the hw evidence generation: gaps between
    consecutive seeds' start times within one run (a gap over an hour is a pause, not a seed)."""
    starts, folders = [], set()
    for path in glob.glob(os.path.join(HW_EVIDENCE, "seed_*.json")):
        data = load_json(path, None)
        starts.append(dt.datetime.fromisoformat(data["generated_at"]))
        folders.add(len(data["folders"]))
    starts.sort()
    gaps = [g for g in ((b - a).total_seconds() / 60 for a, b in zip(starts, starts[1:])) if g < 60]
    return len(starts), max(folders, default=0), (statistics.median(gaps) if gaps else None)


def decide(cv, all_, pilot, min_gain):
    """(verdict, reasons)"""
    if pilot:
        ok = pilot["mean"] >= min_gain and pilot["losses"] == 0
        return ("GO" if ok else "NO-GO"), [
            f"pilot: FLEVOPTCV - FLEV mean delta {pilot['mean']:+.4f} over {pilot['cells']} cells "
            f"({'>=' if pilot['mean'] >= min_gain else '<'} {min_gain}), {pilot['wins']} significant wins, "
            f"{pilot['losses']} significant losses"]
    s_cv, s_all = strength(cv, min_gain), strength(all_, min_gain)
    if s_cv == "missing":
        return "UNDECIDED", ["no FLOPTCV/FLAUG pair on the FLEV cells yet: run step 3 first"]
    reasons = [f"out-of-sample (FLOPTCV - FLAUG): {s_cv}, mean delta {cv['mean']:+.4f} over {cv['cells']} FLEV "
               f"cells (threshold {min_gain}), {cv['wins']} significant wins, {cv['losses']} losses"]
    reasons.append(f"in-sample (FLOPTALL - FLAUG): {s_all}" + (
        f", mean delta {all_['mean']:+.4f}, {all_['wins']} significant wins, {all_['losses']} losses" if all_ else ""))
    if s_cv == "strong":
        return "GO", reasons
    if s_cv == "weak" and s_all not in ("none", "missing"):
        return "PILOT", reasons
    return "NO-GO", reasons


def fmt(values):
    return f"{np.mean(list(values.values())):.4f}" if values else "—"


def summary_row(name, s):
    if not s:
        return f"| {name} | — | — | — | — | — |"
    return f"| {name} | {s['cells']}/{s['of']} | {s['mean']:+.4f} | {s['up']} | {s['wins']} | {s['losses']} |"


def breakdown(rows, key, label):
    lines = [f"| {label} | cells | mean Δ | up | sig. wins | sig. losses |", "|---|---|---|---|---|---|"]
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return lines + [summary_row(f"`{name}`", summary(group)) for name, group in groups.items()]


def cell_tables(title, rows, a, b):
    lines = ["", f"## {title}", "",
             f"Per topic: mean over seeds. Δ = {a} − {b}; W/T/L = topics where {a} is higher / equal / lower; "
             f"p = Wilcoxon, Holm within each query type; * = p < {ALPHA}."]
    for qt in QT_TAGS:
        lines += ["", f"### {qt}", "", f"| set | config | column | {b} | {a} | Δ | W/T/L | p |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in (r for r in rows if r["qt"] == qt):
            if r["d"]:
                d, w, t, l, _ = r["d"]
                stats = f"{d:+.4f} | {w}/{t}/{l} | {r['p']:.3f}{' *' if r['p'] < ALPHA else ''}"
            else:
                stats = "— | — | —"
            lines.append(f"| {r['set']} | `{r['config']}` | {r['column']} | {fmt(r['b'])} | {fmt(r['a'])} | {stats} |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(PROJECT_ROOT, "all_runs_luna"))
    ap.add_argument("--metric", default="ndcg_cut_5")
    ap.add_argument("--min-gain", type=float, default=0.01,
                    help="smallest mean gain over the FLEV cells worth a 30-seed generation (default 0.01)")
    args = ap.parse_args()
    runs, metric = args.runs, args.metric
    all_configs = [c for block in BLOCKS for c in block]

    flev_cells = {fs: compare(runs, metric, f"FLOPT{fs}", "FLAUG", ALLFL_ROWS, FLEV_COLUMNS) for fs in PROGRAMS}
    every_cell = {fs: compare(runs, metric, f"FLOPT{fs}", "FLAUG", all_configs, FLOPT_COLUMNS) for fs in PROGRAMS}
    evidence_rows = compare(runs, metric, "FLEV", "FLAUG", ALLFL_ROWS, FLEV_COLUMNS)
    opt_ev_rows = compare(runs, metric, "FLOPTCV", "FLEV", ALLFL_ROWS, FLEV_COLUMNS)
    pilots = {}
    for fs in PROGRAMS:
        seeds = pilot_seeds(runs, f"FLEVOPT{fs}")
        if seeds:
            pilots[fs] = (seeds, compare(runs, metric, f"FLEVOPT{fs}", "FLEV", ALLFL_ROWS, FLEV_COLUMNS, seeds))

    cv, all_ = summary(flev_cells["CV"]), summary(flev_cells["ALL"])
    pilot = summary(pilots["CV"][1]) if "CV" in pilots else None
    verdict, reasons = decide(cv, all_, pilot, args.min_gain)
    measured, n_folders, minutes = generation_minutes()

    lines = [f"# Optimized folder instructions: is a 30-seed evidence generation worth it? ({metric})", "",
             f"## Verdict: {verdict}", ""] + [f"- {r}" for r in reasons]
    if verdict == "PILOT":
        lines.append(f"- next: generate {PILOT_SEEDS} seeds of FLEVOPTCV, run them and rerun this script "
                     "(what_to_do.md, step 4)")
    opt_ev = summary(opt_ev_rows)
    if opt_ev and opt_ev["mean"] >= 0:
        lines.append(f"- note: FL-opt-cv (one seed-independent description set) is already at or above FL-ev on "
                     f"the FLEV cells (mean Δ {opt_ev['mean']:+.4f}): FLEVOPTCV would have to beat FLOPTCV too, "
                     "not only FLEV")
    if minutes:
        per_set = minutes * 30 / 60
        lines += ["", "## What a regeneration costs", "",
                  f"{n_folders} folders per seed and description set; the hw generation took ~{minutes:.0f} min per "
                  f"seed (measured on {measured} hw seeds), plus Refine retries.", "",
                  "| what | description sets per seed | 30 seeds | 5-seed pilot |", "|---|---|---|---|"]
        for name, n in (("FLEVOPTCV (folder_A + folder_B)", 2), ("FLEVOPTALL (folder_ALL)", 1),
                        ("both", 3)):
            lines.append(f"| {name} | {n} | ~{n * per_set:.1f} h | ~{n * minutes * PILOT_SEEDS / 60:.1f} h |")

    lines += ["", "## Summary", "",
              "| comparison | cells | mean Δ | up | sig. wins | sig. losses |", "|---|---|---|---|---|---|",
              summary_row("**FLOPTCV − FLAUG, FLEV cells (decision, out-of-sample)**", cv),
              summary_row("FLOPTALL − FLAUG, FLEV cells (in-sample)", all_),
              summary_row("FLOPTCV − FLAUG, every FLOPT cell", summary(every_cell["CV"])),
              summary_row("FLOPTALL − FLAUG, every FLOPT cell", summary(every_cell["ALL"])),
              summary_row("FLEV − FLAUG, FLEV cells (what evidence adds, hand-written)", summary(evidence_rows)),
              summary_row("FLOPTCV − FLEV, FLEV cells", opt_ev)]
    for fs, (seeds, rows) in pilots.items():
        lines.append(summary_row(f"FLEVOPT{fs} − FLEV, seeds {seeds}", summary(rows)))
    lines += ["", "Decision comparison by query set and by ALLFL ranker (b = BM25, the index GEPA scored on):", ""]
    lines += breakdown(flev_cells["CV"], "set", "query set") + [""] + breakdown(flev_cells["CV"], "config", "ALLFL row")

    oos = load_json(OOS_PATH, None)
    lines += ["", "## Earlier out-of-sample check (check_step5)", "",
              "ALLFL BM25 only, plain query, mean nDCG@10 over T/TD/TDN, descriptions without Refine: each fold "
              "program on the other fold's topics, against the hand-written instruction. FLOPTCV above is the "
              "same idea through every configuration.", ""]
    if oos:
        lines += ["| direction | topics | labels only | hand-written | optimized | Δ | better / worse |",
                  "|---|---|---|---|---|---|---|"]
        for k, v in oos.items():
            lines.append(f"| {k} | {v['topics']} | {v['labels_only']:.4f} | {v['hand_written']:.4f} | "
                         f"{v['optimized']:.4f} | {v['optimized'] - v['hand_written']:+.4f} | "
                         f"{v['topics_better']} / {v['topics_worse']} |")
    else:
        lines.append(f"No {OOS_PATH}: `python -m src.dspy_experiments.optimization.check_step5` writes it.")

    lines += cell_tables("FLOPTCV − FLAUG on the FLEV cells (decision)", flev_cells["CV"], "FLOPTCV", "FLAUG")
    lines += cell_tables("FLOPTALL − FLAUG on the FLEV cells", flev_cells["ALL"], "FLOPTALL", "FLAUG")
    lines += cell_tables("FLOPTCV − FLAUG on every FLOPT cell", every_cell["CV"], "FLOPTCV", "FLAUG")
    lines += cell_tables("FLOPTALL − FLAUG on every FLOPT cell", every_cell["ALL"], "FLOPTALL", "FLAUG")
    lines += cell_tables("FLEV − FLAUG on the FLEV cells", evidence_rows, "FLEV", "FLAUG")
    lines += cell_tables("FLOPTCV − FLEV on the FLEV cells", opt_ev_rows, "FLOPTCV", "FLEV")
    for fs, (seeds, rows) in pilots.items():
        lines += cell_tables(f"FLEVOPT{fs} − FLEV on seeds {seeds}", rows, f"FLEVOPT{fs}", "FLEV")

    suffix = "" if metric == "ndcg_cut_5" else f"_{metric}"
    out = os.path.join(runs, f"folder_sides_decision{suffix}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    end = next(i for i, line in enumerate(lines) if line.startswith("## Earlier out-of-sample"))
    print("\n".join(lines[:end]))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
