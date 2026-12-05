"""One query set against another, cell by cell, with a paired test over topics.

For every query type, table, configuration and expansion column of build_luna_tables, compares the
run of query set --a with the run of --b (default: opt_cv against hw), and --a with the table's
plain-query column (PLAIN: Base; every folder-side table: its own, FL-aug, FL-ev, FL-opt, ...). A
table with no run yet is left out. A run's value for a topic is its mean
over seeds, so each comparison has 45 pairs, and the mean of the 45 values is the table's cell: the
differences match tables_luna.tex. Test: Wilcoxon signed-rank, Holm-corrected within each (query
type, table, comparison) family.

Also applies Step 6's rule for Table B: the expansion column with the highest mean of --a over the
PLAIN cells (every formulation and configuration).

Writes <runs>/query_sets_<a>_vs_<b>[_<metric>].md and prints its summary.

Usage (project root):
  python -m src.dspy_experiments.compare_query_sets
  python -m src.dspy_experiments.compare_query_sets --a opt_all --b opt_cv
  python -m src.dspy_experiments.compare_query_sets --a web          (Step 9: CT cells of PLAIN, FLAUG, FLEV, FW)
  python -m src.dspy_experiments.compare_query_sets --metric ndcg_cut_10
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import scipy.stats as st

from src.dspy_experiments.build_luna_tables import (ALLFL_ROWS, BLOCKS, PER_SEED_TABLES, QT_TAGS, QUERY_FREE,
                                                    QUERY_SETS, TABLES, TOPIC_IDS, in_scope)
from src.dspy_experiments.common import PROJECT_ROOT

REFERENCE = {"PLAIN": ("PLAIN", "BASE"), **{t: (t, "BASE") for t in TABLES if t != "PLAIN"}}
# The cells GEPA scored while optimizing (PLAIN label; docs on W only, the other arms on W and b).
OBJECTIVE_CELLS = {"W.TOFS.s---2.c": {"DOC", "FL", "CT"}, "-.----.-.b": {"FL", "CT"}}
ALPHA = 0.05
EPS = 1e-12


def topic_means(run_dir, metric, seeds=None):
    """({topic: mean over the run's seeds}, number of seed files), or (None, 0) if no metrics yet.
    seeds: only these seeds' files (a seed-independent run is always its one file)."""
    paths = (glob.glob(os.path.join(run_dir, "Random*_TopicsFolderMetrics.json"))
             + glob.glob(os.path.join(run_dir, "AllFolderLabel_TopicsFolderMetrics.json")))
    if seeds is not None:
        keep = {f"Random{s}_TopicsFolderMetrics.json" for s in seeds} | {"AllFolderLabel_TopicsFolderMetrics.json"}
        paths = [p for p in paths if os.path.basename(p) in keep]
    if not paths:
        return None, 0
    values = defaultdict(list)
    for path in paths:
        with open(path, encoding="utf-8") as f:
            topics = json.load(f)
        for tid in TOPIC_IDS:  # a topic with an empty ranking is not in the file: it scores 0
            values[tid].append(topics.get(tid, {}).get(metric, 0.0))
    return {t: float(np.mean(v)) for t, v in values.items()}, len(paths)


def paired(x, y):
    """x - y over the topics both have: (mean difference, wins, ties, losses, Wilcoxon p)."""
    d = np.array([x[t] - y[t] for t in sorted(set(x) & set(y))])
    wins, losses = int((d > EPS).sum()), int((d < -EPS).sum())
    p = float(st.wilcoxon(d).pvalue) if wins + losses else 1.0
    return float(d.mean()), wins, len(d) - wins - losses, losses, p


def holm(pvalues):
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(sorted(range(len(pvalues)), key=lambda i: pvalues[i])):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def collect(runs, metric, a, b):
    """One row per (query type, table, configuration, expansion column), with both tests."""
    rows = []
    for qt in QT_TAGS:
        for table, columns in TABLES.items():
            family = []
            for config in ALLFL_ROWS if table in PER_SEED_TABLES else [c for block in BLOCKS for c in block]:
                prefix = os.path.join(runs, f"U5.{QT_TAGS[qt]}.{config}.")
                ref, _ = topic_means(prefix + ".".join(REFERENCE[table]), metric)
                for header, (tab, col) in columns:
                    if tab != table or col in QUERY_FREE or not (in_scope(a, tab, col) and in_scope(b, tab, col)):
                        continue  # a web cell only where the web set has text (build_luna_tables.SET_SCOPE)
                    va, na = topic_means(prefix + f"{tab}.{col}{QUERY_SETS[a][0]}", metric)
                    vb, nb = topic_means(prefix + f"{tab}.{col}{QUERY_SETS[b][0]}", metric)
                    family.append({"qt": qt, "table": table, "config": config, "column": header, "col": col,
                                   "ref": ref, "a": va, "b": vb, "seeds": (na, nb),
                                   "ab": paired(va, vb) if va and vb else None,
                                   "aref": paired(va, ref) if va and ref else None})
            if not any(r["a"] or r["b"] for r in family):
                continue  # no run of this table yet
            for key in ("ab", "aref"):
                tested = [r for r in family if r[key]]
                for r, p in zip(tested, holm([r[key][4] for r in tested])):
                    r[key + "_holm"] = p
            rows += family
    return rows


def mean_of(values):
    return f"{np.mean(list(values.values())):.4f}" if values else "—"


def delta(r, key):
    if not r[key]:
        return "—", "—", "—"
    d, w, t, l, _ = r[key]
    p = r[key + "_holm"]
    return f"{d:+.4f}", f"{w}/{t}/{l}", f"{p:.3f}{' *' if p < ALPHA else ''}"


def render(rows, a, b, metric):
    na, nb = (QUERY_SETS[s][1] for s in (a, b))
    lines = [f"# {a} ({na}) vs {b} ({nb}), {metric}", "",
             f"Per topic: mean over seeds (45 pairs). Δ = {na} − {nb}, or {na} − the table's plain-query "
             f"column (Base / FL-aug / FL-ev). W/T/L = topics where {na} is higher / equal / lower. "
             f"p = Wilcoxon signed-rank, Holm-corrected within each formulation × table; * = p < {ALPHA}.", ""]

    ab = [r for r in rows if r["ab"]]
    up = [r for r in ab if r["ab"][0] > 0]
    sig_up = [r for r in ab if r["ab_holm"] < ALPHA and r["ab"][0] > 0]
    sig_down = [r for r in ab if r["ab_holm"] < ALPHA and r["ab"][0] < 0]
    partial = [r for r in rows if r["a"] and r["b"] and r["seeds"][0] != r["seeds"][1]]
    lines += ["## Summary", "",
              f"- cells compared: {len(ab)} of {len(rows)}"
              + (f" ({len(rows) - len(ab)} still missing a run)" if len(ab) < len(rows) else ""),
              f"- {na} higher than {nb}: {len(up)}; significantly higher: {len(sig_up)}; "
              f"significantly lower: {len(sig_down)}"]
    if partial:
        lines.append(f"- WARNING: {len(partial)} cells compare runs with different seed counts (a run is "
                     f"still going?), e.g. {partial[0]['qt']} {partial[0]['table']} {partial[0]['config']} "
                     f"{partial[0]['column']}: {partial[0]['seeds']}")
    for table in TABLES:
        cells = [r for r in ab if r["table"] == table]
        if cells:
            lines.append(f"- {table}: mean Δ {np.mean([r['ab'][0] for r in cells]):+.4f} over {len(cells)} cells")

    lines += ["", "## Cells GEPA optimized for (PLAIN; docs on W only)", "",
              f"| QT | config | column | {nb} | {na} | Δ | W/T/L | p |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["table"] == "PLAIN" and r["col"] in OBJECTIVE_CELLS.get(r["config"], ()):
            lines.append(f"| {r['qt']} | `{r['config']}` | {r['column']} | {mean_of(r['b'])} | {mean_of(r['a'])} | "
                         + " | ".join(delta(r, "ab")) + " |")

    plain = [r for r in rows if r["table"] == "PLAIN"]
    by_col = defaultdict(list)
    for r in plain:
        by_col[r["column"]].append(np.mean(list(r["a"].values())) if r["a"] else None)
    lines += ["", f"## Step 6 §5.2: query arm for Table B (mean of {na} over the PLAIN cells)", ""]
    for col, values in by_col.items():
        done = [v for v in values if v is not None]
        lines.append(f"- {col}: {np.mean(done):.4f} over {len(done)}/{len(values)} cells" if done
                     else f"- {col}: no runs yet")
    if by_col and all(v is not None for values in by_col.values() for v in values):
        best = max(by_col, key=lambda c: np.mean(by_col[c]))
        lines.append(f"- **best: {best}**")
    else:
        lines.append(f"- not decided: some PLAIN cells of {na} have no run yet")

    for qt in QT_TAGS:
        for table in TABLES:
            cells = [r for r in rows if r["qt"] == qt and r["table"] == table]
            if not cells:
                continue
            ref_name = next(h for h, tc in TABLES[table] if tc == REFERENCE[table])
            lines += ["", f"## {qt} · {table}", "",
                      f"| config | column | {ref_name} | {nb} | {na} | Δ {na}−{nb} | W/T/L | p | Δ {na}−{ref_name} | W/T/L | p |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in cells:
                lines.append(f"| `{r['config']}` | {r['column']} | {mean_of(r['ref'])} | {mean_of(r['b'])} | "
                             f"{mean_of(r['a'])} | " + " | ".join(delta(r, "ab")) + " | "
                             + " | ".join(delta(r, "aref")) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(PROJECT_ROOT, "all_runs_luna"))
    ap.add_argument("--metric", default="ndcg_cut_5")
    ap.add_argument("--a", default="opt_cv", choices=list(QUERY_SETS))
    ap.add_argument("--b", default="hw", choices=list(QUERY_SETS))
    args = ap.parse_args()
    if args.a == args.b:
        ap.error("--a and --b must differ")

    lines = render(collect(args.runs, args.metric, args.a, args.b), args.a, args.b, args.metric)
    suffix = "" if args.metric == "ndcg_cut_5" else f"_{args.metric}"
    out = os.path.join(args.runs, f"query_sets_{args.a}_vs_{args.b}{suffix}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    end = next(i for i, line in enumerate(lines) if line.startswith("## ") and "·" in line)
    print("\n".join(lines[:end]))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
