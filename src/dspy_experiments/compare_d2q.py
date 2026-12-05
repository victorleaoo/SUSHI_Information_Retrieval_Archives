"""Step 8: is Doc2Query folder text promising enough to try later with evidence?

Compares, per topic (mean over seeds, 45 pairs), the Doc2Query folder tables with FLAUG (Step 8's .FH,
the hand-written description, also written from the classification alone):

  FDQ   - FLAUG   the search topics alone (length-matched to FLAUG's text)
  FDQK  - FLAUG   the search topics plus the keywords
  FDQF  - FLAUG   the search topics plus the facets
  FDQKF - FLAUG   the search topics plus the keywords and the facets
  FDQK / FDQF / FDQKF - FDQ   what the keywords, the facets and both add

Decision rule (fixed before the runs), for each of FDQ, FDQK, FDQF and FDQKF:
  (1) its mean metric on -.----.-.b, plain query (BASE), averaged over T, TD and TDN, is at least
      FLAUG's; and
  (2) on W.TOFS.s---2.c, plain query, it is not significantly worse than FLAUG for any query type:
      Wilcoxon, Holm over the Doc2Query group (4 tables x 3 query types = 12 tests).
  PROMISING if any of the four passes both, else NOT PROMISING; UNDECIDED while a run is missing.

Context: every cell (configuration x column x query set), Holm within each query type as in
compare_folder_sides, and the indexed lengths of the five folder texts.

Writes <runs>/d2q_decision[_<metric>].md and prints its summary. No LLM call, no run.

Usage (project root):
  python -m src.dspy_experiments.compare_d2q
  python -m src.dspy_experiments.compare_d2q --metric ndcg_cut_10
"""
import argparse
import os
import statistics

import numpy as np

from src.dspy_experiments.build_luna_tables import BLOCKS, QT_TAGS
from src.dspy_experiments.common import LUNA_ROOT, PROJECT_ROOT, folder_desc_path, load_json
from src.dspy_experiments.compare_folder_sides import (FLEV_COLUMNS, cell_tables, compare, run_dir, summary,
                                                       summary_row)
from src.dspy_experiments.compare_query_sets import ALPHA, holm, paired, topic_means

D2Q_TABLES = {"FDQ": "d2q", "FDQK": "d2q_k", "FDQF": "d2q_f", "FDQKF": "d2q_kf"}  # table -> folder set
# table -> what it appends to FDQ's search topics
ADDS = {"FDQK": "the keywords", "FDQF": "the facets", "FDQKF": "the keywords and the facets"}
REFERENCE = "FLAUG"
MEAN_CONFIG = "-.----.-.b"
TEST_CONFIG = "W.TOFS.s---2.c"


def mean_value(runs, metric, table, config):
    """Mean over T, TD and TDN of the plain-query run's cell, or None if a query type has no run."""
    cells = []
    for qt in QT_TAGS:
        values, _ = topic_means(run_dir(runs, qt, config, table, "BASE", "hw"), metric)
        if not values:
            return None
        cells.append(float(np.mean(list(values.values()))))
    return float(np.mean(cells))


def group_tests(runs, metric):
    """{(table, qt): (mean difference, wins, ties, losses, Holm p) or None} on TEST_CONFIG, plain query."""
    keys, tests = [], []
    for table in D2Q_TABLES:
        for qt in QT_TAGS:
            a, _ = topic_means(run_dir(runs, qt, TEST_CONFIG, table, "BASE", "hw"), metric)
            b, _ = topic_means(run_dir(runs, qt, TEST_CONFIG, REFERENCE, "BASE", "hw"), metric)
            keys.append((table, qt))
            tests.append(paired(a, b) if a and b else None)
    done = [i for i, t in enumerate(tests) if t]
    adjusted = holm([tests[i][4] for i in done])
    out = {k: None for k in keys}
    for i, p in zip(done, adjusted):
        out[keys[i]] = tests[i][:4] + (p,)
    return out


def decide(means, tests):
    """(verdict, {table: passes}, reasons)"""
    ref = means[REFERENCE]
    passes, reasons, missing = {}, [], False
    for table in D2Q_TABLES:
        mine = [tests[(table, qt)] for qt in QT_TAGS]
        if means[table] is None or ref is None or not all(mine):
            reasons.append(f"{table}: runs missing")
            missing = True
            continue
        reaches = means[table] >= ref
        losses = [qt for qt, t in zip(QT_TAGS, mine) if t[4] < ALPHA and t[0] < 0]
        passes[table] = reaches and not losses
        reasons.append(f"{table}: (1) {MEAN_CONFIG} plain query, mean over T/TD/TDN {means[table]:.4f} vs "
                       f"{REFERENCE} {ref:.4f} ({'reaches' if reaches else 'below'}); (2) {TEST_CONFIG} plain "
                       f"query: {'significantly worse on ' + ', '.join(losses) if losses else 'no significant loss'}"
                       f" -> {'passes' if passes[table] else 'fails'}")
    if any(passes.values()):
        return "PROMISING", passes, reasons
    return ("UNDECIDED" if missing else "NOT PROMISING"), passes, reasons


def mean_words(folder_set):
    """Mean indexed words per valid folder (core themes + related concepts), or None."""
    data = load_json(folder_desc_path(os.path.join(LUNA_ROOT, folder_set)), None)
    if data is None:
        return None, 0, 0
    folders = data["folders"].values()
    valid = [e["parsed"] for e in folders if e.get("valid")]
    words = [len((p.get("core_themes") or "").split()) + len(", ".join(p.get("related_concepts") or []).split())
             for p in valid]
    return (statistics.mean(words) if words else None), len(valid), len(data["folders"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(PROJECT_ROOT, "all_runs_luna"))
    ap.add_argument("--metric", default="ndcg_cut_5")
    args = ap.parse_args()
    runs, metric = args.runs, args.metric
    all_configs = [c for block in BLOCKS for c in block]

    means = {t: mean_value(runs, metric, t, MEAN_CONFIG) for t in [REFERENCE, *D2Q_TABLES]}
    tests = group_tests(runs, metric)
    verdict, _, reasons = decide(means, tests)
    vs_ref = {t: compare(runs, metric, t, REFERENCE, all_configs, FLEV_COLUMNS) for t in D2Q_TABLES}
    added = {t: compare(runs, metric, t, "FDQ", all_configs, FLEV_COLUMNS) for t in ADDS}

    lines = [f"# Doc2Query folder text (Step 8): promising enough to try with evidence? ({metric})", "",
             f"## Verdict: {verdict}", ""] + [f"- {r}" for r in reasons]

    lines += ["", "## Indexed folder text", "", "| set | valid folders | mean words |", "|---|---|---|"]
    for name, folder_set in (("FLAUG (hw)", "hw"), *((f"{t} ({fs})", fs) for t, fs in D2Q_TABLES.items())):
        words, valid, total = mean_words(folder_set)
        lines.append(f"| {name} | {valid}/{total} | {f'{words:.0f}' if words else '—'} |")
    raw = load_json(os.path.join(LUNA_ROOT, "d2q", "raw.json"), None)
    if raw:
        lines.append(f"\nN = {raw.get('n_topics', '—')} search topics per folder "
                     f"(hw mean {raw.get('hw_mean_words', '—')} words).")

    lines += ["", f"## Decision group: {TEST_CONFIG}, plain query", "",
              f"Δ = table − {REFERENCE}; W/T/L over the 45 topics; p = Wilcoxon, Holm over these "
              f"{len(tests)} tests; * = p < {ALPHA}.", "", "| table | query | Δ | W/T/L | p |", "|---|---|---|---|---|"]
    for (table, qt), t in tests.items():
        lines.append(f"| {table} | {qt} | " + (f"{t[0]:+.4f} | {t[1]}/{t[2]}/{t[3]} | {t[4]:.3f}"
                                              f"{' *' if t[4] < ALPHA else ''} |" if t else "— | — | — |"))
    lines += ["", f"## {MEAN_CONFIG}, plain query, mean over T/TD/TDN", "", "| table | mean |", "|---|---|"]
    lines += [f"| {t} | {'—' if v is None else f'{v:.4f}'} |" for t, v in means.items()]

    lines += ["", "## Summary over every cell (context)", "",
              "| comparison | cells | mean Δ | up | sig. wins | sig. losses |", "|---|---|---|---|---|---|"]
    lines += [summary_row(f"{t} − {REFERENCE}", summary(rows)) for t, rows in vs_ref.items()]
    lines += [summary_row(f"{t} − FDQ (what {what} add)", summary(added[t])) for t, what in ADDS.items()]

    for t, rows in vs_ref.items():
        lines += cell_tables(f"{t} − {REFERENCE} on every cell", rows, t, REFERENCE)
    for t, rows in added.items():
        lines += cell_tables(f"{t} − FDQ on every cell", rows, t, "FDQ")

    suffix = "" if metric == "ndcg_cut_5" else f"_{metric}"
    out = os.path.join(runs, f"d2q_decision{suffix}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    end = next(i for i, line in enumerate(lines) if line.startswith("## Summary over every cell"))
    print("\n".join(lines[:end]))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
