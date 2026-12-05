"""Step 9: does the open web add something the model does not already know?

Compares, per topic (mean over seeds, 45 pairs), the runs whose text was written with web notes
(generation/web_notes.py, generation/generate_web.py) with their no-web counterparts. A side is a table,
a column and a query set, over the 10 configurations x T, TD and TDN (30 cells; FLEV: its 3 ALLFL rows,
9 cells). .QWEB is the hand-written Core Themes prompt with the topic's notes (query set web); FW the
hand-written folder prompt with the label's notes; FLAUG the hand-written folder text (.FH).

  primary (web_search.md 9.1, decision 3)
    QWEB on .FH            FLAUG CT web  - FLAUG CT hw
    FW, plain query        FW plain      - FLAUG plain
    FW, Filing             FW FL         - FLAUG FL          (hand-written Filing)
    FW, Core Themes        FW CT         - FLAUG CT          (hand-written Core Themes)
  secondary
    QWEB on plain labels   PLAIN CT web  - PLAIN CT hw, and PLAIN CT web - PLAIN Base
    web on both sides      FW CT web     - FLAUG CT hw
    QWEB on evidence       FLEV CT web   - FLEV CT hw        (does web add to the strongest system?)
  context
    FW CT web - FW CT hw (the web query on web folder text), FW CT web - FLAUG CT web (the web folder text
    under the web query)

Decision rule (fixed 16 October, before any search: web_search.md 9.1, decision 5), for each of the two
candidates, QWEB on .FH and FW with the hand-written Core Themes query:
  (1) its mean metric over the 30 cells is at least its no-web counterpart's; and
  (2) on -.----.-.b and on W.TOFS.s---2.c it is not significantly worse for any query type: Wilcoxon,
      Holm over the web group (2 candidates x 2 configurations x 3 query types = 12 tests).
  PROMISING (worth combining with evidence) if either passes both, else NOT PROMISING; UNDECIDED while a
  run is missing.
Every other comparison: Wilcoxon, Holm within each (comparison, query type), as in compare_folder_sides.

Also reports what the paper needs about the search (web_notes.summary: items, dropped and leak counts,
searches, tokens, source sites, dates, model, effort, filter), how many items fell back to the hand-written
text, and the indexed lengths of the web and hand-written text (the notes, not the length, should be the
only difference).

Writes <runs>/web_decision[_<metric>].md and prints its summary. No LLM call, no run.

Usage (project root):
  python3 -m src.dspy_experiments.compare_web
  python3 -m src.dspy_experiments.compare_web --metric ndcg_cut_10
"""
import argparse
import os
import statistics

import numpy as np

from src.dspy_experiments.build_luna_tables import ALLFL_ROWS, BLOCKS, QT_TAGS, QUERY_FREE
from src.dspy_experiments.common import LUNA_ROOT, PROJECT_ROOT, QUERY_TYPE_FIELDS, folder_desc_path, load_json
from src.dspy_experiments.compare_d2q import mean_words
from src.dspy_experiments.compare_folder_sides import cell_tables, run_dir, summary, summary_row
from src.dspy_experiments.compare_query_sets import ALPHA, holm, paired, topic_means
from src.dspy_experiments.generation.web_notes import PRICE_PER_SEARCH
from src.dspy_experiments.generation.web_notes import summary as notes_summary

CONFIGS = [c for block in BLOCKS for c in block]
TEST_CONFIGS = ["-.----.-.b", "W.TOFS.s---2.c"]
CT_DIR = os.path.join("query_expansion", "2_core_themes_and_related_concepts")
COLUMN_NAMES = {"BASE": "Base", "FL": "FL", "CT": "CT"}
# A side: (table, column, query set).
QWEB_FH, CT_FH = ("FLAUG", "CT", "web"), ("FLAUG", "CT", "hw")
FW_CT = ("FW", "CT", "hw")
# name -> (web side, no-web side): the decision rule's two candidates
CANDIDATES = {"QWEB on .FH": (QWEB_FH, CT_FH), "FW, Core Themes": (FW_CT, CT_FH)}
# (group, name, a, b, configurations)
COMPARISONS = [
    ("primary", "QWEB on .FH", QWEB_FH, CT_FH, CONFIGS),
    ("primary", "FW, plain query", ("FW", "BASE", "hw"), ("FLAUG", "BASE", "hw"), CONFIGS),
    ("primary", "FW, Filing", ("FW", "FL", "hw"), ("FLAUG", "FL", "hw"), CONFIGS),
    ("primary", "FW, Core Themes", FW_CT, CT_FH, CONFIGS),
    ("secondary", "QWEB on plain labels", ("PLAIN", "CT", "web"), ("PLAIN", "CT", "hw"), CONFIGS),
    ("secondary", "QWEB on plain labels vs Base", ("PLAIN", "CT", "web"), ("PLAIN", "BASE", "hw"), CONFIGS),
    ("secondary", "web on both sides", ("FW", "CT", "web"), CT_FH, CONFIGS),
    ("secondary", "QWEB on evidence", ("FLEV", "CT", "web"), ("FLEV", "CT", "hw"), ALLFL_ROWS),
    ("context", "web query on web folder text", ("FW", "CT", "web"), FW_CT, CONFIGS),
    ("context", "web folder text under the web query", ("FW", "CT", "web"), QWEB_FH, CONFIGS),
]


def side_name(side):
    table, column, query_set = side
    return f"{table} {COLUMN_NAMES[column]}" + ("" if column in QUERY_FREE else f" {query_set}")


def values(runs, metric, side, qt, config):
    table, column, query_set = side
    return topic_means(run_dir(runs, qt, config, table, column, query_set), metric)[0]


def contrast(runs, metric, a, b, configs):
    """Rows of side a - side b, one per (query type, configuration), Holm-corrected within each query type;
    the shape compare_folder_sides.cell_tables prints."""
    rows = []
    for qt in QT_TAGS:
        family = []
        for config in configs:
            va, vb = values(runs, metric, a, qt, config), values(runs, metric, b, qt, config)
            family.append({"qt": qt, "set": f"{a[2]} / {b[2]}", "config": config,
                           "column": COLUMN_NAMES[a[1]] if a[1] == b[1] else f"{COLUMN_NAMES[a[1]]} / {COLUMN_NAMES[b[1]]}",
                           "a": va, "b": vb, "d": paired(va, vb) if va and vb else None})
        tested = [r for r in family if r["d"]]
        for r, p in zip(tested, holm([r["d"][4] for r in tested])):
            r["p"] = p
        rows += family
    return rows


def mean_value(runs, metric, side, configs=CONFIGS):
    """Mean over the cells (T, TD, TDN x configurations) of the per-cell mean over topics, or None if a
    cell has no run."""
    cells = []
    for qt in QT_TAGS:
        for config in configs:
            v = values(runs, metric, side, qt, config)
            if not v:
                return None
            cells.append(float(np.mean(list(v.values()))))
    return float(np.mean(cells))


def group_tests(runs, metric):
    """{(candidate, config, qt): (mean difference, wins, ties, losses, Holm p) or None}: the web group."""
    keys, tests = [], []
    for name, (a, b) in CANDIDATES.items():
        for config in TEST_CONFIGS:
            for qt in QT_TAGS:
                va, vb = values(runs, metric, a, qt, config), values(runs, metric, b, qt, config)
                keys.append((name, config, qt))
                tests.append(paired(va, vb) if va and vb else None)
    done = [i for i, t in enumerate(tests) if t]
    out = {k: None for k in keys}
    for i, p in zip(done, holm([tests[i][4] for i in done])):
        out[keys[i]] = tests[i][:4] + (p,)
    return out


def decide(means, tests):
    """(verdict, reasons)"""
    passes, reasons, missing = {}, [], False
    for name, (a, b) in CANDIDATES.items():
        mine = [tests[(name, c, qt)] for c in TEST_CONFIGS for qt in QT_TAGS]
        if means[a] is None or means[b] is None or not all(mine):
            reasons.append(f"{name}: runs missing")
            missing = True
            continue
        reaches = means[a] >= means[b]
        losses = [f"{c} {qt}" for c in TEST_CONFIGS for qt in QT_TAGS
                  if tests[(name, c, qt)][4] < ALPHA and tests[(name, c, qt)][0] < 0]
        passes[name] = reaches and not losses
        reasons.append(f"{name} ({side_name(a)} vs {side_name(b)}): (1) mean over the 30 cells {means[a]:.4f} vs "
                       f"{means[b]:.4f} ({'reaches' if reaches else 'below'}); (2) "
                       f"{'significantly worse on ' + ', '.join(losses) if losses else 'no significant loss'} on "
                       f"{' and '.join(TEST_CONFIGS)} -> {'passes' if passes[name] else 'fails'}")
    if any(passes.values()):
        return "PROMISING", reasons
    return ("UNDECIDED" if missing else "NOT PROMISING"), reasons


def query_words(query_set, qt):
    """(mean indexed words of the valid Core Themes text, valid topics, topics, hand-written fallbacks)"""
    data = load_json(os.path.join(LUNA_ROOT, query_set, CT_DIR, f"{qt}.json"), None)
    if data is None:
        return None, 0, 0, 0
    recs = [e.get("core_themes") or {} for e in data["topics"].values()]
    words = [len((r["parsed"].get("core_themes") or "").split()) + len(", ".join(r["parsed"].get("related_concepts") or []).split())
             for r in recs if r.get("valid")]
    return (statistics.mean(words) if words else None), len(words), len(recs), sum(bool(r.get("web_fallback")) for r in recs)


def search_lines():
    lines = ["", "## The search (Step 9a)", ""]
    for kind in ("topics", "folders"):
        s = notes_summary(kind)
        if not s["items"]:
            lines.append(f"- {kind}: not searched")
            continue
        lines += [f"- **{kind}**: {s['items']}/{s['of']} items; status {s['status']}"
                  + (f"; dropped for {s['drop_reasons']}" if s["drop_reasons"] else ""),
                  f"  - {s['leaked_once']} items had a blocked source or a SUSHI/NTCIR mention at least once"
                  + (f" (blocked sources by site, over all attempts: {s['blocked_hosts']})" if s["blocked_hosts"] else ""),
                  f"  - {s['searches']} searches (${s['searches'] * PRICE_PER_SEARCH:.2f} in search fees); tokens "
                  f"{s['tokens']}",
                  f"  - ok notes: mean {s['mean_words']:.0f} words and {s['mean_sources']:.1f} sources" if s["mean_words"]
                  else "  - no ok notes",
                  f"  - model {', '.join(s['models'])}, effort {', '.join(s['efforts'])}, blocked_domains sent "
                  f"{s['filters']}; searched {s['searched_from']} to {s['searched_to']}",
                  "  - most frequent source sites: " + ", ".join(f"{h} ({n})" for h, n in s["hosts"])]
    return lines


def text_lines():
    lines = ["", "## The text (Step 9b)", "", "| text | valid | hand-written fallback | mean indexed words |",
             "|---|---|---|---|"]
    for qt in QUERY_TYPE_FIELDS:
        for query_set in ("hw", "web"):
            words, valid, total, fallback = query_words(query_set, qt)
            lines.append(f"| Core Themes {qt} {query_set} | {valid}/{total} | {fallback if query_set == 'web' else '—'} | "
                         f"{f'{words:.0f}' if words else '—'} |")
    web = load_json(folder_desc_path(os.path.join(LUNA_ROOT, "web")), {"folders": {}})["folders"]
    fallback = sum(bool(e.get("web_fallback")) for e in web.values())
    for name, folder_set in (("folders hw (.FH)", "hw"), ("folders web (FW)", "web")):
        words, valid, total = mean_words(folder_set)
        lines.append(f"| {name} | {valid}/{total} | {fallback if folder_set == 'web' else '—'} | "
                     f"{f'{words:.0f}' if words else '—'} |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(PROJECT_ROOT, "all_runs_luna"))
    ap.add_argument("--metric", default="ndcg_cut_5")
    args = ap.parse_args()
    runs, metric = args.runs, args.metric

    means = {side: mean_value(runs, metric, side) for pair in CANDIDATES.values() for side in pair}
    tests = group_tests(runs, metric)
    verdict, reasons = decide(means, tests)
    rows = {name: contrast(runs, metric, a, b, configs) for _, name, a, b, configs in COMPARISONS}

    lines = [f"# Web search (Step 9): promising enough to combine with evidence? ({metric})", "",
             f"## Verdict: {verdict}", ""] + [f"- {r}" for r in reasons]

    lines += ["", f"## Decision group: {' and '.join(TEST_CONFIGS)}", "",
              f"Δ = web − no web; W/T/L over the 45 topics; p = Wilcoxon, Holm over these {len(tests)} tests; "
              f"* = p < {ALPHA}.", "", "| candidate | config | query | Δ | W/T/L | p |", "|---|---|---|---|---|---|"]
    for (name, config, qt), t in tests.items():
        lines.append(f"| {name} | `{config}` | {qt} | " + (f"{t[0]:+.4f} | {t[1]}/{t[2]}/{t[3]} | {t[4]:.3f}"
                                                          f"{' *' if t[4] < ALPHA else ''} |" if t else "— | — | — |"))
    lines += ["", "## Mean over the 30 cells", "", "| candidate | web | no web | Δ |", "|---|---|---|---|"]
    for name, (a, b) in CANDIDATES.items():
        ma, mb = means[a], means[b]
        lines.append(f"| {name} | {'—' if ma is None else f'{ma:.4f}'} | {'—' if mb is None else f'{mb:.4f}'} | "
                     + ("—" if ma is None or mb is None else f"{ma - mb:+.4f}") + " |")

    lines += ["", "## Summary over the cells", "",
              "Mean Δ over the cells both sides have; up = cells where the first side is higher; significance: "
              "Wilcoxon, Holm within each query type.", "",
              "| comparison | cells | mean Δ | up | sig. wins | sig. losses |", "|---|---|---|---|---|---|"]
    for group, name, a, b, _ in COMPARISONS:
        lines.append(summary_row(f"{group}: {name} ({side_name(a)} − {side_name(b)})", summary(rows[name])))

    lines += search_lines() + text_lines()

    for group, name, a, b, _ in COMPARISONS:
        lines += cell_tables(f"{group}: {name}, {side_name(a)} − {side_name(b)}", rows[name], side_name(a), side_name(b))

    suffix = "" if metric == "ndcg_cut_5" else f"_{metric}"
    out = os.path.join(runs, f"web_decision{suffix}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    end = next(i for i, line in enumerate(lines) if line.startswith("## The text"))
    print("\n".join(lines[:end]))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
