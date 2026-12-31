"""reports/dissertation_plan.md §2: the planned comparisons C1-C7, in the plan's protocol.

Each comparison is a set of cells (fixed configuration x T/TD/TDN x fixed column). Per cell: Δ nDCG@5 over the 45
topics (per topic: mean over seeds), paired-bootstrap 95% CI, W/T/L, Wilcoxon, Holm over every cell of the RQ family
(as the plan fixes it). Per comparison, a pooled test as a summary: per topic, the mean Δ over the comparison's
cells, with its bootstrap CI, W/T/L and Wilcoxon, Holm over the comparisons of the family.

Where each side runs: b and e from all_runs_luna_untuned (original retrieval). W from all_runs_luna_untuned too, except where W has
FL-ev on either side (C4, C6): those cells use all_runs_luna_fix/order on both sides, the only W FL-ev rows there
are (E2). C7 uses the reranked runs of runs_not_covered/all_runs_luna_rerank against their first stages; its third stage (rerank.py
PLAN_STAGES 8) was run with the order fix, and is reranked into runs_not_covered/all_runs_luna_rerank/order/. C8 and C9 are elsewhere
(E5; e1_e3.md).

Writes reports/analysis/planned_comparisons.md.

Usage (project root): python3 -m src.dspy_experiments.analysis.planned
"""
import os

import numpy as np
import scipy.stats as st

from src.dspy_experiments.analysis.e1_e3 import (ALPHA, DETAIL_HEADER, FIXED, MAIN, N_BOOT, RNG, W, cell,
                                                 detail_rows, fix_root, run_dir)
from src.dspy_experiments.analysis.topics import md_table
from src.dspy_experiments.build_luna_tables import QT_TAGS, TOPIC_IDS
from src.dspy_experiments.common import PROJECT_ROOT
from src.dspy_experiments.stats import EPS, holm, topic_means

RR = os.path.join(PROJECT_ROOT, "runs_not_covered/all_runs_luna_rerank")
OUT = os.path.join(PROJECT_ROOT, "reports", "analysis", "planned_comparisons.md")
ORDER = fix_root("order")


def cells_of(pairs):
    """[(config, qt, column, new dir, ref dir)] for every qt of each (config, column, new, ref, root of new, root of
    ref) in pairs."""
    return [(cfg, qt, col, run_dir(rn, qt, cfg, new), run_dir(rr, qt, cfg, ref))
            for cfg, col, new, ref, rn, rr in pairs for qt in QT_TAGS]


def ev_root(cfg):
    return ORDER if cfg == W else MAIN


COMPARISONS = [
    ("C1", "RQ1", "CT vs plain query, on plain labels",
     cells_of([(c, "BASE→CT", "PLAIN.CT", "PLAIN.BASE", MAIN, MAIN) for c in FIXED])),
    ("C2", "RQ1", "FL-aug vs plain label, plain query",
     cells_of([(c, "BASE", "FLAUG.BASE", "PLAIN.BASE", MAIN, MAIN) for c in FIXED])),
    ("C3", "RQ1", "FL-aug + CT vs FL-aug, plain query",
     cells_of([(c, "BASE→CT", "FLAUG.CT", "FLAUG.BASE", MAIN, MAIN) for c in FIXED])),
    ("C4", "RQ2", "FL-ev vs FL-aug (W: order fix on both sides)",
     cells_of([(c, col, f"FLEV.{col}", f"FLAUG.{col}", ev_root(c), ev_root(c))
               for c in FIXED for col in ("BASE", "CT")])),
    ("C5", "RQ2", "FW vs FL-aug",
     cells_of([(c, col, f"FW.{col}", f"FLAUG.{col}", MAIN, MAIN) for c in FIXED for col in ("BASE", "CT")])),
    ("C6", "RQ2", "FL-ev+web vs FL-ev (W: order fix on both sides)",
     cells_of([(c, col, f"FWEV.{col}", f"FLEV.{col}", ev_root(c), ev_root(c))
               for c in FIXED for col in ("BASE", "CT")])),
    ("C7", "RQ3", "reranked vs first stage, on W: 1 PLAIN, 2 FL-aug (plain query), 3 FL-ev+web + CT (order fix)",
     cells_of([(W, "PLAIN.BASE", "PLAIN.BASE.RRN", "PLAIN.BASE", RR, MAIN),
               (W, "FLAUG.BASE", "FLAUG.BASE.RRN", "FLAUG.BASE", RR, MAIN),
               (W, "FWEV.CT", "FWEV.CT.RRN", "FWEV.CT", os.path.join(RR, "order"), ORDER)])),
]


def topic_delta(new_dir, ref_dir):
    a, _ = topic_means(new_dir, "ndcg_cut_5")
    b, _ = topic_means(ref_dir, "ndcg_cut_5")
    return None if a is None or b is None else np.array([a[t] - b[t] for t in TOPIC_IDS])


def pooled(cells):
    """Per topic, the mean Δ over the cells: (mean, lo, hi, w, t, l, p); None if a cell is missing."""
    deltas = [topic_delta(new, ref) for *_, new, ref in cells]
    if any(d is None for d in deltas):
        return None
    d = np.mean(deltas, axis=0)
    lo, hi = np.percentile(d[RNG.integers(0, len(d), (N_BOOT, len(d)))].mean(1), [2.5, 97.5])
    w, l = int((d > EPS).sum()), int((d < -EPS).sum())
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "w": w, "t": len(d) - w - l, "l": l,
            "p": float(st.wilcoxon(d).pvalue) if w + l else 1.0}


def main():
    results = {cid: [cell(new, ref) for *_, new, ref in cells] for cid, _, _, cells in COMPARISONS}
    pools = {cid: pooled(cells) for cid, _, _, cells in COMPARISONS}
    for fam in dict.fromkeys(f for _, f, _, _ in COMPARISONS):
        ids = [cid for cid, f, _, _ in COMPARISONS if f == fam]
        tested = [c for cid in ids for c in results[cid] if c and not c["same"]]
        for c, p in zip(tested, holm([c["p"] for c in tested])):
            c["holm"] = p
        present = [cid for cid in ids if pools[cid]]
        for cid, p in zip(present, holm([pools[cid]["p"] for cid in present])):
            pools[cid]["holm"] = p
    rows = []
    for cid, fam, what, cells in COMPARISONS:
        cs, pl = [c for c in results[cid] if c], pools[cid]
        gains = sum(c.get("holm", 1) < ALPHA and c["mean"] > 0 for c in cs)
        losses = sum(c.get("holm", 1) < ALPHA and c["mean"] < 0 for c in cs)
        up = sum(c["mean"] > EPS for c in cs)
        if pl is None:
            rows.append([cid, fam, what, f"{len(cs)}/{len(cells)}", None, "—", "—", "—", f"{gains} / {losses}",
                         f"{up}/{len(cs)}"])
            continue
        rows.append([cid, fam, what, f"{len(cs)}/{len(cells)}", pl["mean"], f"[{pl['lo']:+.3f}, {pl['hi']:+.3f}]",
                     f"{pl['w']}/{pl['t']}/{pl['l']}", f"{pl['holm']:.4f}", f"{gains} / {losses}", f"{up}/{len(cs)}"])
    md = ["# The planned comparisons (plan §2)", "",
          "Generated by `src/dspy_experiments/analysis/planned.py`. Fixed configurations W.TOFS.s---2.c, b, e × "
          "T/TD/TDN × fixed columns (plain query, CT), 30 seeds. Δ nDCG@5 over the 45 topics (per topic: mean over "
          f"seeds). **pooled**: per topic, the mean Δ over the comparison's cells; 95% paired-bootstrap CI ({N_BOOT} "
          "resamples), W/T/L topics, Wilcoxon, Holm over the comparisons of the RQ family. **cells**: Holm over every "
          "cell of the RQ family (the plan's rule); gains / losses = Holm-significant cells. W's FL-ev cells (C4, "
          "C6) use the order fix on both sides, as does C7's third first stage; everything else the original "
          "retrieval.", "",
          md_table(["id", "RQ", "comparison", "cells", "pooled Δ", "pooled 95% CI", "W/T/L topics", "p (Holm, family)",
                    "cells sig. gains / losses", "cells up"], rows), ""]
    for cid, _, what, cells in COMPARISONS:
        keys = [(cfg, qt, col) for cfg, qt, col, _, _ in cells]
        md += [f"## {cid}: {what}", "", md_table(DETAIL_HEADER, detail_rows(keys, results[cid])), ""]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {os.path.relpath(OUT, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
