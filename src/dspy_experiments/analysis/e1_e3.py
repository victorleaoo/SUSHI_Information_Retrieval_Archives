"""reports/dissertation_plan.md E1-E3: the retrieval fixes (C9), FL-ev on W (C4, E2), FL-ev+web (C6, E3) and the
own-only FL-ev diagnostic (reanalysis_e2b.md §7).

Every comparison is Δ nDCG@5 over the 45 topics (per topic: mean over seeds), with a paired-bootstrap 95% CI, W/T/L,
Wilcoxon and Holm within the family named in its section. A family passes by the plan's spend rule (§2): mean Δ ≥
+0.01 over its cells and no Holm-significant loss. Cells whose two runs give the same ranking on every topic (a fix
that cannot reach that ranker) count in the mean but are not tested.

Reads all_runs_luna_untuned/ (original retrieval) and all_runs_luna_fix/<fixes>/ (running_experiments --fixes). Writes
reports/analysis/e1_e3.md.

Usage (project root): python3 -m src.dspy_experiments.analysis.e1_e3
"""
import os

import numpy as np

from src.dspy_experiments.analysis.topics import md_table, qrels
from src.dspy_experiments.build_luna_tables import QT_TAGS, TOPIC_IDS
from src.dspy_experiments.common import PROJECT_ROOT
from src.dspy_experiments.stats import EPS, holm, paired, topic_means

MAIN = os.path.join(PROJECT_ROOT, "all_runs_luna_untuned")
FIX = os.path.join(PROJECT_ROOT, "all_runs_luna_fix")
OUT = os.path.join(PROJECT_ROOT, "reports", "analysis", "e1_e3.md")
ALL = "clean+order+qlen"
FIX_SETS = ["order", "qlen", "clean", ALL]
FIX_NAMES = {"order": "order", "qlen": "qlen", "clean": "clean", ALL: "all three"}
W, B, C, E = "W.TOFS.s---2.c", "-.----.-.b", "-.----.-.c", "-.----.-.e"
FIXED = [W, B, E]  # the plan's fixed configurations
SINGLE = ["B.TOFS.-.-", "E.TOFS.-.-", "C.TOFS.-.-", "W.TOFS.-.-", "W.TOFS.-.c", W, B, C, E]
PILOT = [1, 42, 100, 300, 333]
GAIN, ALPHA, N_BOOT = 0.01, 0.05, 10000
RNG = np.random.default_rng(0)


def run_dir(root, qt, config, tail, sample="U5"):
    return os.path.join(root, f"{sample}.{QT_TAGS[qt]}.{config}.{tail}")


def fix_root(fixes):
    return os.path.join(FIX, fixes)


def r20(path, rel, seeds=None):
    """Mean over topics of the mean over seeds of R@20, from the run's top-20 files; None if none."""
    runs = os.path.join(path, "runs")
    if not os.path.isdir(runs):
        return None
    names = ["AllFolderLabel.tsv"] if os.path.exists(os.path.join(path, "AllFolderLabel_TopicsFolderMetrics.json")) \
        else [f for f in os.listdir(runs) if seeds is None or f in {f"Random{s}.tsv" for s in seeds}]
    per_topic = {t: [] for t in TOPIC_IDS}
    for name in names:
        top = {t: set() for t in TOPIC_IDS}
        with open(os.path.join(runs, name), encoding="utf-8") as f:
            for line in f:
                tid, fid, *_ = line.split("\t")
                top[tid].add(fid)
        for t in TOPIC_IDS:
            per_topic[t].append(len(top[t] & set(rel[t])) / len(rel[t]))
    return float(np.mean([np.mean(v) for v in per_topic.values()])) if names else None


def cell(new_dir, ref_dir, seeds=None):
    """new - ref over the topics: {new, ref, mean, lo, hi, w, t, l, p, same, n}; None if a run is missing or
    incomplete (a seed count other than the seed list's, or 1 for a seed-independent run)."""
    a, na = topic_means(new_dir, "ndcg_cut_5", seeds)
    b, nb = topic_means(ref_dir, "ndcg_cut_5", seeds)
    if a is None or b is None:
        return None
    if any(n not in (1, len(seeds)) for n in (na, nb)) if seeds else (na != nb and 1 not in (na, nb)):
        return None  # a run still being written: comparing it on part of its seeds would mislead
    d = np.array([a[t] - b[t] for t in TOPIC_IDS])
    mean, w, t, l, p = paired(a, b)
    lo, hi = np.percentile(d[RNG.integers(0, len(d), (N_BOOT, len(d)))].mean(1), [2.5, 97.5])
    return {"new": float(np.mean(list(a.values()))), "ref": float(np.mean(list(b.values()))), "mean": mean,
            "lo": float(lo), "hi": float(hi), "w": w, "t": t, "l": l, "p": p, "same": bool(np.all(np.abs(d) < EPS)),
            "n": (na, nb)}


def family(cells):
    """Holm over the tested cells (in place); (mean Δ over all cells, tested, sig. gains, sig. losses, passes)."""
    present = [c for c in cells if c]
    tested = [c for c in present if not c["same"]]
    for c, p in zip(tested, holm([c["p"] for c in tested])):
        c["holm"] = p
    mean = float(np.mean([c["mean"] for c in present])) if present else None
    gains = sum(c["holm"] < ALPHA and c["mean"] > 0 for c in tested)
    losses = sum(c["holm"] < ALPHA and c["mean"] < 0 for c in tested)
    ok = mean is not None and len(present) == len(cells) and mean >= GAIN and not losses
    return mean, len(tested), gains, losses, ok


def mark(c):
    """Δ with ▲ / ▼ for a Holm-significant gain / loss, = for an identical ranking, — for a missing run."""
    if c is None:
        return "—"
    if c["same"]:
        return "="
    sig = "▲" if c.get("holm", 1) < ALPHA and c["mean"] > 0 else "▼" if c.get("holm", 1) < ALPHA else ""
    return f"{c['mean']:+.3f}{sig}"


def detail_rows(keys, cells):
    return [[*k, c["ref"], c["new"], f"{c['mean']:+.3f}", f"[{c['lo']:+.3f}, {c['hi']:+.3f}]",
             f"{c['w']}/{c['t']}/{c['l']}", "=" if c["same"] else f"{c['holm']:.3f}"]
            for k, c in zip(keys, cells) if c]


def summary_row(name, cells):
    mean, tested, gains, losses, ok = family(cells)
    return [name, len([c for c in cells if c]), tested, mean, gains, losses, "pass" if ok else "fail"]


SUMMARY_HEADER = ["family", "cells", "tested", "mean Δ", "sig. gains", "sig. losses", "spend rule"]
DETAIL_HEADER = ["config", "qt", "column", "ref", "new", "Δ", "95% CI", "W/T/L", "p (Holm)"]


def c9(md):
    """Each fix alone and all three, on PLAIN, fixed configurations x qt x {BASE, CT}."""
    keys = [(cfg, qt, col) for cfg in FIXED for col in ("BASE", "CT") for qt in QT_TAGS]
    cells = {fx: [cell(run_dir(fix_root(fx), qt, cfg, f"PLAIN.{col}"), run_dir(MAIN, qt, cfg, f"PLAIN.{col}"))
                  for cfg, qt, col in keys] for fx in FIX_SETS}
    md += ["## C9: the fixes on the Baseline (E1)", "",
           "PLAIN (plain catalogue label), fixed configurations × T/TD/TDN × {BASE, CT}: 18 cells per fix, "
           "fixed vs original retrieval, 30 seeds. Holm within each fix's cells. order = title, label, summary "
           "before OCR in the TOFS text; qlen = ColBERT reads up to 256 query tokens (32 before); clean = BM25 "
           "turns punctuation into a space (it was deleted).", "",
           md_table(SUMMARY_HEADER, [summary_row(FIX_NAMES[fx], cells[fx]) for fx in FIX_SETS]), "",
           "Δ per cell (▲ / ▼ Holm-significant gain / loss; = identical ranking):", "",
           md_table(["config", "column", "qt", "original"] + [FIX_NAMES[fx] for fx in FIX_SETS],
                    [[cfg, col, qt, cells[ALL][i]["ref"] if cells[ALL][i] else None]
                     + [mark(cells[fx][i]) for fx in FIX_SETS] for i, (cfg, qt, col) in enumerate(keys)]), "",
           "All three fixes together, per cell:", "",
           md_table(DETAIL_HEADER, detail_rows(keys, cells[ALL])), ""]


def mechanism(md):
    """Which ranker each fix moves: every config on PLAIN, mean over qt (no tests)."""
    rel = qrels()
    rows = []
    for cfg in SINGLE:
        for col in ("BASE", "CT"):
            ref = [topic_means(run_dir(MAIN, qt, cfg, f"PLAIN.{col}"), "ndcg_cut_5")[0] for qt in QT_TAGS]
            if any(r is None for r in ref):
                continue
            ref_mean = float(np.mean([np.mean(list(r.values())) for r in ref]))
            row = [cfg, col, ref_mean]
            for fx in FIX_SETS:
                new = [topic_means(run_dir(fix_root(fx), qt, cfg, f"PLAIN.{col}"), "ndcg_cut_5")[0] for qt in QT_TAGS]
                row.append(None if any(n is None for n in new) else
                           f"{float(np.mean([np.mean(list(n.values())) for n in new])) - ref_mean:+.3f}")
            r_ref = np.mean([r20(run_dir(MAIN, qt, cfg, f"PLAIN.{col}"), rel) for qt in QT_TAGS])
            r_all = np.mean([r20(run_dir(fix_root(ALL), qt, cfg, f"PLAIN.{col}"), rel) for qt in QT_TAGS])
            rows.append(row + [float(r_ref), f"{r_all - r_ref:+.3f}"])
    md += ["### Which ranker each fix moves (exploratory)", "",
           "PLAIN, mean over T/TD/TDN of the mean nDCG@5 over topics; Δ = fixed − original. R@20 from the top-20 "
           "files.", "",
           md_table(["config", "column", "original"] + [f"Δ {FIX_NAMES[fx]}" for fx in FIX_SETS]
                    + ["R@20 original", "ΔR@20 all three"], rows), ""]


STEPS = [("PLAIN", "BASE"), ("PLAIN", "CT"), ("FLAUG", "BASE"), ("FLAUG", "CT"), ("FW", "BASE"), ("FW", "CT"),
         ("FLEV", "BASE"), ("FLEV", "CT")]


def llm_tables(md):
    """The fixes under the LLM folder text: every fixed config's step, original vs order vs all three."""
    rel = qrels()
    rows = []
    for cfg in [W, B, C, E]:
        for table, col in STEPS:
            def mean_over_qt(root):
                vals = [topic_means(run_dir(root, qt, cfg, f"{table}.{col}"), "ndcg_cut_5")[0] for qt in QT_TAGS]
                return None if any(v is None for v in vals) else float(np.mean([np.mean(list(v.values())) for v in vals]))
            ref, order, every = mean_over_qt(MAIN), mean_over_qt(fix_root("order")), mean_over_qt(fix_root(ALL))
            if ref is None and order is None and every is None:
                continue
            delta = lambda x: None if x is None or ref is None else f"{x - ref:+.3f}"  # noqa: E731
            rr = None
            if cfg == W:
                rr = [np.mean([r20(run_dir(root, qt, cfg, f"{table}.{col}"), rel) or np.nan for qt in QT_TAGS])
                      for root in (MAIN, fix_root(ALL))]
                rr = f"{rr[0]:.3f} → {rr[1]:.3f}" if not np.isnan(rr[1]) else None
            rows.append([cfg, f"{table}.{col}", ref, order, delta(order), every, delta(every), rr])
    md += ["## The fixes under the LLM folder text", "",
           "Mean over T/TD/TDN; — = not run (W FLEV is new: E2 gives FL-ev doc-side rows only with fixes). "
           "R@20 (W only) = the first-stage recall the reranker gets.", "",
           md_table(["config", "step", "original", "order", "Δ order", "all three", "Δ all three", "W R@20 orig → all"],
                    rows), ""]
    keys = [(cfg, qt, col) for cfg in FIXED for col in ("BASE", "CT") for qt in QT_TAGS]
    summary = []
    for table in ("FLAUG", "FW", "FLEV"):
        for fx in ("order", ALL):
            cells = [cell(run_dir(fix_root(fx), qt, cfg, f"{table}.{col}"), run_dir(MAIN, qt, cfg, f"{table}.{col}"))
                     for cfg, qt, col in keys if not (table == "FLEV" and cfg == W)]
            if all(c is None for c in cells):
                continue
            summary.append(summary_row(f"{table}, {FIX_NAMES[fx]}", cells))
    md += ["The spend rule on each LLM table (fixed configurations × qt × {BASE, CT}, fixed vs original; FLEV "
           "without W, which has no original):", "", md_table(SUMMARY_HEADER, summary), ""]


def c4_w(md):
    """E2: FL-ev vs FL-aug (and vs FW) on W, under each fix setting that has W FLEV."""
    keys = [(W, qt, col) for col in ("BASE", "CT") for qt in QT_TAGS]
    md += ["## C4 on W.TOFS.s---2.c: FL-ev vs FL-aug (E2)", "",
           "FL-ev's doc-side rows: each seed's sampled documents carry that seed's evidence descriptions, the "
           "hybrid that seed's ALLFL ColBERT FL-ev. Same retrieval on both sides of each comparison; Holm within "
           "each family (6 cells).", "",
           "FL-ev is grounded in the searched draw on every seed (E2b regenerated the 24 seed files that were "
           "grounded in another draw; `day2_findings.md` §0). Before E2b, W FL-ev saw two draws' worth of evidence "
           "and FL-ev − FL-aug (order) read +0.016: that pass was the leak.", ""]
    summary, details = [], []
    for fx in ("order", ALL):
        for ref_table, name in (("FLAUG", "FL-aug"), ("FW", "FW")):
            cells = [cell(run_dir(fix_root(fx), qt, cfg, f"FLEV.{col}"), run_dir(fix_root(fx), qt, cfg, f"{ref_table}.{col}"))
                     for cfg, qt, col in keys]
            if all(c is None for c in cells):
                continue  # FW under the order fix alone: data/llm_calls_luna/logs/e2_fw_order.sh
            summary.append(summary_row(f"FL-ev − {name}, {FIX_NAMES[fx]}", cells))
            details += [[f"{name}, {FIX_NAMES[fx]}", *r] for r in detail_rows(keys, cells)]
    # against the storyline's best W first stage (original retrieval, FW plain query): exploratory
    cells = [cell(run_dir(fix_root(fx), qt, W, "FLEV.BASE"), run_dir(MAIN, qt, W, "FW.BASE"))
             for fx in ("order", ALL) for qt in QT_TAGS]
    summary.append(summary_row("FL-ev (fixed) − FW BASE original (exploratory)", cells))
    md += [md_table(SUMMARY_HEADER, summary), "", md_table(["vs", *DETAIL_HEADER], details), ""]


def c6(md, seeds):
    """FL-ev+web (FWEV) vs FL-ev: E3 pilot on PILOT, E3b on all 30 seeds (seeds None: a cell waits until both runs
    have the same seed count). ALLFL from all_runs_luna_untuned, W from the fix dirs."""
    md += [f"## C6: FL-ev+web vs FL-ev, {'5 seeds (E3 pilot)' if seeds else '30 seeds (E3b)'}", "",
           (f"Seeds {seeds}, both sides restricted to them." if seeds else "All 30 seeds.")
           + " b / e: original retrieval (all_runs_luna_untuned); W: with the fixes, the only W FL-ev rows there are. Holm "
           "within each family. Both sides are grounded in the same searched draw per seed (after E2b).", ""]
    summary, details = [], []
    for name, root, cfgs in (("b, e (original)", MAIN, [B, E]), ("W, order", fix_root("order"), [W]),
                             ("W, all three", fix_root(ALL), [W]), ("b, e, all three", fix_root(ALL), [B, E])):
        keys = [(cfg, qt, col) for cfg in cfgs for col in ("BASE", "CT") for qt in QT_TAGS]
        cells = [cell(run_dir(root, qt, cfg, f"FWEV.{col}"), run_dir(root, qt, cfg, f"FLEV.{col}"), seeds)
                 for cfg, qt, col in keys]
        if all(c is None for c in cells):
            summary.append([name, 0, 0, None, 0, 0, "not run yet"])
            continue
        summary.append(summary_row(name, cells))
        details += [[name, *r] for r in detail_rows(keys, cells)]
    keys = [(cfg, qt, "CT.QWEB") for cfg in (B, E) for qt in QT_TAGS]
    cells = [cell(run_dir(MAIN, qt, cfg, "FWEV.CT.QWEB"), run_dir(MAIN, qt, cfg, "FLEV.CT.QWEB"), seeds)
             for cfg, qt, _ in keys]
    if any(cells):
        summary.append(summary_row("b, e web CT (exploratory)", cells))
        details += [["b, e web CT", *r] for r in detail_rows(keys, cells)]
    # the plan's rule over the whole pilot family (fixed configurations x qt x fixed columns): b, e original + W with
    # the order fix, the retrieval E2 gave W FL-ev in (fresh cells: family() writes each cell's Holm p)
    whole = [cell(run_dir(root, qt, cfg, f"FWEV.{col}"), run_dir(root, qt, cfg, f"FLEV.{col}"), seeds)
             for root, cfgs in ((MAIN, [B, E]), (fix_root("order"), [W]))
             for cfg in cfgs for col in ("BASE", "CT") for qt in QT_TAGS]
    name = "**plan family**: b, e original + W order (18 cells)"
    summary.insert(0, summary_row(name, whole) if any(whole) else [name, 0, 0, None, 0, 0, "not run yet"])
    md += [md_table(SUMMARY_HEADER, summary), "", md_table(["family", *DETAIL_HEADER], details), ""]


def c6_k5(md, seeds):
    """E3c: FL-ev+web vs FL-ev, both grounded in the uneven sample (K5); ALLFL rows only (b, e), hw queries."""
    keys = [(cfg, qt, col) for cfg in (B, E) for col in ("BASE", "CT") for qt in QT_TAGS]
    cells = [cell(run_dir(MAIN, qt, cfg, f"FWEV.{col}", "K5"), run_dir(MAIN, qt, cfg, f"FLEV.{col}", "K5"), seeds)
             for cfg, qt, col in keys]
    md += [f"## C6 on the uneven sample (K5): FL-ev+web vs FL-ev, {'5 seeds (E3c pilot)' if seeds else '30 seeds (E3c b)'}",
           "", (f"Seeds {seeds}." if seeds else "All 30 seeds.") + " Both grounded in the same ECF_UNEVEN draw; "
           "b, e × T/TD/TDN × {BASE, CT} (12 cells), Holm within the family.", ""]
    name = "**plan family**: b, e (12 cells)"
    if not any(cells):
        md += [md_table(SUMMARY_HEADER, [[name, 0, 0, None, 0, 0, "not run yet"]]), ""]
        return
    md += [md_table(SUMMARY_HEADER, [summary_row(name, cells)]), "", md_table(DETAIL_HEADER, detail_rows(keys, cells)), ""]


def own_only(md):
    """reanalysis_e2b.md §7 suggestion 6: FL-ev only where its evidence is the folder's own, FL-aug elsewhere
    (FLEVOWN), against FL-ev and FL-aug. Prediction fixed before the run (generation/own_only.py): own-only ≥ FL-ev
    on W (order fix), and within ±0.01 of FL-ev on b and e."""
    md += ["## Own-only FL-ev (FLEVOWN; $0 diagnostic)", "",
           "FL-ev's description where its evidence is the folder's own sampled documents, FL-aug's elsewhere "
           "(`generation/own_only.py`). b, e: original retrieval; W: order fix with the doc side, as W FL-ev. Holm "
           "within each family. **Prediction** (fixed before the run): own-only − FL-ev ≥ 0 on W, and within "
           "±0.01 on b, e.", ""]
    rows, details = [], []
    for name, root, cfgs, ref, check in (
            ("own-only − FL-ev, W (order)", fix_root("order"), [W], "FLEV", lambda m: m >= 0),
            ("own-only − FL-ev, b, e", MAIN, [B, E], "FLEV", lambda m: abs(m) <= GAIN),
            ("own-only − FL-aug, W (order)", fix_root("order"), [W], "FLAUG", None),
            ("own-only − FL-aug, b, e", MAIN, [B, E], "FLAUG", None)):
        keys = [(cfg, qt, col) for cfg in cfgs for col in ("BASE", "CT") for qt in QT_TAGS]
        cells = [cell(run_dir(root, qt, cfg, f"FLEVOWN.{col}"), run_dir(root, qt, cfg, f"{ref}.{col}"))
                 for cfg, qt, col in keys]
        if not any(cells):
            rows.append([name, 0, 0, None, 0, 0, "not run yet"])
            continue
        mean, tested, gains, losses, _ = family(cells)
        verdict = "—" if check is None or mean is None else "holds" if check(mean) else "fails"
        rows.append([name, len([c for c in cells if c]), tested, mean, gains, losses, verdict])
        details += [[name, *r] for r in detail_rows(keys, cells)]
    md += [md_table(["family", "cells", "tested", "mean Δ", "sig. gains", "sig. losses", "prediction"], rows), "",
           md_table(["family", *DETAIL_HEADER], details), ""]


def main():
    md = ["# E1–E3: retrieval fixes, FL-ev on W, FL-ev+web, own-only FL-ev", "",
          "Generated by `src/dspy_experiments/analysis/e1_e3.py`. Δ nDCG@5 over the 45 topics (per topic: mean "
          f"over seeds); 95% paired-bootstrap CI ({N_BOOT} resamples); W/T/L; Wilcoxon, Holm within the family. "
          f"Spend rule: mean Δ ≥ +{GAIN} over the family's cells and no Holm-significant loss.", ""]
    c9(md)
    mechanism(md)
    llm_tables(md)
    c4_w(md)
    c6(md, PILOT)
    c6(md, None)
    c6_k5(md, PILOT)
    c6_k5(md, None)
    own_only(md)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {os.path.relpath(OUT, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
