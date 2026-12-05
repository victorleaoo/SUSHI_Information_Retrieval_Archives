"""reports/dissertation_plan.md §3, day 2: cost against benefit, per LLM step.

Tokens are measured where the step recorded them (web notes, U5 FL-ev on the 24 seeds E2b regenerated, K5 FL-ev,
FL-ev+web, the reranks, the audit). The other steps' files hold no usage (their input_tokens are 0), so their tokens
are estimated: the real prompt of each call (DSPy's JSONAdapter on the step's signature and inputs, 4 characters per
token, on a sample of the calls) times the calls made (Refine's attempts included), and the real answers' length for
the output. The same estimate on the measured FL-ev+web seeds gives the calibration ratio in the header. GEPA's
optimization counts its metric calls at the size of one task call with the chosen instruction, plus the reflection
model's tokens.
$ at standard prices ($0.10 / $0.50 per million input / output tokens; $10 per 1,000 web searches).

Benefit: Δ nDCG@5 of the step over its reference, mean over the fixed configurations it has (W.TOFS.s---2.c,
-.----.-.b, -.----.-.e) and T/TD/TDN, on the fixed columns.

Writes reports/analysis/day2_costs.md.

Usage (project root): python3 -m src.dspy_experiments.analysis.costs
"""
import glob
import json
import os
import random

import numpy as np

from src.dspy_experiments.analysis.topics import B, E, FIX_ORDER as ORDER, MAIN, OUT, RR, W, md_table
from src.dspy_experiments.build_luna_tables import QT_TAGS
from src.dspy_experiments.common import (CTX, LUNA_ROOT, PROJECT_ROOT, build_folder_fields, evidence_path,
                                         folder_inputs, load_folders, load_json, normalize_field)
from src.dspy_experiments.compare_query_sets import topic_means

PRICE_IN, PRICE_OUT, PRICE_SEARCH = 0.10, 0.50, 0.01
SAMPLE = 120
PROGRAMS = os.path.join(LUNA_ROOT, "programs")
GEPA_ARMS = {"docs": "documents", "filing": "folder_label", "core_themes": "core_themes"}  # program arm -> record field


def dollars(tin, tout, searches=0):
    return (tin * PRICE_IN + tout * PRICE_OUT) / 1e6 + searches * PRICE_SEARCH


class Estimator:
    def __init__(self):
        import dspy
        from src.dspy_experiments import lm as _lm  # noqa: F401  (configures DSPy; no call is made)
        from src.dspy_experiments.generation.generate_web import notes
        from src.dspy_experiments.generation.web_notes import label_of
        self.adapter = dspy.JSONAdapter()
        self.folders = load_folders()
        with open(os.path.join(PROJECT_ROOT, "data", "items_metadata", "itemsV1.2.json"), encoding="utf-8") as f:
            self.items = {k.removesuffix(".pdf"): v for k, v in json.load(f).items()}
        cache = notes("folders")
        self.notes = {fid: cache[label_of(fid, f)]["notes"] for fid, f in self.folders.items()
                      if cache.get(label_of(fid, f), {}).get("status") == "ok"}
        self.topic_notes = notes("topics")
        self.rng = random.Random(0)

    def prompt(self, sig, x):
        return sum(len(m["content"]) for m in self.adapter.format(sig, demos=[], inputs=x)) / 4

    def doc(self, d):
        it = self.items[d]
        return " - ".join(p for p in (normalize_field(it.get("title")), normalize_field(it.get("summary"))) if p)

    def folder_x(self, fid, rec=None, web=False):
        x = folder_inputs(build_folder_fields(self.folders[fid]))
        if rec and rec.get("evidence_source") not in (None, "none"):
            x.update(evidence_kind=rec["evidence_source"], evidence=[self.doc(d) for d in rec["evidence_docnos"]])
        if web:
            x["web_notes"] = self.notes.get(fid, "")
        return x

    def folder_set(self, recs, sig_plain, sig_ev=None, web=False):
        """(calls, input tokens, output tokens) of one folder-text set."""
        ids = sorted(recs)
        calls = sum(int(recs[f].get("attempts") or 1) for f in ids)
        sample = self.rng.sample(ids, min(SAMPLE, len(ids)))
        ins = [self.prompt(sig_ev if sig_ev and recs[f].get("evidence_source") not in (None, "none") else sig_plain,
                           self.folder_x(f, recs[f], web)) for f in sample]
        out = sum(len(recs[f].get("raw_response") or "") / 4 * int(recs[f].get("attempts") or 1) for f in ids)
        return calls, float(np.mean(ins)) * calls, out

    def query_set(self, root, sigs, web=False):
        """(calls, input, output) over T/TD/TDN of a query-expansion set; sigs: {record field: signature}."""
        from src.dspy_experiments.signatures import CODE_LIST
        calls = tin = tout = 0
        for path in glob.glob(os.path.join(LUNA_ROOT, root, "query_expansion", "*", "*.json")):
            topics = load_json(path, {}).get("topics", {})
            for tid, r in topics.items():
                for field, sig in sigs.items():
                    a = r.get(field)
                    if not isinstance(a, dict):
                        continue
                    x = {"collection_context": CTX, "information_need": r["query_text"]}
                    if field == "folder_label":
                        x["code_list"] = CODE_LIST
                    if web:
                        x["web_notes"] = (self.topic_notes.get(f"{tid}|{os.path.basename(path)[:-5]}") or {}).get("notes", "")
                    calls += 1
                    tin += self.prompt(sig, x)
                    tout += len(a.get("raw_response") or "") / 4
        return calls, tin, tout


def benefit(pairs):
    """Mean Δ nDCG@5 over the (new tail, ref tail, root new, root ref[, sample new, sample ref]) pairs and T/TD/TDN
    (samples: U5 unless given); None if any is missing."""
    ds = []
    for new, ref, rn, rf, *samples in pairs:
        sn, sr = samples or ("U5", "U5")
        for tag in QT_TAGS.values():
            a, _ = topic_means(os.path.join(rn, f"{sn}.{tag}.{new}"), "ndcg_cut_5")
            b, _ = topic_means(os.path.join(rf, f"{sr}.{tag}.{ref}"), "ndcg_cut_5")
            if a is None or b is None:
                return None
            ds.append(np.mean(list(a.values())) - np.mean(list(b.values())))
    return float(np.mean(ds))


def rerank_usage():
    calls = tin = tout = 0
    for path in glob.glob(os.path.join(LUNA_ROOT, "rerank", "**", "*.json"), recursive=True):  # order/: plan stages
        for a in load_json(path, {}).values():
            calls += 1
            tin += a.get("in") or 0
            tout += a.get("out") or 0
    return calls, tin, tout


def gepa_usage(est, sigs):
    """(task calls, input, output, reflection in, reflection out, minutes) over the query and folder programs."""
    from src.dspy_experiments.signatures import CODE_LIST, DescribeFolder
    q = [0, 0.0, 0.0, 0, 0, 0.0]
    f = [0, 0.0, 0.0, 0, 0, 0.0]
    for path in glob.glob(os.path.join(PROGRAMS, "*_report.json")):
        name = os.path.basename(path)[:-len("_report.json")]
        if "pilot" in name or "800" in name:
            continue
        r = load_json(path, {})
        tok = next(iter((r.get("tokens") or {}).values()), {})
        arm = name.split("_")[0] if not name.startswith("core_themes") else "core_themes"
        text = open(os.path.join(PROGRAMS, f"{name}.txt"), encoding="utf-8").read()
        if arm == "folder":
            sig = DescribeFolder.with_instructions(text)
            sample = est.rng.sample(sorted(est.folders), 40)
            per = np.mean([est.prompt(sig, est.folder_x(fid)) for fid in sample])
            n = int(r["n_candidates"]) * len(est.folders)
            acc, out_per = f, 330
        else:
            sig = sigs[GEPA_ARMS[arm]].with_instructions(text)
            x = {"collection_context": CTX, "information_need": "Brazilian policy on a sample subject, 1963-1973"}
            if arm == "filing":
                x["code_list"] = CODE_LIST
            per, n, acc, out_per = est.prompt(sig, x), int(r["metric_calls"]), q, 200
        acc[0] += n
        acc[1] += per * n
        acc[2] += out_per * n
        acc[3] += tok.get("prompt_tokens", 0)
        acc[4] += tok.get("completion_tokens", 0)
        acc[5] += float(r.get("minutes") or 0)
    return q, f


def main():
    from src.dspy_experiments.signatures import (CoreThemes, CoreThemesWeb, DescribeFolder, DescribeFolderWeb,
                                                 DescribeFolderWithEvidenceWeb, HypotheticalDocuments, PredictFiling,
                                                 d2q_signature)
    est = Estimator()
    load = lambda root: load_json(os.path.join(LUNA_ROOT, root, "folder_label_augmentation", "2_folder_context",  # noqa: E731
                                               "folders.json"), {}).get("folders", {})
    rows = []

    def add(step, calls, tin, tout, how, gain, searches=0, minutes=None):
        rows.append([step, f"{int(calls):,}", f"{tin / 1e6:.1f}", f"{tout / 1e6:.2f}", f"{dollars(tin, tout, searches):.2f}",
                     minutes, gain if gain is None else f"{gain:+.3f}", how])

    # calibration: the estimate against the measured FL-ev+web seeds
    measured = load_json(os.path.join(LUNA_ROOT, "web", "usage", "grounded.json"), {}).get("per_seed", {})
    ratios = []
    for s in ("1", "42"):
        recs = load_json(evidence_path(os.path.join(LUNA_ROOT, "web"), int(s)), {}).get("folders", {})
        if recs and s in measured:
            _, tin, _ = est.folder_set(recs, DescribeFolderWeb, DescribeFolderWithEvidenceWeb, web=True)
            ratios.append(measured[s]["input_tokens"] / tin)
    cal = float(np.mean(ratios)) if ratios else 1.0

    qsigs = {"documents": HypotheticalDocuments, "folder_label": PredictFiling, "core_themes": CoreThemes}
    c, tin, tout = est.query_set("hw", qsigs)
    add("Query aug (DOC, FL, CT), hand-written", c, tin * cal, tout, "estimated",
        benefit([(f"{cfg}.PLAIN.CT", f"{cfg}.PLAIN.BASE", MAIN, MAIN) for cfg in (W, B, E)]))
    c, tin, tout = est.folder_set(load("hw"), DescribeFolder)
    add("FL-aug", c, tin * cal, tout, "estimated",
        benefit([(f"{cfg}.FLAUG.BASE", f"{cfg}.PLAIN.BASE", MAIN, MAIN) for cfg in (W, B, E)]))
    seeds = sorted(glob.glob(os.path.dirname(evidence_path(os.path.join(LUNA_ROOT, "hw"), 1)) + "/seed_*.json"))
    measured = load_json(os.path.join(LUNA_ROOT, "hw", "usage", "grounded.json"), {}).get("per_seed", {})
    k = len(seeds) / len(measured)  # E2b measured the 24 seeds it regenerated; the other 6 are scaled from them
    add(f"FL-ev, U5 ({len(seeds)} seeds)", len(seeds) * len(est.folders),
        sum(u["input_tokens"] for u in measured.values()) * k, sum(u["output_tokens"] for u in measured.values()) * k,
        f"measured on {len(measured)} seeds, scaled to {len(seeds)}",
        benefit([(f"{cfg}.FLEV.BASE", f"{cfg}.FLAUG.BASE", MAIN, MAIN) for cfg in (B, E)]))
    u = load_json(os.path.join(LUNA_ROOT, "hw", "usage", "grounded_uneven.json"), {}).get("total", {})
    add("FL-ev, K5 (30 seeds)", 30 * len(est.folders), u.get("input_tokens", 0), u.get("output_tokens", 0),
        "measured (calls: one per folder and seed)",
        benefit([(f"{cfg}.FLEV.BASE", f"{cfg}.FLAUG.BASE", MAIN, MAIN, "K5", "U5") for cfg in (B, E)]))
    q, f = gepa_usage(est, qsigs)
    add("GEPA query (9 programs) + their text", q[0], q[1] * cal + q[3], q[2] + q[4], "estimated (metric calls) + "
        "measured reflection", benefit([(f"{cfg}.FLAUG.CT.QCV", f"{cfg}.FLAUG.CT", MAIN, MAIN) for cfg in (W, B, E)]),
        minutes=f"{q[5]:.0f}")
    add("GEPA folder (3 programs) + their text", f[0] + 2 * len(est.folders), f[1] * cal + f[3], f[2] + f[4],
        "estimated (candidates × folders) + measured reflection",
        benefit([(f"{cfg}.FLOPTCV.BASE", f"{cfg}.FLAUG.BASE", MAIN, MAIN) for cfg in (W, B, E)]), minutes=f"{f[5]:.0f}")
    raw = load_json(os.path.join(LUNA_ROOT, "d2q", "raw.json"), {})
    c, tin, tout = est.folder_set(raw.get("folders", {}), d2q_signature(int(raw.get("n_topics") or 25)))
    add("Doc2Query (one call, 4 sets)", c, tin * cal, tout, "estimated",
        benefit([(f"{cfg}.FDQ.BASE", f"{cfg}.FLAUG.BASE", MAIN, MAIN) for cfg in (W, B, E)]))
    nf = load_json(os.path.join(LUNA_ROOT, "web", "usage", "notes_folders.json"), {})
    nt = load_json(os.path.join(LUNA_ROOT, "web", "usage", "notes_topics.json"), {})
    tin = nf["tokens"]["input"] + nt["tokens"]["input"]
    tout = sum(n["tokens"][k] for n in (nf, nt) for k in ("output", "reasoning"))
    add("Web notes (1,068 labels + 135 topic-qt)", nf["items"] + nt["items"], tin, tout, "measured, with search fees",
        None, searches=nf["searches"] + nt["searches"])
    c, tin, tout = est.folder_set(load("web"), DescribeFolderWeb, web=True)
    add("FW (FL-aug prompt + notes)", c, tin * cal, tout, "estimated",
        benefit([(f"{cfg}.FW.BASE", f"{cfg}.FLAUG.BASE", MAIN, MAIN) for cfg in (W, B, E)]))
    c, tin, tout = est.query_set("web", {"core_themes": CoreThemesWeb}, web=True)
    add("Web query CT", c, tin * cal, tout, "estimated",
        benefit([(f"{cfg}.FW.CT.QWEB", f"{cfg}.FW.CT", MAIN, MAIN) for cfg in (W, B, E)]))
    for sample, name, (b_root, w_root) in (("U5", "grounded", (MAIN, ORDER)), ("K5", "grounded_uneven", (MAIN, None))):
        g = load_json(os.path.join(LUNA_ROOT, "web", "usage", f"{name}.json"), {})
        n = len(g.get("per_seed", {}))
        pairs = [(f"{cfg}.FWEV.{col}", f"{cfg}.FLEV.{col}", b_root, b_root, sample, sample)
                 for cfg in (B, E) for col in ("BASE", "CT")]
        pairs += [(f"{W}.FWEV.{col}", f"{W}.FLEV.{col}", w_root, w_root) for col in ("BASE", "CT")] if w_root else []
        add(f"FL-ev+web, {sample} ({n} seeds)", n * len(est.folders), g.get("total", {}).get("input_tokens", 0),
            g.get("total", {}).get("output_tokens", 0), "measured", benefit(pairs), minutes=f"~{11 * n}")
    c, tin, tout = rerank_usage()
    add("Rerank, reasoning off (7 picks + plan stage 3)", c, tin, tout, "measured",
        benefit([(f"{W}.FW.BASE.RRN", f"{W}.FW.BASE", RR, MAIN), (f"{B}.FW.CT.RRN", f"{B}.FW.CT", RR, MAIN),
                 (f"{E}.FLEV.BASE.RRN", f"{E}.FLEV.BASE", RR, MAIN)]))
    a = load_json(os.path.join(LUNA_ROOT, "review", "audit_seed1.json"), {})
    add("Folder-text audit (day 2)", len(a.get("labels", {})), a.get("usage", {}).get("input_tokens", 0),
        a.get("usage", {}).get("output_tokens", 0), "measured", None)
    total = sum(float(r[4]) for r in rows)
    md = ["# Day 2: cost against benefit", "",
          "Generated by `src/dspy_experiments/analysis/costs.py`. Tokens in millions; $ at standard prices. "
          f"Estimated steps are scaled by the calibration ratio {cal:.2f} (measured / estimated input tokens on "
          "FL-ev+web seeds 1 and 42); their output tokens are the answers' length. Δ nDCG@5: over the step's "
          "reference, mean over the fixed configurations it has and T/TD/TDN: Query aug = PLAIN CT − PLAIN; "
          "FL-aug − PLAIN; FL-ev − FL-aug (b, e); K5 FL-ev − U5 FL-aug (b, e); GEPA query = FL-aug CT, CV − "
          "hand-written; GEPA folder = FLOPTCV − FL-aug; D2Q − FL-aug; FW − FL-aug; web CT − CT on FW; rerank = "
          "W RR FW, b RR FW+CT, e RR FL-ev against their first stages; FL-ev+web − FL-ev (C6: b, e × {BASE, CT}, "
          "and W with the order fix for U5; b, e for K5).", "",
          md_table(["step", "calls", "input M", "output M", "$", "minutes", "Δ nDCG@5", "tokens"], rows), "",
          f"Total: ${total:.2f}.", ""]
    path = os.path.join(OUT, "day2_costs.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"wrote {os.path.relpath(path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
