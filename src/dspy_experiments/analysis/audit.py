"""reports/dissertation_plan.md §3, day 2: the folder-text audit.

Each folder text (FL-aug, FW, FL-ev, FL-ev+web; seed 1 for the two grounded ones) is checked against the folder's
classification and up to 10 of its documents (the own-evidence documents of either grounded version first, then a
fixed random draw of the others), with three flags: wrong era or place, unsupported specifics, generic filler (none:
faithful). The verdict takes the first flag set in that order.

  --sheet    24 qrels-relevant folders, 6 per evidence source of FL-ev+web's draw (own / same_snc / similar_snc /
             same_box), each with its reference and its 4 texts -> reports/analysis/day2_audit_sheet.md, for the
             hand labels in reports/analysis/day2_audit_hand.json
  --judge    the same flags by the LLM (signatures.AuditFolderText, reasoning off; the version is never shown) on
             every folder x 4 versions -> data/llm_calls_luna/review/audit_seed1.json (resumes; --dry-run: cost)
  --report   flags per version and evidence source, and the LLM's agreement with the hand labels ->
             reports/analysis/day2_audit.md

Usage (project root):
  python3 -m src.dspy_experiments.analysis.audit --sheet
  python3 -m src.dspy_experiments.analysis.audit --judge --dry-run
  nohup python3 -m src.dspy_experiments.analysis.audit --judge > data/llm_calls_luna/logs/audit.out 2>&1 &
  python3 -m src.dspy_experiments.analysis.audit --report
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict

import numpy as np

from src.dspy_experiments.analysis.topics import QRELS, cut, judged, md_table
from src.dspy_experiments.common import (CTX, LUNA_ROOT, PROJECT_ROOT, build_folder_fields, evidence_path,
                                         folder_desc_path, load_folders, load_json, log, normalize_field, save_json)

SEED = 1                     # a pilot seed: the only kind with FL-ev+web before E3b
N_DOCS = 10
PER_SOURCE = 6
SOURCES = ["own", "same_snc", "similar_snc", "same_box"]
FLAGS = ["wrong_era_or_place", "unsupported_specifics", "generic_filler"]
VERDICTS = {"wrong_era_or_place": "wrong era/place", "unsupported_specifics": "unsupported specifics",
            "generic_filler": "generic filler", None: "faithful"}
VERSIONS = {"FL-aug": folder_desc_path(os.path.join(LUNA_ROOT, "hw")),
            "FW": folder_desc_path(os.path.join(LUNA_ROOT, "web")),
            "FL-ev": evidence_path(os.path.join(LUNA_ROOT, "hw"), SEED),
            "FL-ev+web": evidence_path(os.path.join(LUNA_ROOT, "web"), SEED)}
OUT = os.path.join(PROJECT_ROOT, "reports", "analysis")
SHEET = os.path.join(OUT, "day2_audit_sheet.md")
HAND = os.path.join(OUT, "day2_audit_hand.json")
LLM = os.path.join(LUNA_ROOT, "review", f"audit_seed{SEED}.json")
PRICE_IN, PRICE_OUT = 0.10, 0.50


def load_versions():
    return {v: load_json(p, {})["folders"] for v, p in VERSIONS.items()}


def text_of(rec):
    p = (rec or {}).get("parsed") or {}
    concepts = ", ".join(p.get("related_concepts") or [])
    return f"{p.get('core_themes') or ''}\nRelated concepts: {concepts}" if concepts else p.get("core_themes") or ""


def load_items():
    with open(os.path.join(PROJECT_ROOT, "data", "items_metadata", "itemsV1.2.json"), encoding="utf-8") as f:
        items = json.load(f)
    by_folder = defaultdict(list)
    for docno, it in items.items():
        by_folder[it["Sushi Folder"]].append(docno.removesuffix(".pdf"))
    return {k.removesuffix(".pdf"): v for k, v in items.items()}, by_folder


def doc_line(it):
    parts = [normalize_field(it.get("title")), cut(normalize_field(it.get("summary")), 300)]
    return " - ".join(p for p in parts if p)


def reference(fid, folder, items, by_folder, versions):
    """The judge's inputs for one folder, without the text."""
    f = build_folder_fields(folder)
    docs = sorted(by_folder[fid])
    first = [d for v in ("FL-ev", "FL-ev+web") if versions[v][fid].get("evidence_source") == "own"
             for d in versions[v][fid].get("evidence_docnos") or []]
    rest = [d for d in docs if d not in first]
    random.Random(fid).shuffle(rest)
    shown = list(dict.fromkeys(first))[:N_DOCS]
    shown += rest[:N_DOCS - len(shown)]
    dates = sorted(d for d in (normalize_field(items[x].get("date")) for x in docs) if d)
    return {"collection_context": CTX, "folder_label": f["folder_label"] or fid,
            "meaning": f["parent_expanded_snc"] or "None", "scope_note": f["scope_note"] or "None",
            "dates": f"folder {f['start_date'] or 'None'} to {f['end_date'] or 'None'}; its {len(docs)} documents "
                     f"{dates[0] if dates else 'undated'} to {dates[-1] if dates else 'undated'}",
            "documents": [doc_line(items[d]) for d in shown]}


def pick_folders(versions):
    """PER_SOURCE qrels-relevant folders per FL-ev+web evidence source, one topic each where possible."""
    rel = judged(QRELS)
    topics_of = defaultdict(set)
    for tid, folders in rel.items():
        for fid, r in folders.items():
            if r > 0:
                topics_of[fid].add(tid)
    rng = random.Random(0)
    out = []
    for source in SOURCES:
        pool = sorted(f for f in topics_of if versions["FL-ev+web"][f].get("evidence_source") == source)
        rng.shuffle(pool)
        used, chosen = set(), []
        for fid in pool:
            if len(chosen) < PER_SOURCE and not topics_of[fid] & used:
                chosen.append(fid)
                used |= topics_of[fid]
        out += [(source, fid, sorted(topics_of[fid])) for fid in chosen]
    return out


def sheet():
    versions, folders = load_versions(), load_folders()
    items, by_folder = load_items()
    lines = ["# Day 2: folder-text audit sheet", "",
             f"Generated by `src/dspy_experiments/analysis/audit.py --sheet`. {PER_SOURCE} qrels-relevant folders per "
             f"evidence source of FL-ev+web (seed {SEED}); each with its reference (classification and up to {N_DOCS} "
             "of its documents) and its 4 texts. Hand labels: `day2_audit_hand.json`.", ""]
    template = {}
    for source, fid, tids in pick_folders(versions):
        ref = reference(fid, folders[fid], items, by_folder, versions)
        lines += [f"## {fid} ({source}; relevant for {', '.join(t[-5:] for t in tids)})", "",
                  f"**{ref['folder_label']}** | {ref['meaning']} | scope: {cut(ref['scope_note'], 200)} | {ref['dates']}",
                  "", "Documents:", ""] + [f"- {d}" for d in ref["documents"]] + [""]
        for v in VERSIONS:
            r = versions[v][fid]
            src = f" (evidence: {r.get('evidence_source')})" if "evidence_source" in r else ""
            lines += [f"**{v}**{src}: {text_of(r)}", ""]
        template[fid] = {v: {"flags": [], "note": ""} for v in VERSIONS}
    with open(SHEET, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    if not os.path.exists(HAND):
        save_json(HAND, template)
    print(f"wrote {os.path.relpath(SHEET, PROJECT_ROOT)} ({len(template)} folders)")


def judge(dry_run, threads):
    import dspy
    from src.dspy_experiments import lm as _lm  # noqa: F401  (configures DSPy)
    from src.dspy_experiments.generation.generate_folder_grounded import billed
    from src.dspy_experiments.signatures import AuditFolderText, run_batch
    versions, folders = load_versions(), load_folders()
    items, by_folder = load_items()
    store = load_json(LLM, {"model": "gpt-6-luna", "seed": SEED, "labels": {}, "usage": {}})
    todo = [(fid, v) for fid in sorted(folders) for v in VERSIONS
            if f"{fid}|{v}" not in store["labels"] and text_of(versions[v].get(fid))]
    refs = {fid: reference(fid, folders[fid], items, by_folder, versions) for fid in {f for f, _ in todo}}
    inputs = [{**refs[fid], "text": text_of(versions[v][fid])} for fid, v in todo]
    if dry_run:
        fmt = dspy.JSONAdapter().format(AuditFolderText, demos=[], inputs=inputs[0]) if inputs else []
        per = np.mean([sum(len(m["content"]) for m in dspy.JSONAdapter().format(AuditFolderText, demos=[], inputs=x))
                       for x in inputs[::max(len(inputs) // 200, 1)]]) / 4 if fmt else 0
        cost = len(inputs) * (per * PRICE_IN + 80 * PRICE_OUT) / 1e6
        print(f"{len(inputs)} calls to make, about {per:,.0f} input tokens each: about ${cost:.2f}")
        return
    reward = lambda x, p: float(all(isinstance(getattr(p, k, None), bool) for k in FLAGS))  # noqa: E731
    module = dspy.Predict(AuditFolderText)
    chunk = 500
    for i in range(0, len(todo), chunk):
        results = run_batch(module, reward, inputs[i:i + chunk], num_threads=threads)
        for (fid, v), (pred, valid) in zip(todo[i:i + chunk], results):
            if not valid:
                continue
            store["labels"][f"{fid}|{v}"] = {"flags": [k for k in FLAGS if getattr(pred, k)], "note": pred.note}
            u = billed(pred)
            for k, n in u.items():
                store["usage"][k] = store["usage"].get(k, 0) + n
        save_json(LLM, store)
        log(f"audit: {len(store['labels'])} labels saved; billed {store['usage']}")


def verdict(flags):
    return VERDICTS[next((k for k in FLAGS if k in flags), None)]


def kappa(a, b):
    a, b = list(a), list(b)
    cats = sorted(set(a) | set(b), key=str)
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def report():
    versions = load_versions()
    llm = load_json(LLM, {}).get("labels", {})
    hand = load_json(HAND, {})
    lines = ["# Day 2: folder-text audit", "",
             f"Generated by `src/dspy_experiments/analysis/audit.py --report`. Seed {SEED} for FL-ev and FL-ev+web. "
             "Flags by the LLM judge (`signatures.AuditFolderText`, reasoning off, version not shown) on every "
             "folder; verdict = first flag set of wrong era/place, unsupported specifics, generic filler.", ""]
    rows = []
    for v in VERSIONS:
        labs = [llm[k]["flags"] for k in llm if k.endswith(f"|{v}")]
        if not labs:
            continue
        verd = Counter(verdict(f) for f in labs)
        rows.append([v, len(labs)] + [float(np.mean([k in f for f in labs])) for k in FLAGS]
                    + [verd[x] / len(labs) for x in VERDICTS.values()])
    lines += ["## Flags per version (LLM, all folders)", "",
              md_table(["version", "texts"] + [f"flag: {VERDICTS[k]}" for k in FLAGS]
                       + [f"verdict: {x}" for x in VERDICTS.values()], rows), ""]
    for v in ("FL-ev", "FL-ev+web"):
        rows = []
        for source in SOURCES:
            labs = [llm[f"{fid}|{v}"]["flags"] for fid, r in versions[v].items()
                    if r.get("evidence_source") == source and f"{fid}|{v}" in llm]
            if labs:
                rows.append([source, len(labs)] + [float(np.mean([k in f for f in labs])) for k in FLAGS])
        lines += [f"### {v} by its evidence source", "",
                  md_table(["evidence", "texts"] + [VERDICTS[k] for k in FLAGS], rows), ""]
    pairs = [(fid, v) for fid in hand for v in hand[fid] if f"{fid}|{v}" in llm and hand[fid][v].get("done")]
    if pairs:
        h = [hand[f][v]["flags"] for f, v in pairs]
        m = [llm[f"{f}|{v}"]["flags"] for f, v in pairs]
        rows = [[VERDICTS[k], float(np.mean([k in x for x in h])), float(np.mean([k in x for x in m])),
                 float(np.mean([(k in x) == (k in y) for x, y in zip(h, m)])),
                 kappa([k in x for x in h], [k in y for y in m])] for k in FLAGS]
        rows.append(["verdict", None, None, float(np.mean([verdict(x) == verdict(y) for x, y in zip(h, m)])),
                     kappa([verdict(x) for x in h], [verdict(y) for y in m])])
        lines += [f"## Agreement with the hand labels ({len(pairs)} texts)", "",
                  md_table(["flag", "hand share", "LLM share", "agreement", "Cohen's κ"], rows), "",
                  "Hand labels per version:", ""]
        rows = []
        for v in VERSIONS:
            hv = [hand[f][v]["flags"] for f in hand if hand[f].get(v, {}).get("done")]
            if hv:
                verd = Counter(verdict(x) for x in hv)
                rows.append([v, len(hv)] + [verd[x] for x in VERDICTS.values()])
        lines += [md_table(["version", "texts"] + list(VERDICTS.values()), rows), ""]
        dis = [(f, v) for (f, v), x, y in zip(pairs, h, m) if verdict(x) != verdict(y)]
        lines += ["Disagreements (hand → LLM):", ""] + [
            f"- {f} {v}: {verdict(hand[f][v]['flags'])} → {verdict(llm[f'{f}|{v}']['flags'])}; LLM: "
            f"{cut(llm[f'{f}|{v}']['note'], 160)}" for f, v in dis] + [""]
    path = os.path.join(OUT, "day2_audit.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {os.path.relpath(path, PROJECT_ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()
    if args.sheet:
        sheet()
    if args.judge:
        judge(args.dry_run, args.threads)
    if args.report:
        report()


if __name__ == "__main__":
    main()
