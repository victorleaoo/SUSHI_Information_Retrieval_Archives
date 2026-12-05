"""Step 2 (and Step 6): query-side generation for HyDE-docs, Filing and Core Themes.

Writes, per query type, the JSON shapes run_generator.py reads:
  <out>/query_expansion/1_doc_folder_hip/{T,TD,TDN}.json
  <out>/query_expansion/2_core_themes_and_related_concepts/{T,TD,TDN}.json

Usage (project root):
  nohup python -m src.dspy_experiments.generate_query_side --out hw \
      > data/llm_calls_luna/logs/query_hw.out 2>&1 &
  # one arm again, even where it is valid (2026-12-04: Filing with the 378-code list; usage/query_side_folder_label.json)
  nohup python3 -m src.dspy_experiments.generation.generate_query_side --out hw --arms folder_label --redo \
      --query-types T TD > data/llm_calls_luna/logs/fl378.out 2>&1 &
  # Filing with the Records Classification Handbook entries (query set QHB, handbook.py; 2026-12-05): writes
  # handbook/query_expansion/1_doc_folder_hip/, with hw's HyDE passages copied for the DOCFL column
  nohup python3 -m src.dspy_experiments.generation.generate_query_side --handbook --query-types T TD \
      > data/llm_calls_luna/logs/handbook_fl.out 2>&1 &
"""
import argparse
import json
import os
from datetime import datetime


from src.dspy_experiments import lm as _lm  # noqa: F401  (configures DSPy)
from src.dspy_experiments.common import (CTX, LUNA_ROOT, MODEL_NAME, QUERY_TYPE_FIELDS,
                                         build_query_text, load_json, load_topics, log,
                                         save_json, usage_of)
from src.dspy_experiments.signatures import (CODE_LIST, MEANING, CoreThemes, HypotheticalDocuments,
                                             PredictFiling, PredictFilingHandbook, ok_core_themes, ok_docs,
                                             ok_filing, refined, run_batch)

PRICE_IN, PRICE_OUT = 0.10, 0.50          # $ per 1M tokens, standard tier (no-flex-tier)

ARMS = {
    # name: (signature, reward, extra inputs)
    "documents": (HypotheticalDocuments, ok_docs, {}),
    "folder_label": (PredictFiling, ok_filing, {"code_list": CODE_LIST}),
    "core_themes": (CoreThemes, ok_core_themes, {}),
}


def parsed_fields(arm, pred):
    if pred is None:
        return {}
    if arm == "documents":
        p = list(pred.passages or [])
        return {f"doc_{i}": (p[i - 1] if len(p) >= i else None) for i in (1, 2, 3)}
    if arm == "folder_label":
        codes = list(pred.snc_codes or [])
        return {"snc_codes": codes,
                "label_text": [MEANING[c] for c in codes if c in MEANING],   # catalogue wording
                "subject_terms": list(pred.subject_terms or [])}
    return {"core_themes": pred.core_themes, "related_concepts": list(pred.related_concepts or [])}


def record(arm, pred, valid, program):
    tin, tout = usage_of(pred) if pred is not None else (None, None)
    return {
        "raw_response": json.dumps(dict(pred), ensure_ascii=False) if pred is not None else "",
        "parsed": parsed_fields(arm, pred),
        "valid": valid,
        "program": program,
        "input_tokens": tin,
        "output_tokens": tout,
        "created_at": datetime.now().isoformat(),
    }


def generate(query_type, out_root, program, modules, threads, repair_rounds, arms=None, redo=False,
             copy_docs_from=None):
    """arms: the arms to generate (default every arm); redo: generate them again even where valid;
    copy_docs_from: a set directory whose HyDE passages are copied in (so the set's DOCFL column has them).
    Returns the tokens billed for every prediction made, repair rounds included: (input, output)."""
    billed = [0, 0]
    fields = QUERY_TYPE_FIELDS[query_type]
    topics = load_topics()
    hip_path = os.path.join(out_root, "query_expansion", "1_doc_folder_hip", f"{query_type}.json")
    ct_path = os.path.join(out_root, "query_expansion", "2_core_themes_and_related_concepts", f"{query_type}.json")
    header = {"query_type": query_type, "model": MODEL_NAME, "generated_at": datetime.now().isoformat()}
    hip = load_json(hip_path, {**header, "topics": {}})
    ct = load_json(ct_path, {**header, "topics": {}})

    for t in topics:
        base = {"topic_id": t["ID"], "original_query": {f: t.get(f, "") for f in fields},
                "query_text": build_query_text(t, fields)}
        hip["topics"].setdefault(t["ID"], dict(base))
        ct["topics"].setdefault(t["ID"], dict(base))

    for arm, (signature, reward, extra) in ARMS.items():
        if arms and arm not in arms:
            continue
        store = ct if arm == "core_themes" else hip
        if redo:
            for t in topics:
                store["topics"][t["ID"]].pop(arm, None)
        module = modules[arm] if modules else refined(signature, reward)
        for round_ in range(repair_rounds + 1):
            todo = [t for t in topics if not store["topics"][t["ID"]].get(arm, {}).get("valid")]
            if not todo:
                break
            log(f"[{query_type}] {arm}: round {round_}, {len(todo)} topics")
            inputs = [{"collection_context": CTX,
                       "information_need": store["topics"][t["ID"]]["query_text"], **extra}
                      for t in todo]
            results = run_batch(module, reward, inputs, rollout_start=10 * round_, num_threads=threads)
            for t, (pred, valid) in zip(todo, results):
                store["topics"][t["ID"]][arm] = rec = record(arm, pred, valid, program)
                billed[0] += rec["input_tokens"] or 0
                billed[1] += rec["output_tokens"] or 0
        n_valid = sum(store["topics"][t["ID"]].get(arm, {}).get("valid", False) for t in topics)
        log(f"[{query_type}] {arm}: {n_valid}/{len(topics)} valid")

    if copy_docs_from:
        src = os.path.join(copy_docs_from, "query_expansion", "1_doc_folder_hip", f"{query_type}.json")
        docs = load_json(src, None)["topics"]
        for t in topics:
            rec = docs.get(t["ID"], {}).get("documents")
            if rec:
                hip["topics"][t["ID"]]["documents"] = {**rec, "copied_from": src}
        log(f"[{query_type}] documents: copied from {src}")

    save_json(hip_path, hip)
    if not arms or "core_themes" in arms or os.path.exists(ct_path):
        save_json(ct_path, ct)
    return tuple(billed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hw", help="subfolder of data/llm_calls_luna (hw, opt_all, ...)")
    ap.add_argument("--query-types", nargs="+", default=["T", "TD", "TDN"])
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--repair-rounds", type=int, default=1)
    ap.add_argument("--arms", nargs="+", choices=list(ARMS), default=None, help="default: every arm")
    ap.add_argument("--redo", action="store_true", help="generate the chosen arms again even where valid")
    ap.add_argument("--handbook", action="store_true",
                    help="Filing with the Records Classification Handbook entries (query set QHB): the "
                         "folder_label arm only, into --out handbook, with hw's HyDE passages copied")
    args = ap.parse_args()
    copy_docs_from = None
    if args.handbook:
        from src.dspy_experiments.handbook import code_list
        if args.arms not in (None, ["folder_label"]):
            ap.error("--handbook generates the folder_label arm only")
        if args.out == "hw":
            args.out = "handbook"
        args.arms = ["folder_label"]
        lines = code_list()
        ARMS["folder_label"] = (PredictFilingHandbook, ok_filing, {"code_list": lines})
        copy_docs_from = os.path.join(LUNA_ROOT, "hw")
        log(f"handbook code_list: {len(lines)} lines, {sum(len(l.split()) for l in lines)} words")
    out_root = os.path.join(LUNA_ROOT, args.out)
    # No outer dspy.track_usage(): module.batch gives each thread its own tracker and never merges it back, and
    # with one set DSPy stops recording per-prediction usage (the 2026-12-04 FL run logged {} and 0 tokens).
    # The billed tokens are summed from each prediction instead (cache hits are free).
    usage = {"model": MODEL_NAME, "per_query_type": {}}
    for qt in args.query_types:
        tin, tout = generate(qt, out_root, program=args.out, modules=None, threads=args.threads,
                             repair_rounds=args.repair_rounds, arms=args.arms, redo=args.redo,
                             copy_docs_from=copy_docs_from)
        usage["per_query_type"][qt] = {"input_tokens": tin, "output_tokens": tout}
    usage["input_tokens"] = sum(u["input_tokens"] for u in usage["per_query_type"].values())
    usage["output_tokens"] = sum(u["output_tokens"] for u in usage["per_query_type"].values())
    usage["usd_standard"] = round(usage["input_tokens"] * PRICE_IN / 1e6 + usage["output_tokens"] * PRICE_OUT / 1e6, 4)
    name = "query_side.json" if not args.arms else f"query_side_{'_'.join(args.arms)}.json"
    path = os.path.join(out_root, "usage", name)
    if os.path.exists(path):          # a resumed run adds to what the earlier one billed
        old = load_json(path, {})
        for k in ("input_tokens", "output_tokens"):
            usage[k] += old.get(k, 0) if isinstance(old.get(k), int) else 0
        usage["usd_standard"] = round(usage["input_tokens"] * PRICE_IN / 1e6 + usage["output_tokens"] * PRICE_OUT / 1e6, 4)
    save_json(path, usage)
    log(f"billed: {usage['input_tokens']:,} input, {usage['output_tokens']:,} output tokens = "
        f"${usage['usd_standard']:.2f} at standard prices -> {path}")


if __name__ == "__main__":
    main()