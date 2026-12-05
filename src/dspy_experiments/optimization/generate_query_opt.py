"""Step 6: query-side text from the optimized programs, in the same JSON shapes as Step 2.

  opt_cv : each topic's text comes from the program trained on the OTHER fold
           (program A -> fold B topics, program B -> fold A topics): the out-of-sample set
  opt_all: every topic's text comes from the program optimized on all 45 topics (in-sample)

Writes, like generate_query_side.py does for hw:
  data/llm_calls_luna/<target>/query_expansion/1_doc_folder_hip/{T,TD,TDN}.json
  data/llm_calls_luna/<target>/query_expansion/2_core_themes_and_related_concepts/{T,TD,TDN}.json
  data/llm_calls_luna/<target>/usage/query_side.json
Every entry's `program` field names the program that wrote it (docs_A, filing_ALL, ...); the audit
at the end checks it against folds.json.

Each program's predictor carries only the optimized instruction; it is wrapped in refined() and
retried as in Step 2, but by default (--checks structural) an output only has to be usable: parsed,
no empty field, codes from the list. The Step 2 checks (--checks step2) also hold the hand-written
prompts' length limits, which GEPA changed: core_themes_A writes ~38-word themes with ~8 concepts,
so it fails ok_core_themes on every output, and Refine would then either push it back to the
hand-written length or leave the topic invalid (the plain query). Valid entries are kept on a
rerun, so an interrupted run resumes with the same command; a set is never resumed with other checks.

Usage (project root):
  nohup python -m src.dspy_experiments.optimization.generate_query_opt --target opt_cv \
      > data/llm_calls_luna/logs/query_opt_cv.out 2>&1 &
  nohup python -m src.dspy_experiments.optimization.generate_query_opt --target opt_all \
      > data/llm_calls_luna/logs/query_opt_all.out 2>&1 &
  python -m src.dspy_experiments.optimization.generate_query_opt --target opt_cv --audit-only
"""
import argparse
import os
from datetime import datetime

import dspy

from src.dspy_experiments import lm as _lm  # noqa: F401  (configures DSPy)
from src.dspy_experiments.common import (CTX, LUNA_ROOT, MODEL_NAME, QUERY_TYPE_FIELDS,
                                         build_query_text, load_json, load_topics, log, save_json)
from src.dspy_experiments.generation.generate_query_side import record
from src.dspy_experiments.optimization.query_programs import load_program, the_predictor
from src.dspy_experiments.signatures import (CODE_LIST, MEANING, ok_core_themes, ok_docs, ok_filing, refined,
                                             run_batch)


# Structural checks: what retrieval needs from an output, whatever its length.
def has_docs(args, pred):
    return float(any((x or "").strip() for x in (pred.passages or [])))


def has_filing(args, pred):
    codes = pred.snc_codes or []
    return float(bool(codes) and all(c in MEANING for c in codes) and bool(pred.subject_terms))


def has_core_themes(args, pred):
    return float(bool((pred.core_themes or "").strip()) and bool(pred.related_concepts))


# optimization arm -> (its name in the Step 2 JSON, Refine reward per --checks, extra inputs)
ARMS = {"docs": ("documents", {"structural": has_docs, "step2": ok_docs}, {}),
        "filing": ("folder_label", {"structural": has_filing, "step2": ok_filing}, {"code_list": CODE_LIST}),
        "core_themes": ("core_themes", {"structural": has_core_themes, "step2": ok_core_themes}, {})}
SUBDIRS = {"hip": "1_doc_folder_hip", "ct": "2_core_themes_and_related_concepts"}


def assignments(target, splits, topic_ids):
    """[(program split, topics it writes for)]: the fold rule, fixed before any result."""
    if target == "opt_cv":
        return [("A", splits["A"]["apply_to"]), ("B", splits["B"]["apply_to"])]
    return [("ALL", topic_ids)]


def expected_split(target, splits, topic_ids):
    """topic -> the split whose program must have written its text."""
    if target == "opt_cv":
        return {**{t: "A" for t in splits["A"]["apply_to"]}, **{t: "B" for t in splits["B"]["apply_to"]}}
    return {t: "ALL" for t in topic_ids}


def paths(target, qf):
    root = os.path.join(LUNA_ROOT, target, "query_expansion")
    return {k: os.path.join(root, sub, f"{qf}.json") for k, sub in SUBDIRS.items()}


def generate(target, query_types, threads, repair_rounds, checks):
    splits = load_json(os.path.join(LUNA_ROOT, "folds.json"), None)["splits"]
    topics = load_topics()
    topic_ids = [t["ID"] for t in topics]
    for qf in query_types:
        fields = QUERY_TYPE_FIELDS[qf]
        files = paths(target, qf)
        header = {"query_type": qf, "model": MODEL_NAME, "set": target, "checks": checks,
                  "generated_at": datetime.now().isoformat()}
        stores = {k: load_json(p, {**header, "topics": {}}) for k, p in files.items()}
        for k, store in stores.items():
            if store.get("checks", "step2") != checks:  # its `valid` flags were set by the other checks
                raise SystemExit(f"{files[k]} was generated with --checks {store.get('checks', 'step2')}; "
                                 f"delete data/llm_calls_luna/{target}/ to regenerate with --checks {checks}")
        for t in topics:
            base = {"topic_id": t["ID"], "original_query": {f: t.get(f, "") for f in fields},
                    "query_text": build_query_text(t, fields)}
            for store in stores.values():
                store["topics"].setdefault(t["ID"], dict(base))

        for arm, (name, rewards, extra) in ARMS.items():
            reward = rewards[checks]
            key = "ct" if arm == "core_themes" else "hip"
            store = stores[key]["topics"]
            for split, ids in assignments(target, splits, topic_ids):
                program = f"{arm}_{split}"
                module = refined(the_predictor(load_program(arm, split)), reward)  # optimized instruction + Refine
                for round_ in range(repair_rounds + 1):
                    todo = [t for t in ids if not store[t].get(name, {}).get("valid")]
                    if not todo:
                        break
                    log(f"[{target} {qf}] {program}: {len(todo)} topics, round {round_}")
                    inputs = [{"collection_context": CTX, "information_need": store[t]["query_text"], **extra}
                              for t in todo]
                    results = run_batch(module, reward, inputs, rollout_start=10 * round_, num_threads=threads)
                    for t, (pred, valid) in zip(todo, results):
                        store[t][name] = record(name, pred, valid, program)
                n_valid = sum(store[t].get(name, {}).get("valid", False) for t in ids)
                log(f"[{target} {qf}] {program}: {n_valid}/{len(ids)} valid")
                save_json(files[key], stores[key])  # after every program, so a crash loses little


def audit(target):
    """Every topic, formulation and arm must have an entry written by the right program.
    Returns True when nothing is wrong; invalid entries are counted but are not an error."""
    splits = load_json(os.path.join(LUNA_ROOT, "folds.json"), None)["splits"]
    topic_ids = [t["ID"] for t in load_topics()]
    expected = expected_split(target, splits, topic_ids)
    wrong, missing, invalid = [], [], []
    for qf in QUERY_TYPE_FIELDS:
        files = paths(target, qf)
        data = {k: load_json(p, {"topics": {}})["topics"] for k, p in files.items()}
        for arm, (name, _, _) in ARMS.items():
            topics = data["ct" if arm == "core_themes" else "hip"]
            for t in topic_ids:
                entry = topics.get(t, {}).get(name)
                if entry is None:
                    missing.append((qf, t, name))
                elif entry["program"] != f"{arm}_{expected[t]}":
                    wrong.append((qf, t, name, entry["program"]))
                elif not entry.get("valid"):
                    invalid.append((qf, t, name))
    log(f"Audit {target}: {'OK' if not wrong and not missing else 'FAILED'} | "
        f"{len(wrong)} entries from the wrong program {wrong[:5]} | {len(missing)} missing {missing[:5]} | "
        f"{len(invalid)} invalid (retrieval uses the plain query for them) {invalid[:5]}")
    return not wrong and not missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=["opt_cv", "opt_all"])
    ap.add_argument("--query-types", nargs="+", default=list(QUERY_TYPE_FIELDS), choices=list(QUERY_TYPE_FIELDS))
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--repair-rounds", type=int, default=1)
    ap.add_argument("--checks", default="structural", choices=["structural", "step2"],
                    help="when an output counts as valid: usable (default) or Step 2's format and length limits")
    ap.add_argument("--audit-only", action="store_true", help="check the files already written; no LLM calls")
    args = ap.parse_args()
    if not args.audit_only:
        with dspy.track_usage() as usage:
            generate(args.target, args.query_types, args.threads, args.repair_rounds, args.checks)
        save_json(os.path.join(LUNA_ROOT, args.target, "usage", "query_side.json"), usage.get_total_tokens())
    raise SystemExit(0 if audit(args.target) else 1)


if __name__ == "__main__":
    main()
