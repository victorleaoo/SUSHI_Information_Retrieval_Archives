"""Step 8: Doc2Query folder labels from the catalogue fields only (no documents, no evidence).

One call per folder writes 3-5 facets, 10 keywords and N search topics (short subject headings,
not questions) covering every facet (signatures.Doc2QueryFolder, adapted from Doc2Query++). Four
folder sets come out of it, in the folders.json shape running_experiments.py reads
(common.folder_desc_path); the search topics, joined by "; ", are the core_themes of every set, and
the extras, in this order, its related_concepts:
  d2q/    ... the search topics only                       (running_experiments table FDQ)
  d2q_k/  ... the search topics and the keywords           (FDQK)
  d2q_f/  ... the search topics and the facets             (FDQF)
  d2q_kf/ ... the search topics, the keywords, the facets  (FDQKF)
d2q/raw.json keeps everything the model wrote (facets, keywords, search topics, the facet of each topic).
N is chosen so the search topics alone are as long, on average, as the hand-written folder text in hw/
(core themes + related concepts): N = mean hw words / 7, kept within 6-25.

Resumes: folders already valid in raw.json are kept, so an interrupted run continues with the same
command; raw.json is never resumed with another N. An invalid folder keeps an empty text and is
indexed with its plain label.

Usage (project root):
  python -m src.dspy_experiments.generation.generate_d2q --dry-run          (N and the lengths, no call)
  python -m src.dspy_experiments.generation.generate_d2q --preview 3        (3 folders printed, nothing saved)
  nohup python -m src.dspy_experiments.generation.generate_d2q > data/llm_calls_luna/logs/d2q.out 2>&1 &
  python -m src.dspy_experiments.generation.generate_d2q --show             (5 folders against hw/, no call)
"""
import argparse
import json
import os
import random
import statistics
from datetime import datetime

import dspy

from src.dspy_experiments import lm as _lm  # noqa: F401  (configures DSPy)
from src.dspy_experiments.common import (LUNA_ROOT, MODEL_NAME, build_folder_fields, folder_desc_path,
                                         folder_inputs, load_folders, load_json, log, save_json, usage_of)
from src.dspy_experiments.signatures import d2q_signature, ok_d2q, refined, run_batch

HW_PATH = folder_desc_path(os.path.join(LUNA_ROOT, "hw"))
RAW_PATH = os.path.join(LUNA_ROOT, "d2q", "raw.json")  # everything the model wrote
# folder set -> the lists appended to the search topics, in order (its program is "<set>_hw")
SETS = {"d2q": (), "d2q_k": ("keywords",), "d2q_f": ("facets",), "d2q_kf": ("keywords", "facets")}
D2Q_FIELDS = ("facets", "keywords", "search_topics", "topic_facets")
WORDS_PER_TOPIC = 7  # about the middle of the 3-10 words the signature asks for
SHOW_ALWAYS = ["B99990106"]  # DEF 19 MILITARY ASSISTANCE


def words(text):
    return len((text or "").split())


def indexed_words(parsed):
    """Words of a folder's text as run_generator.build_folder_label_augmentation_text joins it."""
    return words(parsed.get("core_themes")) + words(", ".join(parsed.get("related_concepts") or []))


def hw_length():
    """Mean words of the hand-written folder text (core themes + related concepts), as indexed."""
    data = load_json(HW_PATH, None)
    if data is None:
        raise SystemExit(f"{HW_PATH} not found: Step 2 (generate_folder_side --out hw) must have run")
    return statistics.mean(indexed_words(e["parsed"]) for e in data["folders"].values() if e.get("valid"))


def choose_n(mean_hw):
    return max(6, min(25, round(mean_hw / WORDS_PER_TOPIC)))


def d2q_fields(pred):
    return {k: list(getattr(pred, k, None) or []) for k in D2Q_FIELDS}


def d2q_record(folder_id, fields, pred, valid, attempts):
    tin, tout = usage_of(pred) if pred is not None else (None, None)
    return {"folder_id": folder_id, "fields": fields,
            "raw_response": json.dumps(dict(pred), ensure_ascii=False) if pred is not None else "",
            "d2q": d2q_fields(pred) if pred is not None else {},
            "valid": valid, "attempts": attempts, "input_tokens": tin, "output_tokens": tout,
            "created_at": datetime.now().isoformat()}


def as_folder_text(entry, name):
    """Copy of a raw.json entry whose 'parsed' holds what folder set `name` indexes: the search topics as
    core_themes, its extras (SETS) as related_concepts; run_generator joins the two as for experiment 3."""
    d = entry.get("d2q") or {}
    out = {k: v for k, v in entry.items() if k != "d2q"}
    out["parsed"] = {"core_themes": "; ".join(d.get("search_topics") or []) or None,
                     "related_concepts": [x for field in SETS[name] for x in d.get(field) or []]}
    out["program"] = f"{name}_hw"
    return out


def write_sets(data):
    for name in SETS:
        save_json(folder_desc_path(os.path.join(LUNA_ROOT, name)),
                  {**{k: v for k, v in data.items() if k != "folders"},
                   "folders": {fid: as_folder_text(e, name) for fid, e in data["folders"].items()}})


def log_lengths(data, mean_hw):
    valid = [e for e in data["folders"].values() if e["valid"]]
    if not valid:
        return
    for name in SETS:
        mean = statistics.mean(indexed_words(as_folder_text(e, name)["parsed"]) for e in valid)
        log(f"{name}: mean {mean:.0f} words per folder (hw: {mean_hw:.0f})")


def generate(n_topics, mean_hw, threads, repair_rounds, chunk=200):
    data = load_json(RAW_PATH, {"model": MODEL_NAME, "n_topics": n_topics, "hw_mean_words": round(mean_hw, 1),
                                "generated_at": datetime.now().isoformat(), "folders": {}})
    if data.get("n_topics") != n_topics:  # also refuses a raw.json of the first (requests) version
        raise SystemExit(f"{RAW_PATH} was generated with N={data.get('n_topics', data.get('n_queries'))} "
                         f"{'search topics' if 'n_topics' in data else 'requests (first version)'}; move "
                         f"data/llm_calls_luna/d2q*/ away to regenerate")
    folders = load_folders()
    reward = ok_d2q(n_topics)
    module = refined(d2q_signature(n_topics), reward)
    for round_ in range(repair_rounds + 1):
        todo = [fid for fid in folders if not data["folders"].get(fid, {}).get("valid")]
        if not todo:
            break
        log(f"round {round_}: {len(todo)} folders to (re)generate")
        for start in range(0, len(todo), chunk):  # save after every chunk
            ids = todo[start:start + chunk]
            fields = {fid: build_folder_fields(folders[fid]) for fid in ids}
            results = run_batch(module, reward, [folder_inputs(fields[fid]) for fid in ids],
                                rollout_start=10 * round_, num_threads=threads)
            for fid, (pred, valid) in zip(ids, results):
                attempts = data["folders"].get(fid, {}).get("attempts", 0) + 1
                data["folders"][fid] = d2q_record(fid, fields[fid], pred, valid, attempts)
            save_json(RAW_PATH, data)
            write_sets(data)
            log(f"  saved {start + len(ids)}/{len(todo)}")
    n_valid = sum(e["valid"] for e in data["folders"].values())
    log(f"{n_valid}/{len(folders)} folders valid ({100 * n_valid / len(folders):.1f}%) -> {RAW_PATH}")
    log_lengths(data, mean_hw)


def print_d2q(fid, d, hw=None):
    print(f"\n=== {fid}")
    print(f"facets  : {d.get('facets')}")
    print(f"keywords: {d.get('keywords')}")
    for t, f in zip(d.get("search_topics") or [], d.get("topic_facets") or []):
        print(f"  [{f}] {t}")
    if hw is not None:
        print(f"hw      : {hw['parsed']['core_themes']}")


def preview(n_topics, ids, threads):
    """Generates `ids` and prints them; saves nothing. The calls are in DSPy's disk cache, so the full
    run reuses them as long as the signature is unchanged."""
    folders = load_folders()
    reward = ok_d2q(n_topics)
    fields = [build_folder_fields(folders[fid]) for fid in ids]
    results = run_batch(refined(d2q_signature(n_topics), reward), reward, [folder_inputs(f) for f in fields],
                        num_threads=threads)
    for fid, f, (pred, valid) in zip(ids, fields, results):
        print_d2q(f"{fid} | {f['folder_label']} | valid {valid}", d2q_fields(pred) if pred is not None else {})


def default_ids(n):
    folders = sorted(load_folders())
    rest = [fid for fid in folders if fid not in SHOW_ALWAYS]
    return SHOW_ALWAYS + random.Random(0).sample(rest, max(0, n - len(SHOW_ALWAYS)))


def show(ids):
    """8.5: the generated folders side by side with the hand-written description."""
    raw = load_json(RAW_PATH, None)
    if raw is None:
        raise SystemExit(f"{RAW_PATH} not found: generate first")
    hw = load_json(HW_PATH, {"folders": {}})["folders"]
    labels = load_folders()
    for fid in ids:
        entry = raw["folders"].get(fid)
        if entry is None:
            print(f"\n=== {fid}: not generated")
            continue
        print_d2q(f"{fid} | {labels[fid]['label']} | valid {entry['valid']}", entry["d2q"], hw.get(fid))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-topics", type=int, default=None, help="default: matched to the length of hw/")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--repair-rounds", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="print the hw/ length and N, no call")
    ap.add_argument("--preview", type=int, default=None, metavar="K",
                    help="generate K folders (DEF 19 first) and print them; nothing is saved")
    ap.add_argument("--show", nargs="*", default=None, metavar="FOLDER_ID",
                    help="print generated folders next to hw/ (default: DEF 19 + 4 fixed others), no call")
    args = ap.parse_args()
    if args.show is not None:
        show(args.show or default_ids(5))
        return
    mean_hw = hw_length()
    n = args.n_topics or choose_n(mean_hw)
    log(f"hw/ folder text: mean {mean_hw:.0f} words -> N = {n} search topics of about {WORDS_PER_TOPIC} words "
        f"(~{n * WORDS_PER_TOPIC} words)")
    if args.dry_run:
        return
    if args.preview:
        preview(n, default_ids(args.preview), args.threads)
        return
    with dspy.track_usage() as usage:
        generate(n, mean_hw, args.threads, args.repair_rounds)
    save_json(os.path.join(LUNA_ROOT, "d2q", "usage", "d2q.json"), usage.get_total_tokens())


if __name__ == "__main__":
    main()
