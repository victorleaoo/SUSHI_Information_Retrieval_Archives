"""Step 9b: query and folder text written with the web notes of Step 9a, in the Step 2 shapes.

  --side queries: Core Themes with web notes (signatures.CoreThemesWeb), per topic and formulation ->
                  web/query_expansion/2_core_themes_and_related_concepts/{T,TD,TDN}.json
                  (running_experiments --query-set web: run names end in .QWEB, column CT only)
  --side folders: DescribeFolder with web notes (signatures.DescribeFolderWeb), per folder, with the notes
                  of its label -> web/folder_label_augmentation/2_folder_context/folders.json   (table FW)

The prompts are the hand-written ones of hw/ (Step 2) plus the notes, with the same checks (ok_core_themes,
ok_folder), so the notes are the only difference. An item whose notes were dropped (leakage, web_notes.py)
gets its hand-written text from hw/, marked web_fallback, so every run still covers every topic and folder.
Refuses to start while web_notes.py has an item not searched yet or in error.

Resumes: text already valid, and written from the notes now in the cache, is kept (each record keeps the
created_at of its notes: an item searched again is written again), so an interrupted run continues with the
same command.

Usage (project root), after web_notes.py:
  nohup python3 -m src.dspy_experiments.generation.generate_web --side queries > data/llm_calls_luna/logs/web_queries.out 2>&1 &
  nohup python3 -m src.dspy_experiments.generation.generate_web --side folders > data/llm_calls_luna/logs/web_folder_text.out 2>&1 &
  python3 -m src.dspy_experiments.generation.generate_web --side folders --show      (5 folders: notes, web text, hw; no call)
  python3 -m src.dspy_experiments.generation.generate_web --side queries --show "T18Eval-00001|TD"
"""
import argparse
import copy
import os
import random
from datetime import datetime

import dspy

from src.dspy_experiments import lm as _lm  # noqa: F401  (configures DSPy)
from src.dspy_experiments.common import (CTX, LUNA_ROOT, MODEL_NAME, QUERY_TYPE_FIELDS, build_folder_fields,
                                         build_query_text, folder_desc_path, folder_inputs, load_folders, load_json,
                                         load_topics, log, save_json)
from src.dspy_experiments.generation.generate_folder_side import attempts_summary, checked_store, folder_record
from src.dspy_experiments.generation.generate_query_side import record
from src.dspy_experiments.generation.web_notes import items_of, label_of, notes_path, topic_key
from src.dspy_experiments.signatures import (CoreThemesWeb, DescribeFolderWeb, ok_core_themes, ok_folder,
                                             refined, run_batch)

WEB_ROOT = os.path.join(LUNA_ROOT, "web")
HW_ROOT = os.path.join(LUNA_ROOT, "hw")
CT_DIR = os.path.join("query_expansion", "2_core_themes_and_related_concepts")
PROGRAM = "web_hw"  # the hand-written prompts with web notes
SHOW_ALWAYS = ["B99990106"]  # DEF 19 MILITARY ASSISTANCE, as in generate_d2q


def notes(kind):
    """The web_notes cache, refused while an item is not searched yet or ended in an API error."""
    cache = load_json(notes_path(kind), None)
    if cache is None:
        raise SystemExit(f"No web notes for {kind}: run web_notes --kind {kind} first")
    missing = [i for i in items_of(kind) if i not in cache]
    errors = [k for k, r in cache.items() if r.get("status") == "error"]
    if missing or errors:
        raise SystemExit(f"{kind}: {len(missing)} items not searched yet and {len(errors)} in an API error: "
                         f"run web_notes --kind {kind} again")
    return cache


def hw_file(path):
    data = load_json(path, None)
    if data is None:
        raise SystemExit(f"{path} not found: the hand-written text of Step 2 is the fallback for dropped notes")
    return data


def kept(rec, note):
    """A stored web record, if it was written from these very notes; else {} (to write)."""
    current = bool(rec) and not rec.get("web_fallback") and rec.get("notes_created_at") == note["created_at"]
    return rec if current else {}


def fill(store, ids, module, reward, inputs_of, make_record, threads, repair_rounds, tag):
    for round_ in range(repair_rounds + 1):
        todo = [i for i in ids if not store[i].get("valid")]
        if not todo:
            break
        log(f"[{tag}] round {round_}: {len(todo)} items")
        results = run_batch(module, reward, [inputs_of(i) for i in todo], rollout_start=10 * round_,
                            num_threads=threads)
        for i, (pred, valid) in zip(todo, results):
            store[i] = make_record(i, pred, valid, store[i])


def queries(threads, repair_rounds):
    cache, topics = notes("topics"), load_topics()
    module = refined(CoreThemesWeb, ok_core_themes)
    for qf, fields in QUERY_TYPE_FIELDS.items():
        path = os.path.join(WEB_ROOT, CT_DIR, f"{qf}.json")
        hw = hw_file(os.path.join(HW_ROOT, CT_DIR, f"{qf}.json"))["topics"]
        out = load_json(path, {"query_type": qf, "model": MODEL_NAME, "set": "web",
                               "generated_at": datetime.now().isoformat(), "topics": {}})
        for t in topics:
            out["topics"].setdefault(t["ID"], {"topic_id": t["ID"], "original_query": {f: t.get(f, "") for f in fields},
                                               "query_text": build_query_text(t, fields)})
        note = {t["ID"]: cache[topic_key(t["ID"], qf)] for t in topics}
        ok = [t["ID"] for t in topics if note[t["ID"]]["status"] == "ok"]
        for tid in (t["ID"] for t in topics if t["ID"] not in ok):          # dropped: hand-written text
            out["topics"][tid]["core_themes"] = {**copy.deepcopy(hw[tid]["core_themes"]), "program": "hw",
                                                 "web_fallback": True}
        store = {tid: kept(out["topics"][tid].get("core_themes", {}), note[tid]) for tid in ok}
        fill(store, ok, module, ok_core_themes,
             lambda tid: {"collection_context": CTX, "information_need": out["topics"][tid]["query_text"],
                          "web_notes": note[tid]["notes"]},
             lambda tid, pred, valid, _: {**record("core_themes", pred, valid, PROGRAM), "web_fallback": False,
                                          "notes_created_at": note[tid]["created_at"]},
             threads, repair_rounds, f"queries {qf}")
        for tid in ok:
            out["topics"][tid]["core_themes"] = store[tid]
        save_json(path, out)
        log(f"[queries {qf}] {sum(bool(store[t].get('valid')) for t in ok)}/{len(ok)} valid, "
            f"{len(topics) - len(ok)} with hand-written text (notes dropped) -> {path}")


def folders(threads, repair_rounds, chunk=200):
    cache, all_folders = notes("folders"), load_folders()
    hw = hw_file(folder_desc_path(HW_ROOT))["folders"]
    path = folder_desc_path(WEB_ROOT)
    data = checked_store(path, {"model": MODEL_NAME, "set": "web", "generated_at": datetime.now().isoformat()},
                         "step2")
    label = {fid: label_of(fid, f) for fid, f in all_folders.items()}
    ok = [fid for fid in all_folders if cache[label[fid]]["status"] == "ok"]
    for fid in (f for f in all_folders if f not in ok):                   # dropped: hand-written text
        data["folders"][fid] = {**copy.deepcopy(hw[fid]), "program": "hw", "web_fallback": True,
                                "web_label": label[fid]}
    fields = {fid: build_folder_fields(all_folders[fid]) for fid in ok}
    store = {fid: kept(data["folders"].get(fid, {}), cache[label[fid]]) for fid in ok}
    module = refined(DescribeFolderWeb, ok_folder)
    for start in range(0, len(ok), chunk):                                 # save after every chunk
        ids = ok[start:start + chunk]
        fill(store, ids, module, ok_folder,
             lambda fid: {**folder_inputs(fields[fid]), "web_notes": cache[label[fid]]["notes"]},
             lambda fid, pred, valid, prev: folder_record(
                 fid, fields[fid], pred, valid, PROGRAM, attempts=prev.get("attempts", 0) + 1,
                 extra={"web_fallback": False, "web_label": label[fid],
                        "notes_created_at": cache[label[fid]]["created_at"]}),
             threads, repair_rounds, f"folders {start + 1}-{start + len(ids)} of {len(ok)}")
        data["folders"].update({fid: store[fid] for fid in ids})
        save_json(path, data)
    web = {fid: data["folders"][fid] for fid in ok}
    log(f"[folders] {sum(bool(e.get('valid')) for e in web.values())}/{len(ok)} valid ({attempts_summary(web)}), "
        f"{len(all_folders) - len(ok)} with hand-written text (notes dropped) -> {path}")


# ---------------------------------------------------------------- reading the text (no call)
def text_of(rec):
    p = (rec or {}).get("parsed") or {}
    return p.get("core_themes"), p.get("related_concepts") or []


def print_pair(title, note, web, hw):
    print(f"\n=== {title}")
    if not note:
        state = "(not searched)"
    else:
        state = note.get("notes") or f"(dropped: {note.get('drop_reason')})"
    print(f"notes : {state}")
    for name, rec in (("web", web), ("hw", hw)):
        core, concepts = text_of(rec)
        flag = " [web_fallback]" if name == "web" and (rec or {}).get("web_fallback") else ""
        print(f"{name:<6}: {core}{flag}\n        related: {'; '.join(concepts)}")


def show(side, ids):
    if side == "folders":
        cache, all_folders = load_json(notes_path("folders"), {}), load_folders()
        web = load_json(folder_desc_path(WEB_ROOT), {"folders": {}})["folders"]
        hw = load_json(folder_desc_path(HW_ROOT), {"folders": {}})["folders"]
        rest = sorted(f for f in all_folders if f not in SHOW_ALWAYS)
        for fid in ids or SHOW_ALWAYS + random.Random(0).sample(rest, 4):
            label = label_of(fid, all_folders[fid])
            print_pair(f"{fid} | {label}", cache.get(label, {}), web.get(fid), hw.get(fid))
        return
    cache = load_json(notes_path("topics"), {})
    titles = {t["ID"]: t["TITLE"] for t in load_topics()}
    sets = {(name, qf): load_json(os.path.join(root, CT_DIR, f"{qf}.json"), {"topics": {}})["topics"]
            for name, root in (("web", WEB_ROOT), ("hw", HW_ROOT)) for qf in QUERY_TYPE_FIELDS}
    for item in ids or [topic_key(tid, qf) for tid in list(titles)[:2] for qf in QUERY_TYPE_FIELDS]:
        tid, qf = item.split("|")
        print_pair(f"{item} | {titles.get(tid)}", cache.get(item, {}),
                   *(sets[(name, qf)].get(tid, {}).get("core_themes") for name in ("web", "hw")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--side", required=True, choices=["queries", "folders"])
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--repair-rounds", type=int, default=1)
    ap.add_argument("--show", nargs="*", default=None, metavar="ID",
                    help="print notes, web text and hw text (folder ids, or '<topic id>|<T|TD|TDN>'); no call")
    args = ap.parse_args()
    if args.show is not None:
        show(args.side, args.show)
        return
    with dspy.track_usage() as usage:
        (queries if args.side == "queries" else folders)(args.threads, args.repair_rounds)
    save_json(os.path.join(WEB_ROOT, "usage", f"{args.side}.json"), usage.get_total_tokens())


if __name__ == "__main__":
    main()
