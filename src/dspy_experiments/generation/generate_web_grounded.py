"""reports/dissertation_plan.md E3: FL-ev's grounded descriptions written with the web notes of Step 9a.

FL-ev's prompt and evidence rule (generate_folder_grounded) plus the notes of the folder's label and FW's
paragraph on using them (signatures.DescribeFolderWithEvidenceWeb), so per seed the notes are the only
difference from hw/'s seed file. The notes are the per-label ones FW used: no new search.

When web_notes.py searches a label again (2026-12-04: NARA, Brown and UEM blocked, reports/leak_fix.md), every
seed's description of that label's folders is stale (its notes_created_at is not the notes' created_at): it is
removed and written again, and every other description is kept. A label whose notes were dropped gives its
folders hw/'s FL-ev description of the same seed, marked web_fallback, as generate_web does for FW.
--dry-run counts the stale descriptions and the fallbacks per seed, and writes nothing.

Writes web/folder_label_augmentation_with_evidence/2_folder_context/seed_{seed}.json (running_experiments
table FWEV) and web/usage/grounded.json. --sampling uneven grounds them in the frozen uneven sample instead (K5,
dissertation_plan.md E3c): 2_folder_context_uneven/seed_{seed}.json and web/usage/grounded_uneven.json. Resumes as
generate_folder_grounded does. Refuses to start while a label has no usable notes (none had at Step 9a).

Usage (project root):
  python3 -m src.dspy_experiments.generation.generate_web_grounded --status --seeds 1 42 100 300 333
  python3 -m src.dspy_experiments.generation.generate_web_grounded --dry-run          (stale descriptions; no call)
  nohup python3 -m src.dspy_experiments.generation.generate_web_grounded --seeds 1 42 100 300 333 \
      > data/llm_calls_luna/logs/web_grounded_pilot.out 2>&1 &
  nohup python3 -m src.dspy_experiments.generation.generate_web_grounded --sampling uneven --seeds 1 42 100 300 333 \
      > data/llm_calls_luna/logs/e3c_web_grounded.out 2>&1 &
"""
import argparse
import collections
import copy
import os

from src.dspy_experiments.common import MODEL_NAME, SAMPLINGS, evidence_path, load_folders, load_json, log, save_json
from src.dspy_experiments.generation.generate_folder_grounded import RANDOM_SEED_LIST, generate_seeds, status
from src.dspy_experiments.generation.generate_web import HW_ROOT, WEB_ROOT, notes
from src.dspy_experiments.generation.web_notes import label_of
from src.dspy_experiments.signatures import DescribeFolderWeb, DescribeFolderWithEvidenceWeb

PROGRAM = "web_hw"  # as generate_web: the hand-written prompts with web notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=RANDOM_SEED_LIST)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--sampling", default="uniform", choices=list(SAMPLINGS),
                    help="uniform: 5 docs per box (U5); uneven: the ecf/random_generated/ECF_UNEVEN files (K5)")
    ap.add_argument("--status", action="store_true", help="list generated seeds and missing folders, then exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="count, per seed, descriptions whose notes changed and folders whose notes were dropped; no call")
    args = ap.parse_args()

    path_of = lambda seed: evidence_path(WEB_ROOT, seed, sampling=args.sampling)  # noqa: E731
    folders = load_folders()
    if args.status:
        status(path_of, args.seeds, folders)
        return
    cache = notes("folders")
    label = {fid: label_of(fid, f) for fid, f in folders.items()}
    hw_of = lambda seed: evidence_path(HW_ROOT, seed, sampling=args.sampling)  # noqa: E731
    before = refresh(args.seeds, path_of, hw_of, folders, label, cache, write=not args.dry_run)
    if args.dry_run:
        return
    generate_seeds(args.seeds, path_of, PROGRAM, threads=args.threads, sampling=args.sampling,
                   signatures=(DescribeFolderWithEvidenceWeb, DescribeFolderWeb),
                   extra_inputs=lambda fid: {"web_notes": cache[label[fid]]["notes"]},
                   record_extra=lambda fid: {"web_label": label[fid],
                                             "notes_created_at": cache[label[fid]]["created_at"]})
    per_seed = {seed: load_json(path_of(seed), {}).get("usage") for seed in RANDOM_SEED_LIST}
    per_seed = {seed: u for seed, u in per_seed.items() if u}
    total = {k: sum(u.get(k, 0) for u in per_seed.values()) for k in
             ("input_tokens", "cached_input_tokens", "output_tokens")}
    name = "grounded.json" if args.sampling == "uniform" else f"grounded_{args.sampling}.json"
    save_json(os.path.join(WEB_ROOT, "usage", name), {"model": MODEL_NAME, "total": total, "per_seed": per_seed})
    log(f"billed tokens over {len(per_seed)} seeds with usage: {total} -> web/usage/{name}")
    after = {seed: load_json(path_of(seed), {}).get("usage") or {} for seed in args.seeds}
    delta = {k: sum((after[s].get(k, 0) or 0) - (before[s].get(k, 0) or 0) for s in args.seeds)
             for k in ("input_tokens", "cached_input_tokens", "output_tokens")}
    log(f"billed by this run: {delta} (${(delta['input_tokens'] * 0.10 + delta['output_tokens'] * 0.50) / 1e6:.2f} "
        f"at standard prices)")


def refresh(seeds, path_of, hw_of, folders, label, cache, write=True):
    """Per existing seed file: removes descriptions written from notes other than the cached ones, and gives
    the folders of labels whose notes were dropped hw/'s description. Returns each seed's usage before."""
    usage, totals = {}, collections.Counter()
    for seed in seeds:
        path = path_of(seed)
        data = load_json(path, None)
        usage[seed] = dict((data or {}).get("usage") or {})
        if data is None:
            continue
        hw = None
        stale = fallback = 0
        for fid in folders:
            note, rec = cache[label[fid]], data["folders"].get(fid)
            if note["status"] != "ok":
                if rec is None or not rec.get("web_fallback"):
                    if hw is None:
                        hw = load_json(hw_of(seed), None)
                        if hw is None:
                            raise SystemExit(f"{hw_of(seed)} not found: hw/'s FL-ev is the fallback for dropped notes")
                    data["folders"][fid] = {**copy.deepcopy(hw["folders"][fid]), "program": "hw",
                                            "web_fallback": True, "web_label": label[fid]}
                    fallback += 1
            elif rec is not None and (rec.get("web_fallback") or rec.get("notes_created_at") != note["created_at"]):
                del data["folders"][fid]
                stale += 1
        totals["stale"] += stale
        totals["fallback"] += fallback
        if write and (stale or fallback):
            save_json(path, data)
        log(f"[seed {seed}] {stale} descriptions from notes searched again (to write), {fallback} folders given "
            f"hw/'s description (notes dropped)")
    log(f"{len(seeds)} seeds: {totals['stale']} descriptions to write, {totals['fallback']} hw fallbacks"
        + ("" if write else " (dry run: nothing written)"))
    return usage


if __name__ == "__main__":
    main()
