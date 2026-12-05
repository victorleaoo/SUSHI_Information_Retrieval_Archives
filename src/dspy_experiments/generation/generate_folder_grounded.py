"""Step 2 (and Step 6): experiment 4, folder descriptions grounded in each seed's sampled documents.

Evidence rule: all of the folder's own sampled documents, else at most 5 borrowed from same SNC,
else similar SNC, else same box; first non-empty pool wins, never mixed. Folders with no evidence
use DescribeFolder (identical requests to experiment 3, so the cache answers them). Own documents
were capped at 5 too until 2026-10-12; a 5-per-box sample never has more than 5 in one folder, so
U5 evidence is unchanged, while the uneven sample puts up to 44 in one folder.

Writes <out>/folder_label_augmentation_with_evidence/2_folder_context/seed_{seed}.json. Step 6's
optimized instructions go through optimization/generate_folder_opt.py --evidence, which calls
generate_seeds().

--sampling uneven grounds the same prompt in the frozen uneven sample instead
(ecf/random_generated/ECF_UNEVEN_Random_Seed_{seed}.json, run prefix K5) and writes
2_folder_context_uneven/seed_{seed}.json. Every seed file records its sample (sampling, ecf_source,
training_docs_sha256) and evidence_rule; a resume refuses a file whose sample or rule differs from
today's.

Tokens: every seed file keeps the tokens the API billed for it (cache hits are free) under "usage",
summed over its rounds; usage/grounded[_uneven].json collects them. (An outer dspy.track_usage() would
lose them: module.batch gives each worker thread its own copy of the tracker and never merges it back,
and with a tracker set DSPy stops recording per-prediction usage.)

Resumes: a seed whose file already has every folder valid is skipped (no ECF, no LLM call); a
seed with no file, or with missing or invalid folders, (re)generates only those folders.
--status lists, without generating, which seeds have a file and which folders each one lacks.

Usage (project root):
  python -m src.dspy_experiments.generation.generate_folder_grounded --out hw --status
  nohup python -m src.dspy_experiments.generation.generate_folder_grounded --out hw \
      > data/llm_calls_luna/logs/grounded_hw.out 2>&1 &
  nohup python -m src.dspy_experiments.generation.generate_folder_grounded --out hw --sampling uneven \
      --seeds 1 > data/llm_calls_luna/logs/grounded_uneven.out 2>&1 &
"""
import argparse
import os
import random
import sys
from datetime import datetime

import dspy

from src.dspy_experiments import lm as _lm  # noqa: F401
from src.dspy_experiments.common import (EVIDENCE_RULE, LUNA_ROOT, MAX_BORROWED_DOCS, MODEL_NAME, PROJECT_ROOT,
                                         SAMPLINGS, build_folder_fields, evidence_path, folder_inputs,
                                         load_folders, load_json, log, normalize_field, save_json,
                                         load_sample, training_docs_sha256, uneven_ecf_path, uniform_ecf_path)
from src.dspy_experiments.generation.generate_folder_side import (FOLDER_CHECKS, attempts_summary,
                                                                  checked_store, folder_record)
from src.dspy_experiments.signatures import DescribeFolder, DescribeFolderWithEvidence, refined, run_batch

# run_generator.py uses bare imports and a cwd-relative RGdistribution.xlsx, so import it from src/.
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
sys.path.insert(0, SRC_DIR)
os.chdir(SRC_DIR)
from run_generator import RANDOM_SEED_LIST, RunGenerator  # noqa: E402

FALLBACK = [("same_snc", "same snc"), ("similar_snc", "similar snc"), ("same_box", "same box")]


def build_training_set(gen, ecf):
    rows = []
    for training_doc in ecf["ExperimentSets"][0]["TrainingDocuments"]:
        docno = training_doc[-10:-4]
        item = gen.items[docno]
        rows.append({"docno": docno, "folder": item["Sushi Folder"],
                     "box": item["Sushi Box"], "date": item["date"]})
    return rows


def doc_text(gen, docno):
    item = gen.items[docno]
    title, summary = normalize_field(item.get("title")), normalize_field(item.get("summary"))
    return " - ".join(p for p in (title, summary) if p) or None


def select_evidence(gen, relations, folder_id, seed):
    """EVIDENCE_RULE, with the Llama version's deterministic sampling of the borrowed pools. Its cap of 5 on
    own documents never bound a 5-per-box sample, so dropping it leaves U5 evidence (and the rng state the
    fallbacks see) unchanged."""
    rng = random.Random(f"{seed}:{folder_id}")

    def pick(pool, cap):
        chosen = pool if cap is None or len(pool) <= cap else rng.sample(pool, cap)
        return [(d, doc_text(gen, d)) for d in chosen if doc_text(gen, d)]

    own = relations[folder_id]["same folder"]
    if own and (docs := pick(own, None)):
        return "own", docs
    for source, key in FALLBACK:
        pool = relations[folder_id][key]
        if pool and (docs := pick(pool, MAX_BORROWED_DOCS)):
            return source, docs
    return "none", []


def sample(gen, seed, sampling):
    """(ECF, provenance): the seed's training documents and where they came from."""
    ecf = load_sample(seed, sampling)  # pinned files: a fresh draw depends on the copy of data/raw
    source = os.path.relpath(uneven_ecf_path(seed) if sampling == "uneven" else uniform_ecf_path(seed), PROJECT_ROOT)
    return ecf, {"sampling": sampling, "ecf_source": source, "training_docs_sha256": training_docs_sha256(ecf),
                 "evidence_rule": EVIDENCE_RULE}


def billed(pred):
    """{input_tokens, cached_input_tokens, output_tokens} the API billed for one prediction, Refine's
    retries included; zeros for a cache hit or a failed prediction."""
    usage = (pred.get_lm_usage() or {}) if pred is not None else {}
    return {"input_tokens": sum(u.get("prompt_tokens") or 0 for u in usage.values()),
            "cached_input_tokens": sum((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                                       for u in usage.values()),
            "output_tokens": sum(u.get("completion_tokens") or 0 for u in usage.values())}


def seed_state(path, folders):
    """(file exists, folders missing from it, folders in it but invalid)"""
    data = load_json(path, None)
    if data is None:
        return False, list(folders), []
    have = data["folders"]
    return (True, [fid for fid in folders if fid not in have],
            [fid for fid in folders if fid in have and not have[fid].get("valid")])


def status(path_of, seeds, folders):
    """Prints, per seed, whether its file (path_of(seed)) exists and which folders it lacks. No LLM calls."""
    print(f"{os.path.dirname(path_of(seeds[0]))}: {len(folders)} folders per seed")
    complete, absent, partial = [], [], []
    for seed in seeds:
        exists, missing, invalid = seed_state(path_of(seed), folders)
        if not exists:
            absent.append(seed)
            print(f"  seed {seed:>10}: no file")
            continue
        n_valid = len(folders) - len(missing) - len(invalid)
        (complete if not missing and not invalid else partial).append(seed)
        extra = (f" | missing {missing[:5]}{' ...' if len(missing) > 5 else ''}" if missing else "") + \
                (f" | invalid {invalid[:5]}{' ...' if len(invalid) > 5 else ''}" if invalid else "")
        print(f"  seed {seed:>10}: {n_valid}/{len(folders)} valid, {len(missing)} missing, "
              f"{len(invalid)} invalid{extra}")
    print(f"\n{len(complete)}/{len(seeds)} seeds complete")
    print(f"no file ({len(absent)}): {' '.join(map(str, absent)) or '-'}")
    print(f"incomplete ({len(partial)}): {' '.join(map(str, partial)) or '-'}")
    if absent or partial:
        print(f"\nto generate only these: --seeds {' '.join(map(str, absent + partial))}")


def generate_seed(gen, seed, folders, path, program, mod_ev, mod_plain, reward, threads, repair_rounds,
                  checks, sampling="uniform", extra_inputs=None, record_extra=None):
    ecf, provenance = sample(gen, seed, sampling)
    data = checked_store(path, {"seed": seed, "model": MODEL_NAME, "generated_at": datetime.now().isoformat(),
                                **provenance}, checks)
    stored = data.get("training_docs_sha256")
    if stored and stored != provenance["training_docs_sha256"]:  # files from before provenance have none
        raise SystemExit(f"{path} was grounded in another sample than {provenance['ecf_source']} gives today; "
                         "delete it to regenerate")
    rule = data.get("evidence_rule")
    if rule and rule != EVIDENCE_RULE:  # files from before 2026-10-12 have none
        raise SystemExit(f"{path} was grounded under another evidence rule ({rule}); delete it to regenerate")
    # Billed tokens are only visible per prediction when no outer dspy.track_usage() is active.
    track = dspy.settings.usage_tracker is None
    relations = gen.create_folder_relations_for_expansion(build_training_set(gen, ecf))
    evidence = {fid: select_evidence(gen, relations, fid, seed) for fid in folders}

    for round_ in range(repair_rounds + 1):
        todo = [fid for fid in folders if not data["folders"].get(fid, {}).get("valid")]
        if not todo:
            break
        log(f"[{program} seed {seed}] round {round_}: {len(todo)} folders")
        for group, module in (("ev", mod_ev), ("plain", mod_plain)):
            ids = [fid for fid in todo if (evidence[fid][0] != "none") == (group == "ev")]
            fields = {fid: build_folder_fields(folders[fid]) for fid in ids}
            inputs = []
            for fid in ids:
                x = folder_inputs(fields[fid])
                if group == "ev":
                    kind, docs = evidence[fid]
                    x.update(evidence_kind=kind, evidence=[text for _, text in docs])
                if extra_inputs:
                    x.update(extra_inputs(fid))
                inputs.append(x)
            results = run_batch(module, reward, inputs, rollout_start=10 * round_, num_threads=threads)
            for fid, (pred, valid) in zip(ids, results):
                kind, docs = evidence[fid]
                if track:
                    usage = data.setdefault("usage", {})
                    for key, n in billed(pred).items():
                        usage[key] = usage.get(key, 0) + n
                attempts = data["folders"].get(fid, {}).get("attempts", 0) + 1
                data["folders"][fid] = folder_record(
                    fid, fields[fid], pred, valid, program, attempts=attempts,
                    extra={"evidence_source": kind, "evidence_docnos": [d for d, _ in docs],
                           **(record_extra(fid) if record_extra else {})})
        save_json(path, data)
        log(f"[{program} seed {seed}] round {round_} done: {attempts_summary(data['folders'])}")
    n = sum(v["valid"] for v in data["folders"].values())
    log(f"[{program} seed {seed}] {n}/{len(folders)} valid -> {path} ({attempts_summary(data['folders'])})")


def generate_seeds(seeds, path_of, program, evidence_instruction=None, plain_instruction=None, threads=10,
                   checks="step2", gen=None, sampling="uniform", signatures=None, extra_inputs=None,
                   record_extra=None):
    """Every seed in `seeds` whose file (path_of(seed)) is not complete; returns the RunGenerator so
    a caller generating several programs loads the collection once. signatures: (evidence, no evidence)
    in place of DescribeFolderWithEvidence / DescribeFolder; extra_inputs(fid) and record_extra(fid): more
    input fields per folder and more fields in its record (generate_web_grounded's web notes)."""
    folders = load_folders()
    todo = []
    for seed in seeds:
        exists, missing, invalid = seed_state(path_of(seed), folders)
        if exists and not missing and not invalid:
            log(f"[{program} seed {seed}] complete ({len(folders)}/{len(folders)} valid), skipped")
        else:
            todo.append(seed)
    if not todo:
        log(f"[{program}] nothing to generate: every selected seed is complete")
        return gen

    ev_sig, plain_sig = signatures or (DescribeFolderWithEvidence, DescribeFolder)
    if evidence_instruction:
        ev_sig = ev_sig.with_instructions(evidence_instruction)
    if plain_instruction:
        plain_sig = plain_sig.with_instructions(plain_instruction)
    reward = FOLDER_CHECKS[checks]
    mod_ev, mod_plain = refined(ev_sig, reward), refined(plain_sig, reward)

    log(f"[{program}] generating {len(todo)} seeds ({sampling} sampling): {todo}")
    gen = gen or RunGenerator()
    for seed in todo:
        generate_seed(gen, seed, folders, path_of(seed), program, mod_ev, mod_plain, reward, threads,
                      repair_rounds=1, checks=checks, sampling=sampling, extra_inputs=extra_inputs,
                      record_extra=record_extra)
    return gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hw")
    ap.add_argument("--sampling", default="uniform", choices=list(SAMPLINGS),
                    help="uniform: 5 docs per box (U5); uneven: the ecf/random_generated/ECF_UNEVEN files (K5)")
    ap.add_argument("--seeds", nargs="+", type=int, default=RANDOM_SEED_LIST)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--status", action="store_true", help="list generated seeds and missing folders, then exit")
    args = ap.parse_args()

    out_root = os.path.join(LUNA_ROOT, args.out)
    path_of = lambda seed: evidence_path(out_root, seed, sampling=args.sampling)  # noqa: E731
    if args.status:
        status(path_of, args.seeds, load_folders())
        return
    generate_seeds(args.seeds, path_of, "hw", threads=args.threads, sampling=args.sampling)
    per_seed = {seed: load_json(path_of(seed), {}).get("usage") for seed in args.seeds}
    per_seed = {seed: u for seed, u in per_seed.items() if u}
    total = {k: sum(u.get(k, 0) for u in per_seed.values()) for k in
             ("input_tokens", "cached_input_tokens", "output_tokens")}
    name = "grounded.json" if args.sampling == "uniform" else f"grounded_{args.sampling}.json"
    save_json(os.path.join(out_root, "usage", name), {"model": MODEL_NAME, "total": total, "per_seed": per_seed})
    log(f"billed tokens over {len(per_seed)} seeds with usage: {total} -> usage/{name}")


if __name__ == "__main__":
    main()
