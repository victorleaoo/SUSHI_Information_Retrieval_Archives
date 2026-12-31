"""The tuned runs (reports/tuned_runs_plan.md). No LLM calls; writes only to all_runs_luna/ (or --out).

  python3 -m src.dspy_experiments.tuned.runs list    --ranks 1 2 3       what would run; loads nothing
  python3 -m src.dspy_experiments.tuned.runs parity                    1 sample: recomputes saved runs, compares
  python3 -m src.dspy_experiments.tuned.runs run     --ranks 1 2 3       the runs; the same command resumes
  python3 -m src.dspy_experiments.tuned.runs check   --ranks 1 2 3       every run complete, saved runs reproduced
  python3 -m src.dspy_experiments.tuned.runs summary                   the means of every run: the files the web app reads in
                                                                       its folder, and summary.tsv; then run
                                                                       web_app/build_seed_summaries.py
"""
import argparse
import contextlib
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict, deque

from src.dspy_experiments.tuned import plan

PARITY_OUT = os.path.join(plan.TUNING_DIR, "parity_runs")
SEEDS = [1, 42, 100, 300, 333, 777, 999, 2025, 6159, 12345, 19865, 53819, 56782, 62537, 72738, 75259, 81236, 91823, 98665,
         98765, 99009, 999777333, 120302, 123865, 170302, 180803, 5122025, 12052024, 12052025, 99000011]
ONE = "AllFolderLabel"


def file_prefix(run, seed):
    return ONE if run.one_ranking else f"Random{seed}"


def metrics_path(out, run, seed):
    return os.path.join(out, run.name, f"{file_prefix(run, seed)}_TopicsFolderMetrics.json")


def pairs(runs, seeds):
    return [(r, s) for r in runs for s in ([None] if r.one_ranking else seeds)]


def show_list(runs, seeds, names):
    kinds = Counter("folder label search alone" if r.docs is None else
                    ("training document search" + (" + folder label search" if r.text else " alone")
                     + (", with propagation" if r.relation else "")) for r in runs)
    for kind, n in kinds.items():
        print(f"{n:>6}  {kind}")
    print(f"{len(runs):>6}  runs, {len(pairs(runs, seeds))} (run, sample) pairs over {len(seeds)} samples")
    if names:
        print("\n".join(r.name for r in runs))
    else:
        print("examples: " + ", ".join(r.name for r in runs[::max(1, len(runs) // 6)]) + "   (--names prints all)")


def execute(runs, seeds, out, tuned, workers):
    """The main process builds the indexes and searches (GPU); the workers do the rest (CPU) while it prepares the next
    sample. At most two samples are in memory."""
    from src.dspy_experiments.common import load_sample, log
    from src.dspy_experiments.tuned import worker  # before the engine: the workers must start before the GPU and Java
    from src.dspy_experiments.tuned.engine import TunedEngine, query_keys
    todo = [(r, s) for r, s in pairs(runs, seeds) if not os.path.isfile(metrics_path(out, r, s))]
    log(f"{len(runs)} runs, {len(todo)} (run, sample) pairs to do, {workers} worker processes -> {out}")
    if not todo:
        log("=== ALL DONE ===")
        return
    evia = {f: [w["w"], w["c"]] for f, w in sys.modules["models"].BM_25_FIELD_WEIGHTS.items()}
    keys = query_keys()

    def info(run):
        return {"name": run.name, "query_type": run.qt, "query": run.query, "document_text": run.docs_letter,
                "folder_text": run.text, "ranker": run.ranker, "propagation": run.propagation,
                "bm25f_w_c": None if run.docs is None else evia if run.docs == "F" else tuned["bm25f"],
                "final_weight": plan.final_weight(run, tuned), "colbert": "exact MaxSim, top 100"}

    with worker.Pool(workers) as pool:
        engine = TunedEngine(tuned and tuned["bm25f"])
        topics, waiting, done, started = engine.topic_ids, deque(), 0, time.time()

        def folder_lists(needed_runs, text, seed, where):
            """{(ranker, qt, query letter): lists} for the runs that use this text."""
            needed = [r for r in needed_runs if r.text == text]
            if not needed:
                return {}
            lists = engine.folder_lists(text, sorted({r.ranker for r in needed}), {keys[(r.qt, r.query)] for r in needed},
                                        seed, where)
            return {(r.ranker, r.qt, r.query): lists[(r.ranker, keys[(r.qt, r.query)])] for r in needed}

        def folder_jobs(members, seed, lists):
            return [(r, file_prefix(r, seed), lists[r.text][(r.ranker, r.qt, r.query)], info(r)) for r in members]

        def finish(tag, futures):
            nonlocal done
            done += sum(f.result() for f in futures)
            left = (time.time() - started) / done * (len(todo) - done) / 3600
            log(f"{tag} finished | {done}/{len(todo)} pairs | about {left:.1f} hours left")

        # Texts that do not depend on the sample: one ranking for all
        shared = {t: folder_lists([r for r, _ in todo], t, None, f"[all samples][{t}]") for t in plan.SAMPLE_FREE}
        once = [r for r, s in todo if s is None]
        if once:
            waiting.append(("[all samples]", [
                pool.submit(worker.folder_runs, out, topics, folder_jobs([r for r in once if r.text == t], None, shared))
                for t in plan.SAMPLE_FREE]))
        by_seed = defaultdict(list)
        for r, s in todo:
            if s is not None:
                by_seed[s].append(r)
        for n, seed in enumerate([s for s in seeds if s in by_seed], 1):
            mine, tag, futures = by_seed[seed], f"[seed {seed} | {n}/{len(by_seed)}]", []
            engine.new_sample()
            lists = dict(shared)
            for t in plan.TEXTS:  # d and n before m and s, which reuse their encoded texts
                if t in plan.SAMPLE_FREE:
                    continue
                lists[t] = folder_lists(mine, t, seed, f"{tag}[{t}]")
                members = [r for r in mine if r.docs is None and r.text == t]
                if members:
                    futures.append(pool.submit(worker.folder_runs, out, topics, folder_jobs(members, seed, lists)))
            fused = [r for r in mine if r.docs]
            relations = engine.use_sample(load_sample(seed)) if fused else None
            for docs in dict.fromkeys(r.docs for r in fused):
                groups = defaultdict(lambda: defaultdict(list))  # one task per query: its runs share the document scores
                for r in fused:
                    if r.docs == docs:
                        groups[(r.qt, r.query)][(r.relation, r.rank)].append((r, plan.final_weight(r, tuned), info(r)))
                rankings = engine.document_rankings(docs.lower(), {keys[k] for k in groups}, seed, f"{tag}[{docs}]")
                for (qt, q), variants in groups.items():
                    used = {(r.text, r.ranker) for jobs in variants.values() for r, _, _ in jobs if r.text}
                    futures.append(pool.submit(
                        worker.document_runs, out, topics, f"Random{seed}", rankings[keys[(qt, q)]], relations,
                        {(t, r): lists[t][(r, qt, q)] for t, r in used}, dict(variants)))
            waiting.append((tag, futures))
            while len(waiting) > 1:
                finish(*waiting.popleft())
        while waiting:
            finish(*waiting.popleft())
    log("=== ALL DONE ===")


def same_weights(out, tuned):
    """Refuses to add runs to a folder whose runs used other weights; the first time, writes the weights there."""
    path, mine = os.path.join(out, "weights.json"), {k: tuned[k] for k in ("bm25f", "final")}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            if json.load(f) != mine:
                raise SystemExit(f"the runs in {out} used other weights ({path}): stop and call Claude")
        return
    os.makedirs(out, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(mine, f, indent=2)


def ranking(path):
    """A saved ranking without its last column (the run's name)."""
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t")[:4] for line in f]


def check(runs, seeds, out):
    """Every pair is there, and the runs that no tuned weight reaches equal the ones in all_runs_luna_untuned/."""
    missing, compared, different, unsaved = [], 0, [], set()
    for run, seed in pairs(runs, seeds):
        mine = os.path.join(out, run.name, "runs", f"{file_prefix(run, seed)}.tsv")
        if not (os.path.isfile(metrics_path(out, run, seed)) and os.path.isfile(mine)):
            missing.append(f"{run.name} {seed}")
            continue
        if run.saved_name:
            saved = os.path.join(plan.SAVED_ROOT, run.saved_name, "runs", os.path.basename(mine))
            if not os.path.isfile(saved):
                unsaved.add(run.saved_name)
            else:
                compared += 1
                if ranking(mine) != ranking(saved):
                    different.append(f"{run.name} {seed} != {run.saved_name}")
    print(f"missing pairs: {len(missing)}{'  e.g. ' + '; '.join(missing[:3]) if missing else ''}")
    print(f"compared with saved runs: {compared}, different: {len(different)}")
    for line in different[:10]:
        print("  " + line)
    if unsaved:
        print(f"no saved run to compare with: {len(unsaved)}  e.g. {sorted(unsaved)[0]}")
    ok = not missing and not different and compared > 0
    print("CHECK PASSED" if ok else "CHECK FAILED: stop and call Claude")
    return ok


def _summary_row(job):
    """(run, samples, nDCG@5, MAP@20, MAP^u) of one run: mean over the samples, then over the topics. Also writes the run's
    summary files (Evaluator.generate_aggregated_metrics)."""
    import numpy as np
    import utils_ap as ua
    from evaluator import Evaluator  # utils_ap adds src/ to the path
    out, name, rel, seen = job
    topics, folder, nd, ap, au = ua.QRELS_TOPICS, os.path.join(out, name), [], [], []
    end = "_TopicsFolderMetrics.json"
    prefixes = sorted(f[:-len(end)] for f in os.listdir(folder) if f.endswith(end))
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):  # it prints every mean
        Evaluator(None, None).generate_aggregated_metrics(folder, "all_folder_label" if prefixes == [ONE] else "random")
    for prefix in prefixes:
        with open(os.path.join(folder, prefix + end), encoding="utf-8") as f:
            m = json.load(f)
        run = ua.read_run(os.path.join(folder, "runs", f"{prefix}.tsv"))
        nd.append([m.get(t, {}).get("ndcg_cut_5", 0.0) for t in topics])
        ap.append([ua.ap(run.get(t, []), rel[t]) for t in topics])
        for s in (SEEDS if prefix == ONE else [int(prefix[len("Random"):])]):
            au.append([ua.uap(run.get(t, []), rel[t], seen[s]) if rel[t] - seen[s] else np.nan for t in topics])
    au = np.array(au, dtype=float)
    au = au[:, ~np.isnan(au).all(axis=0)]  # topics that never have an unseen relevant folder
    return name, len(prefixes), np.mean(nd), np.mean(ap), np.nanmean(au, axis=0).mean()


def summary(out, workers):
    import multiprocessing
    sys.path.insert(0, os.path.join(plan.PROJECT_ROOT, "web_app"))
    import utils_ap as ua
    rel, seen = dict(ua.load_qrels()), {s: ua.load_seen("U5", s) for s in SEEDS}
    rel = {t: rel.get(t, set()) for t in ua.QRELS_TOPICS}
    names = sorted(n for n in os.listdir(out) if n.startswith("U5."))
    names = [n for n in names if any(f.endswith("Metrics.json") for f in os.listdir(os.path.join(out, n)))]
    with multiprocessing.get_context("fork").Pool(max(1, workers)) as pool:
        rows = pool.map(_summary_row, [(out, n, rel, seen) for n in names], chunksize=8)
    path = os.path.join(out, "summary.tsv")
    with open(path, "w", encoding="utf-8") as f:
        f.write("run\tsamples\tndcg5\tmap20\tmap_u\n")
        f.writelines(f"{n}\t{k}\t{a:.4f}\t{b:.4f}\t{c:.4f}\n" for n, k, a, b, c in rows)
    print(f"{len(rows)} runs -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["list", "parity", "run", "check", "summary"])
    ap.add_argument("--blocks", nargs="+", type=int, choices=[1, 3], default=[1, 3])
    ap.add_argument("--ranks", nargs="+", type=int, choices=list(plan.MAX_RANKS),
                    help="maximum rank(s) of block 3; no default, so it is always a decision")
    ap.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS, metavar="SEED")
    ap.add_argument("--out", default=plan.RUNS_ROOT)
    ap.add_argument("--workers", type=int, default=6, help="processes for fusion and evaluation (0 = none, for debugging)")
    ap.add_argument("--names", action="store_true", help="list: print every run name")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if a.what == "summary":
        return summary(out, a.workers)
    if a.what == "parity":  # nothing here depends on a tuned weight, so it can run before the tuning
        runs = [r for r in plan.select([1, 3], [2]) if r.saved_name]
        from src.dspy_experiments.tuned.engine import only_one
        only_one()
        shutil.rmtree(PARITY_OUT, ignore_errors=True)  # always from zero: files of an earlier try may be of older code
        execute(runs, [1], PARITY_OUT, None, a.workers)
        sys.exit(0 if check(runs, [1], PARITY_OUT) else 1)
    if 3 in a.blocks and not a.ranks:
        ap.error("block 3 needs --ranks, e.g. --ranks 2 or --ranks 1 2 3")
    runs = plan.select(a.blocks, a.ranks or [])
    seeds = [s for s in SEEDS if s in a.seeds]
    if a.what == "list":
        show_list(runs, seeds, a.names)
    elif a.what == "run":
        tuned = plan.load_weights()
        same_weights(out, tuned)
        execute(runs, seeds, out, tuned, a.workers)
    else:
        sys.exit(0 if check(runs, seeds, out) else 1)


if __name__ == "__main__":
    main()
