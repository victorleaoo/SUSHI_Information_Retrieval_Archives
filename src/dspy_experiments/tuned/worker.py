"""The CPU half of the tuned runs, in separate processes: document fusion inside W, propagation, final fusion, evaluation
and files. The formulas are RunGenerator's, perform_hybrid_fusion's and Evaluator's, as in every earlier run."""
import ctypes
import json
import multiprocessing
import os
import signal
import tempfile
from concurrent.futures import Future, ProcessPoolExecutor

from src.dspy_experiments import running_experiments as rx  # changes the working directory to src/
from src.dspy_experiments.tuned import plan

from evaluator import Evaluator  # noqa: E402  (importable once running_experiments is loaded)
from run_generator import BOX_QRELS_PATH, FOLDER_QRELS_PATH, RunGenerator  # noqa: E402

GEN = RunGenerator.__new__(RunGenerator)  # only its ranking methods: this skips loading the collection
GEN.models = ["bm25", "embeddings", "colbert"]
EVALUATOR = Evaluator(FOLDER_QRELS_PATH, BOX_QRELS_PATH)


def document_scores(rankings):
    """{ranker of W: document DataFrame} of one topic -> W's document scores."""
    return GEN.apply_document_level_rrf(rankings)


def ranked_folders(docs, relations=None, relation=None, rank=0):
    """W's document scores of one topic -> ranked folders, with one propagation variant (Engine.folder_ranking)."""
    if relation:
        GEN.relations, GEN.expansion, GEN.expansion_ceiling_k = relations, [plan.RELATIONS[relation][1]], rank
        df = GEN.produce_expansion_results(docs)
    else:
        df = docs.groupby("folder", as_index=False)["score"].max()
    return df.sort_values("score", ascending=False)["folder"].drop_duplicates().tolist()


def fuse(topics, documents, folders, weight, text):
    """Final fusion, per topic: document search weighs 1. The plain label keeps the EVIA runs' unrounded scores."""
    as_results = lambda lists: [{"Id": t, "RankedList": x} for t, x in zip(topics, lists)]
    return [r["RankedList"] for r in rx.perform_hybrid_fusion(
        as_results(documents), as_results(folders), weight_b=weight, digits=None if text == "f" else 12)]


def write(out, run, prefix, topics, lists, info):
    folder = os.path.join(out, run.name)
    os.makedirs(folder, exist_ok=True)
    info_path = os.path.join(folder, "info.json")
    if not os.path.isfile(info_path):
        with open(f"{info_path}.{os.getpid()}", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        os.replace(f"{info_path}.{os.getpid()}", info_path)
    results = [{"Id": t, "RankedList": x} for t, x in zip(topics, lists)]
    EVALUATOR.save_run_file([{**r, "RankedList": r["RankedList"][:rx.TOP_RUN_DEPTH]} for r in results],
                            os.path.join(folder, "runs", f"{prefix}.tsv"), run.name)
    metrics = os.path.join(folder, f"{prefix}_TopicsFolderMetrics.json")
    with tempfile.TemporaryDirectory(prefix="tuned_run_") as tmp:
        full = os.path.join(tmp, "run.tsv")
        EVALUATOR.save_run_file(results, full, run.name)
        EVALUATOR.evaluate(full, f"{metrics}.part")
    os.replace(f"{metrics}.part", metrics)  # last: the resume marker


def folder_runs(out, topics, jobs):
    """Folder label search alone. jobs: [(run, file prefix, lists, info)]. Returns how many were written."""
    for run, prefix, lists, info in jobs:
        write(out, run, prefix, topics, lists, info)
    return len(jobs)


def document_runs(out, topics, prefix, rankings, relations, lists, variants):
    """Every run of one sample, query and document text. rankings: [{ranker of W: DataFrame} per topic]; lists:
    {(text, ranker): lists}; variants: {(relation, rank): [(run, final weight, info)]}."""
    docs = [document_scores(r) for r in rankings]
    n = 0
    for (relation, rank), jobs in variants.items():
        base = [ranked_folders(d, relations, relation, rank) for d in docs]
        for run, weight, info in jobs:
            final = base if run.text is None else fuse(topics, base, lists[(run.text, run.ranker)], weight, run.text)
            write(out, run, prefix, topics, final, info)
            n += 1
    return n


# ── processes ────────────────────────────────────────────────────────────────
_barrier = None


def _stop_with_parent():
    """Linux ends this worker when the main process dies, even by `kill -9`: otherwise it would stay and hold memory."""
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # 1 = PR_SET_PDEATHSIG; files are written whole


def _started(_):
    _barrier.wait(timeout=60)
    return os.getpid()


class Pool:
    """n worker processes, all started now: they are copies of this process, which must not use the GPU or Java yet.
    With n = 0 the work is done here, at once. A worker that dies stops the program instead of hanging it."""

    def __init__(self, n):
        global _barrier
        self.pool = None
        if n:
            context = multiprocessing.get_context("fork")
            _barrier = context.Barrier(n)
            self.pool = ProcessPoolExecutor(n, mp_context=context, initializer=_stop_with_parent)
            assert len(set(self.pool.map(_started, range(n)))) == n

    def submit(self, fn, *args):
        if self.pool:
            return self.pool.submit(fn, *args)
        done = Future()
        done.set_result(fn(*args))
        return done

    def __enter__(self):
        return self

    def __exit__(self, error, *_):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=error is not None)
