"""The plan of the tuned runs (src/dspy_experiments/tuned/plan.py). Small made-up inputs: no models, no saved runs."""
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]
from src.dspy_experiments.tuned import plan  # noqa: E402
from src.dspy_experiments.tuned.plan import Run  # noqa: E402


def test_names():
    assert Run("TD", "G", "G", "s", 2, "g", "e").name == "U5.TD-G.W.TOGS.s--2.ge"
    assert Run("T", "-", text="f", ranker="b").name == "U5.T---.-.----.----.fb"
    assert Run("TD", "R", "D", "x", 1, "m", "y").name == "U5.TD-R.W.TODS.-x-1.my"
    assert Run("T", "W", "D", "n", 3).name == "U5.T--W.W.TODS.n--3.--"
    assert Run("TD", "G", "D", "s", 2, "n", "e").name == "U5.TD-G.W.TONS.s--2.ne"       # only `n` is written N
    assert Run("T", "-", "J", text="j", ranker="b").name == "U5.T---.W.TOJS.----.jb"


def test_number_of_runs():
    assert len(plan.block1()) == 256 + 40 + 256
    assert [len(plan.block3(r)) for r in ([2], [1, 2, 3])] == [928, 2784]
    assert len(plan.select([1, 3], [1, 2, 3])) == 552 + 2784


def test_block3_has_every_text_no_colbert_and_every_reference_exists():
    names = {r.name for r in plan.block1()}
    assert {r.text for r in plan.block3([2])} == {None, *"fgdnwjms"} and {r.docs for r in plan.block3([2])} == set("FGDWJ")
    for r in plan.block3([1, 2, 3]):
        assert r.ranker != "c"
        assert Run(r.qt, r.query, r.docs, text=r.text, ranker=r.ranker).name in names          # same run, no propagation
        if r.text:
            assert Run(r.qt, r.query, text=r.text, ranker=r.ranker).name in names              # folder label search alone


def test_saved_runs_used_as_a_check():
    saved = [r.saved_name for r in plan.select([1, 3], [2]) if r.saved_name]
    assert len(saved) == len(set(saved)) == 192 + 24            # folder label search; W.TOFS alone, + fc, + s--2
    assert Run("TD", "W", text="n", ranker="e").saved_name == "U5.TD-I-.-.----.----.ve"
    assert Run("T", "R", "F", "s", 2).saved_name == "U5.T--F-.W.TOFS.s--2.--"
    assert Run("T", "-", "F", text="f", ranker="e").saved_name is None   # saved with weight 1, here 0.65
    assert Run("T", "-", "G").saved_name is None                          # its BM25F weights are tuned
    assert Run("T", "-", text="m", ranker="e").saved_name is None


@pytest.mark.parametrize("text, uses", [("d", "O"), ("m", "OM"), ("s", "OMS"), ("n", "OMSX")])
def test_borrowing_rules(text, uses):
    sources = {"O": "own", "M": "same_snc", "S": "similar_snc", "X": "same_box", "-": None}
    n = {f: {"evidence_source": s, "from": "n"} for f, s in sources.items()}
    out = plan.borrowed_text(text, n, {f: {"from": "g"} for f in sources})
    assert {f for f, r in out.items() if r["from"] == "n"} == set(uses) and set(out) == set(sources)


def test_near_takes_the_first_group_with_documents():
    rel = lambda m, s, x: {"same snc": m, "similar snc": s, "same box": x}
    out = plan.add_near({"a": rel(["1"], ["1", "2"], ["3"]), "b": rel([], ["2"], ["3"]), "c": rel([], [], ["3"]), "d": rel([], [], [])})
    assert [out[f]["near"] for f in "abcd"] == [["1"], ["2"], ["3"], []]


def test_final_weights():
    tuned = {"final": {"b": 11, "c": 12, "e": 13, "y": 14}}
    weight = lambda **kw: plan.final_weight(Run("TD", "-", **kw), tuned)
    assert {weight(docs="F", text="f", ranker=r) for r in "bcey"} == {0.65}            # plain label: EVIA's
    assert [weight(docs="D", text=t, ranker="y") for t in "dmsn"] == [14] * 4
    assert weight(docs="G") is None and weight(text="g", ranker="b") is None           # only one of the two searches
    assert plan.final_weight(Run("T", "-", "F", text="f", ranker="b"), None) == 0.65   # needs no tuned weights


# ── the CPU half (worker.py) against the engine of the earlier runs, on random rankings ─────────────────────────────
def _random_search(rng, n_docs=60, n_folders=40):
    import pandas as pd
    docs = [(f"d{i}", f"F{rng.randrange(n_folders // 2)}") for i in range(n_docs)]     # half of the folders are unseen
    pick = lambda k: rng.sample(docs, k)
    frame = lambda rows: pd.DataFrame({"docno": [d for d, _ in rows], "folder": [f for _, f in rows],
                                       "score": sorted((round(rng.random() * 9, 1) for _ in rows), reverse=True)})
    rankings = {"bm25": frame(pick(30)), "embeddings": frame(pick(n_docs)), "colbert": frame(pick(20))}
    some = lambda k: [d for d, _ in rng.sample(docs, rng.randrange(k))]
    relations = {f"F{i}": {"same snc": some(3), "similar snc": some(6), "same box": some(9)} for i in range(n_folders)}
    return rankings, plan.add_near(relations)


@pytest.mark.parametrize("relation, rank", [(None, 0), ("m", 1), ("s", 2), ("x", 3), ("n", 2)])
def test_worker_equals_the_old_engine(relation, rank):
    import random
    from src.dspy_experiments import running_experiments as rx
    from src.dspy_experiments.tuned import worker
    from run_generator import RunGenerator
    rng, old = random.Random(7), rx.Engine.__new__(rx.Engine)
    old.gen, old.topic_ids = RunGenerator.__new__(RunGenerator), ["t"]
    for _ in range(20):
        rankings, relations = _random_search(rng)
        old.gen.relations, old.gen.expansion_ceiling_k = relations, rank
        cfg = {"rankers": ["bm25t", "emb", "colbert"], "expansion": [plan.RELATIONS[relation][1]] if relation else []}
        raw = {k: {"q": [rankings[name]]} for k, name in rx.RRF_NAME.items() if name in rankings and k in cfg["rankers"]}
        partner = [{"Id": "t", "RankedList": rng.sample([f"F{i}" for i in range(40)], 40)}]
        mine = [worker.ranked_folders(worker.document_scores(rankings), relations, relation, rank)]
        assert mine[0] == old.derive_doc(cfg, raw, "q")[0]["RankedList"]
        for text, extra in (("f", {}), ("g", {"partner_weight": 2.0})):                # with and without rounding
            weight = extra.get("partner_weight", 0.65)
            assert worker.fuse(["t"], mine, [partner[0]["RankedList"]], weight, text)[0] == \
                old.derive_doc({**cfg, **extra}, raw, "q", partner)[0]["RankedList"]


# ── the runner, with a fake engine: which index, weight and file every run gets, without models or data ──────────────
class FakeEngine:
    calls = []
    topic_ids = ["t"]

    def __init__(self, bm25f):
        self.bm25f, self.seed = bm25f, None

    def new_sample(self):
        self.seed = None

    def use_sample(self, ecf):
        self.seed = ecf
        return {"relations of": ecf}

    def folder_lists(self, text, rankers, queries, seed, where):
        assert (seed is None) == (text in plan.SAMPLE_FREE)
        return {(r, q): [[f"{text}{r}|{q}|{seed}"]] for r in rankers for q in queries}

    def document_rankings(self, text, queries, seed, where):
        assert seed == self.seed and (text == "f" or self.bm25f)
        FakeEngine.calls.append((text, seed))
        return {q: [f"docs-{text}|{q}|{seed}"] for q in queries}


@pytest.fixture
def runner(monkeypatch):
    import types
    from src.dspy_experiments.tuned import runs, worker
    FakeEngine.calls = []
    keys = lambda: {(qt, q): (qt, *plan.QUERIES[q]) for qt in plan.QUERY_TYPES for q in plan.QUERIES}
    monkeypatch.setitem(sys.modules, "src.dspy_experiments.tuned.engine",
                        types.SimpleNamespace(TunedEngine=FakeEngine, query_keys=keys))
    monkeypatch.setattr("src.dspy_experiments.common.load_sample", lambda s: s)
    monkeypatch.setattr("src.dspy_experiments.common.log", lambda m: None)
    monkeypatch.setattr(worker, "document_scores", lambda rankings: rankings)
    monkeypatch.setattr(worker, "ranked_folders", lambda docs, relations=None, relation=None, rank=0:
                        [f"{docs}|{relation}{rank}|{relations['relations of']}"])
    monkeypatch.setattr(worker, "fuse", lambda topics, documents, folders, weight, text:
                        [d + f + [str(weight)] for d, f in zip(documents, folders)])
    monkeypatch.setattr(worker.EVALUATOR, "evaluate", lambda run, out: open(out, "w").write("{}"))
    return runs


TUNED = {"bm25f": {"title": [9, 9]}, "final": {"b": 11, "c": 12, "e": 13, "y": 14}}


def _top(out, run, prefix="Random42"):
    with open(os.path.join(out, run.name, "runs", f"{prefix}.tsv")) as f:
        return [line.split("\t")[1] for line in f]


@pytest.mark.parametrize("workers", [0, 3])
def test_runner_gives_every_run_its_text_weight_and_propagation(runner, tmp_path, workers):
    out, runs = str(tmp_path / "out"), plan.select([1, 3], [2])
    runner.execute(runs, [1, 42], out, TUNED, workers)
    assert all(os.path.isfile(runner.metrics_path(out, r, s)) for r, s in runner.pairs(runs, [1, 42]))
    r = Run("TD", "G", "D", "n", 2, "m", "y")
    assert _top(out, r) == ["docs-d|('TD', 'CT', 'hw')|42|n2|42", "my|('TD', 'CT', 'hw')|42", "14"]
    assert _top(out, Run("T", "W", "F", text="f", ranker="e"))[-1] == "0.65"          # plain label: EVIA's weight
    assert _top(out, Run("T", "-", text="g", ranker="c"), "AllFolderLabel") == ["gc|('T', None, 'hw')|None"]
    assert len(FakeEngine.calls) == 5 * 2                                             # five document indexes per sample
    FakeEngine.calls = []
    runner.execute(runs, [1, 42], out, TUNED, workers)                                # everything is there: nothing to do
    assert FakeEngine.calls == []
    os.remove(runner.metrics_path(out, r, 42))                                        # a stop: only the missing one is redone
    runner.execute(runs, [1, 42], out, TUNED, workers)
    assert FakeEngine.calls == [("d", 42)] and os.path.isfile(runner.metrics_path(out, r, 42))


def test_a_failing_worker_stops_the_runner(runner, tmp_path, monkeypatch):
    from src.dspy_experiments.tuned import worker
    monkeypatch.setattr(worker, "fuse", lambda *a: os._exit(1))                       # as when memory runs out
    with pytest.raises(Exception):
        runner.execute(plan.select([1], []), [1], str(tmp_path / "out"), TUNED, 2)


def test_runs_with_other_weights_are_refused(tmp_path):
    from src.dspy_experiments.tuned import runs
    runs.same_weights(str(tmp_path), TUNED)
    runs.same_weights(str(tmp_path), {**TUNED, "scores": 1})                          # the same weights: fine
    with pytest.raises(SystemExit):
        runs.same_weights(str(tmp_path), {**TUNED, "final": {**TUNED["final"], "b": 2}})


def test_a_second_program_is_refused(tmp_path, monkeypatch):
    import fcntl
    from src.dspy_experiments.tuned import engine
    monkeypatch.setattr(plan, "TUNING_DIR", str(tmp_path))
    monkeypatch.setattr(engine, "_lock", None)
    other = open(tmp_path / "engine.lock", "w")                                       # another program holds it
    fcntl.flock(other, fcntl.LOCK_EX)
    with pytest.raises(SystemExit):
        engine.only_one()
    other.close()
    engine.only_one()                                                                 # free again: fine, also twice
    engine.only_one()


def test_workers_die_with_the_main_process():
    import multiprocessing
    import signal
    import time
    from src.dspy_experiments.tuned import worker

    def main(pipe):
        pool = worker.Pool(2)
        pipe.send(list(pool.pool._processes))
        time.sleep(60)
    context = multiprocessing.get_context("fork")
    here, there = context.Pipe()
    p = context.Process(target=main, args=(there,))
    p.start()
    pids = here.recv()
    os.kill(p.pid, signal.SIGKILL)
    p.join()
    time.sleep(1)
    alive = lambda pid: os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    assert len(pids) == 2 and not any(alive(pid) for pid in pids)


def test_parity_needs_no_tuned_weight_and_check_sees_differences(runner, tmp_path, monkeypatch, capsys):
    out, saved = str(tmp_path / "out"), str(tmp_path / "saved")
    runs = [r for r in plan.select([1, 3], [2]) if r.saved_name]
    runner.execute(runs, [1], out, None, 0)
    monkeypatch.setattr(plan, "SAVED_ROOT", saved)
    for r in runs:
        os.makedirs(os.path.join(saved, r.saved_name))
        os.symlink(os.path.join(out, r.name, "runs"), os.path.join(saved, r.saved_name, "runs"))
    assert runner.check(runs, [1], out)
    os.remove(runner.metrics_path(out, runs[0], 1))
    assert not runner.check(runs, [1], out)
    assert "missing pairs: 1" in capsys.readouterr().out
