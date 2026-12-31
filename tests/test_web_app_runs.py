"""The runs in the web app: the filters reach every run, and the summary files that go to git agree with the full results.

Usage (project root): python3 -m pytest tests/test_web_app_runs.py -q
The full results (Random<seed>_TopicsFolderMetrics.json, runs/*.tsv) are not in git: without them, those tests skip.
"""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "web_app"), os.path.join(ROOT, "src")]
import llm_registry as reg  # noqa: E402
import run_picker as rp  # noqa: E402
import utils_ap as ua  # noqa: E402
import utils_runs as ur  # noqa: E402

RUNS = ur.scan_runs()
SAMPLE_RUNS = [
    "U5.TD-G.W.TONS.s--2.ne",    # both searches, `N` in element 4
    "U5.T--R.W.TODS.n--1.--",    # training document search alone
    "U5.TD-W.-.----.----.jy",    # folder label search, a text per sample
    "U5.T---.-.----.----.gb",    # folder label search, one ranking for every sample
    "U5.TD--.W.TOFS.s--2.fc",    # copied from the runs before the tuning
]


def _load(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as f:
        return json.load(f)


def test_every_planned_run_is_in_the_app():
    from src.dspy_experiments.tuned import plan
    planned = {r.name for r in plan.select([1, 3], [1, 2, 3])}
    prior_best = {f"U5.{qt}{q}.W.TOFS.s--2.fc" for qt in ("T--", "TD-") for q in "-RGW"}
    assert {n for n, i in RUNS.items() if i.family == "luna"} == planned | prior_best
    assert reg.check_registry(RUNS) == []


def test_the_filters_reach_every_run():
    """The values of all filters together belong to one run only, and every value has a label."""
    for family in ("legacy", "luna"):
        slots = rp.slots_for(family)
        runs = [i for i in RUNS.values() if i.family == family]
        assert len({tuple(rp.slot_value(i, s) for s in slots) for i in runs}) == len(runs)
    for name in SAMPLE_RUNS + ["U5.TD-.W.TOFS.s--2.c", "U5.TD-.B.TOFS.----.-.OfficialECF"]:
        chosen = {s: rp.slot_value(RUNS[name], s) for s in rp.slots_for(RUNS[name].family)}
        assert rp.filter_chain(RUNS, chosen)[1] == [name]
    assert rp.format_value("docs", "W.TO*S") == "BM25F + ColBERT + Embeddings (W.TO*S)"
    assert rp.format_value("propagation", "n--1") == "Same SNC, else similar SNC, else same box, rank ≥ 1 (n--1)"
    assert rp.format_value("text", "m") == "Gist label + own + same SNC (m)" and rp.format_value("ranker", "-") == "Not used (--)"


@pytest.mark.parametrize("name", SAMPLE_RUNS)
def test_summaries_are_current(name):
    path = RUNS[name].path
    if not os.path.isdir(os.path.join(path, "runs")):
        pytest.skip("full results not on disk")
    fresh, stored = ua.run_summary(path, name, ua.load_qrels(), ua.SeenCache()), ua.read_summary(path)
    assert list(fresh["seeds"]) == list(stored["seeds"])
    for seed, metrics in fresh["seeds"].items():
        for m, values in metrics.items():
            a, b = (np.array([np.nan if x is None else x for x in v], dtype=float) for v in (values, stored["seeds"][seed][m]))
            assert np.allclose(a, b, atol=1e-6, equal_nan=True)
    files = ur._seed_files(path) or [os.path.join(path, "AllFolderLabel_TopicsFolderMetrics.json")]
    per_sample = np.array([ur._topic_vector(f) for f in files])
    if len(files) > 1:                                               # seed_ndcg5.json, the only one a clone has
        assert np.array_equal(np.array([ur._read_seed_summary(path)[os.path.basename(f).split("_")[0]] for f in files],
                                       dtype=float), per_sample, equal_nan=True)
    means = _load(path, "topics_mean_margin.json")
    assert np.allclose([means[t][1] for t in ur.TOPIC_KEYS], np.nan_to_num(per_sample).mean(axis=0))


@pytest.mark.parametrize("name", SAMPLE_RUNS)
def test_info_agrees_with_the_name(name):
    info, slots = ur.load_info_json(name), RUNS[name].slots
    assert info["name"] == name and info["query"] == slots["query"] and info["propagation"] == slots["propagation"]
    assert (info["folder_text"] or "-", info["ranker"] or "-") == (slots["text"] if slots["ranker"] != "-" else "-", slots["ranker"])
    assert (info["document_text"] or "-") == name.split(".")[3][2]
