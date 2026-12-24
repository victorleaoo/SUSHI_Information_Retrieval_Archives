"""MAP@20 / MAP^u in the web app: seed_ap20.json summaries (web_app/utils_ap.py) and the metric-aware
randomization test (web_app/utils_stats.compare_runs) agree with paper_analysis/umap_metric.py.

Usage (project root): python3 -m pytest tests/test_ap_summary.py -q
The data tests skip when the luna runs or the paper's per-topic file are not on disk.
"""
import gzip
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "web_app"))
sys.path.insert(0, os.path.join(ROOT, "paper_analysis"))
import umap_metric as um  # noqa: E402
import utils_ap as ua  # noqa: E402
import utils_stats as us  # noqa: E402

RUNS = os.path.join(ROOT, "all_runs_luna")
PAPER = os.path.join(ROOT, "paper_analysis", "umap", "umap_per_topic.json.gz")
SAMPLE_RUNS = [
    "U5.TD-.W.TOFS.s---2.c.--.-----.-",   # doc-side, per-seed rankings
    "U5.T--.-.----.-.e.gv.-----.-",       # ALLFL, folder text from the sample: has AP^u
    "U5.T--.-.----.-.b.g-.-----.-",       # ALLFL, sample-blind: one ranking, AP^u against each sample
    "K5.TD-.-.----.-.b.gv.-----.-",       # uneven sample
]
needs_data = pytest.mark.skipif(not (os.path.isdir(RUNS) and os.path.exists(PAPER)),
                                reason="luna runs or paper per-topic file not on disk")


def _vec(rows):
    return np.array([np.nan if x is None else x for x in rows], dtype=float)


# ── toy data ─────────────────────────────────────────────────────────────────
def test_mean_margin_matches_the_evaluator():
    from scipy import stats as sps
    v = [0.2, 0.4, 0.3, 0.5]
    mean, margin = us.mean_margin(v)
    expected = sps.t.interval(0.95, df=3, loc=np.mean(v), scale=sps.sem(v))[1] - np.mean(v)
    assert mean == pytest.approx(0.35) and margin == pytest.approx(expected)
    assert us.mean_margin([0.0, 0.0, 0.0]) == (0.0, 0.0)          # mean 0: no interval (src/evaluator.py)
    assert us.mean_margin([0.3]) == (0.3, 0.0)                    # one value: no interval
    assert us.mean_margin([0.2, np.nan, 0.4])[0] == pytest.approx(0.3)   # undefined pairs ignored


def test_only_pairs_defined_in_both_runs_count(monkeypatch):
    nan = np.nan
    data = {   # 2 seeds x 3 topics (the 45 are padded with nan, i.e. undefined)
        "a": {"Random1": [0.5, nan, 0.2], "Random2": [0.3, 0.4, nan]},
        "b": {"Random1": [0.1, 0.9, 0.2], "Random2": [nan, 0.2, nan]},
    }
    pad = lambda v: np.array(v + [nan] * 42)
    monkeypatch.setattr(us.ur, "seed_metric_values",
                        lambda path, metric="ndcg": {s: pad(v) for s, v in data[path].items()})
    r = us.compare_runs("a", "b", "mapu")
    # T1: only seed 1 in both (0.5 vs 0.1); T2: only seed 2 (0.4 vs 0.2); T3: seed 1 (0.2 vs 0.2); others drop
    assert r["topics"] == ["T1", "T2", "T3"]
    assert r["mean_a"] == pytest.approx((0.5 + 0.4 + 0.2) / 3)
    assert r["mean_b"] == pytest.approx((0.1 + 0.2 + 0.2) / 3)
    assert (r["topics_a_better"], r["topics_equal"], r["topics_b_better"]) == (2, 1, 0)
    # per seed, over the topics defined in both: seed 1 T1, T3 (0.35 vs 0.15); seed 2 T2 (0.4 vs 0.2)
    assert (r["seeds_a_better"], r["seeds_b_better"]) == (2, 0)


def test_seed_independent_ap_run_is_repeated_against_a_varying_one(monkeypatch):
    data = {"fixed": {"AllFolderLabel": [0.5] * 45},
            "vary": {"Random1": [0.4] * 45, "Random2": [0.6] * 45, "Random3": [0.2] * 45}}
    monkeypatch.setattr(us.ur, "seed_metric_values",
                        lambda path, metric="ndcg": {s: np.array(v) for s, v in data[path].items()})
    r = us.compare_runs("fixed", "vary", "map")
    assert r["n_seeds"] == 3 and r["diff"] == pytest.approx(0.5 - 0.4)
    assert (r["seeds_a_better"], r["seeds_b_better"]) == (2, 1)


# ── real runs ────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def paper():
    with gzip.open(PAPER, "rt") as fh:
        return json.load(fh)["runs"]


@needs_data
@pytest.mark.parametrize("name", SAMPLE_RUNS)
def test_summary_reproduces_the_paper_values(name, paper):
    ref = paper[name]
    got = ua.run_summary(os.path.join(RUNS, name), name, ua.load_qrels(), ua.SeenCache())
    assert got["has_uap"] and ref["uap"] is not None
    single = got["seeds"].pop(ua.SINGLE, None)     # one ranking: AP once, repeated by the paper for every seed
    assert list(got["seeds"]) == [f"Random{s}" for s in ref["seeds"]]
    for i, d in enumerate(got["seeds"].values()):
        assert ("ap" in d) == (single is None)
        for m in ("ap", "uap"):
            a, b = _vec(d[m] if m in d else single[m]), _vec(ref[m][i])
            assert np.array_equal(np.isnan(a), np.isnan(b))
            assert np.nanmax(np.abs(a - b)) < 1e-5 + 1e-12   # paper file rounds to 5 decimals


@needs_data
@pytest.mark.parametrize("name", SAMPLE_RUNS)
def test_stored_summary_is_current(name):
    stored = ua.read_summary(os.path.join(RUNS, name))
    fresh = ua.run_summary(os.path.join(RUNS, name), name, ua.load_qrels(), ua.SeenCache())
    assert stored is not None and list(stored["seeds"]) == list(fresh["seeds"])
    for k in fresh["seeds"]:
        for m, vals in fresh["seeds"][k].items():
            a, b = _vec(stored["seeds"][k][m]), _vec(vals)
            assert np.array_equal(np.isnan(a), np.isnan(b)) and np.nanmax(np.abs(a - b)) < 1e-6


@needs_data
def test_sample_blind_allfl_run_has_one_map_and_a_mapu_per_seed():
    path = os.path.join(RUNS, "U5.T--.-.----.-.b.p-.-----.-")
    assert list(us.ur.seed_metric_values(path, "map")) == [ua.SINGLE]
    assert len(us.ur.seed_metric_values(path, "mapu")) == 30


@needs_data
def test_test_matches_the_paper_for_g_minus_vs_no_llm():
    """TD, W.TOFS.s---2.c: g- vs -- (paper_analysis/umap/umap.md)."""
    a, b = "U5.TD-.W.TOFS.s---2.c.g-.-----.-", "U5.TD-.W.TOFS.s---2.c.--.-----.-"
    rel, seen = um.load_qrels(), {}
    seeds = um.seeds_of(os.path.join(RUNS, b))
    ra, rb = um.compute_run(a, rel, seen, seeds), um.compute_run(b, rel, seen, seeds)
    va, vb = um.topic_vectors(ra, rb)
    expected = us.randomization_p_value(va["umap"] - vb["umap"])

    got = us.compare_runs(os.path.join(RUNS, a), os.path.join(RUNS, b), "mapu")
    assert got["n_topics"] == len(va["umap"]) == 43
    assert got["mean_a"] == pytest.approx(va["umap"].mean(), abs=1e-6)
    assert got["mean_b"] == pytest.approx(vb["umap"].mean(), abs=1e-6)
    assert got["p_value"] == pytest.approx(expected["p_value"], abs=2e-5)
    assert got["significant"]

    got_map = us.compare_runs(os.path.join(RUNS, a), os.path.join(RUNS, b), "map")
    assert got_map["n_topics"] == 45
    assert got_map["mean_a"] == pytest.approx(np.nanmean(ra["ap"], axis=0).mean(), abs=1e-6)
    assert got_map["mean_b"] == pytest.approx(np.nanmean(rb["ap"], axis=0).mean(), abs=1e-6)
