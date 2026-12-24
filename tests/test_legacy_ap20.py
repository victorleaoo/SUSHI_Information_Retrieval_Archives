"""AP@20 / AP^u of the legacy runs (src/legacy_ap20.py): grades decoded from the stored metrics, folders placed on them.

Usage (project root): python3 -m pytest tests/test_legacy_ap20.py -q
The data tests skip when the runs are not on disk.
"""
import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "web_app"))
import legacy_ap20 as la  # noqa: E402
import utils_ap as ua  # noqa: E402

LUNA = os.path.join(ROOT, "all_runs_luna")


def _load(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as fh:
        return json.load(fh)


def test_folders_are_placed_on_the_decoded_ranks(monkeypatch):
    monkeypatch.setattr(la, "qrels", lambda: {"t": {"a": 3, "b": 3, "c": 1, "x": 0}})
    pad = lambda v: tuple(v) + (0,) * (20 - len(v))
    same, ok = la.place_folders("t", pad([3, 0, 1]), ["a", "x", "c"])
    assert ok and same[:3] == ["a", None, "c"]
    # the original ranking had the grade-3 folder second and another one fifth; "b" was not rebuilt at all
    moved, ok = la.place_folders("t", pad([0, 3, 1, 0, 3]), ["a", "x", "c"])
    assert not ok and moved[:5] == [None, "a", "c", None, "b"] and len(moved) == 20


@pytest.mark.skipif(not os.path.isdir(LUNA), reason="luna runs not on disk")
@pytest.mark.parametrize("name", ["U5.TD-.W.TOFS.s---2.c.--.-----.-", "U5.T--.C.TOFS.-.-.--.-----.-",
                                  "U5.TDN.B.TOFS.-.-.--.-----.-"])
def test_decoded_grades_are_those_of_the_saved_ranking(name):
    """Luna runs saved both the metrics and the ranking, so the decoding can be checked against the truth."""
    for seed in (1, 42, 777):
        stored = _load(LUNA, name, f"Random{seed}_TopicsFolderMetrics.json")
        run = ua.read_run(os.path.join(LUNA, name, "runs", f"Random{seed}.tsv"))
        for t in stored:
            true = [max(la.qrels()[t].get(f, 0), 0) for f in run[t]]
            assert la.decode_grades(t, stored[t]) == tuple(true + [0] * (20 - len(true)))


RUNS = la.legacy_runs() if os.path.isdir(la.LEGACY) else []


@pytest.mark.parametrize("run", RUNS, ids=[r["name"] for r in RUNS])
def test_every_legacy_run_has_its_summary(run):
    s = _load(la.LEGACY, run["name"], ua.AP_SUMMARY)
    n = 1 if run["sample"] in ("OFF", "A-") else 30
    assert len(s["seeds"]) == n and s["has_uap"] == (run["sample"] != "A-")
    for key, d in s["seeds"].items():
        path = os.path.join(la.LEGACY, run["name"], f"{key}_TopicsFolderMetrics.json")
        if not os.path.exists(path):
            pytest.skip("per-seed metric files not on disk")
        stored = _load(path)
        for t, a in zip(ua.QRELS_TOPICS, d["ap"]):
            # the stored `map` is over the full ranking, so it can only add to AP@20
            assert a <= (stored[t]["map"] if t in stored else 0.0) + 1e-6
