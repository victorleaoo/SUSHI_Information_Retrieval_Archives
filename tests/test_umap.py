"""uAP on hand-built rankings (paper_analysis/umap_metric.py).

Usage (project root): python3 -m pytest tests/test_umap.py -q
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "paper_analysis"))
from umap_metric import ap, has_umap, uap  # noqa: E402


def test_ap_matches_hand_computation():
    # relevant at ranks 1 and 3, one relevant never retrieved: (1/1 + 2/3) / 3
    assert ap(["r1", "x", "r2", "y"], {"r1", "r2", "r3"}) == pytest.approx((1 + 2 / 3) / 3)


def test_seen_relevant_folders_are_deleted_from_the_ranking():
    # seen relevant s1 at rank 1 is removed, so unseen u1 moves from rank 2 to rank 1
    assert uap(["s1", "u1"], {"s1", "u1"}, seen={"s1"}) == pytest.approx(1.0)


def test_seen_non_relevant_folders_count_as_misses():
    # n1 has documents but is not relevant: it stays and pushes u1 to rank 2
    assert uap(["n1", "u1"], {"u1"}, seen={"n1"}) == pytest.approx(0.5)


def test_denominator_counts_unretrieved_unseen_relevant_folders():
    assert uap(["u1", "x"], {"u1", "u2"}, seen=set()) == pytest.approx(0.5)


def test_undefined_without_unseen_relevant_folders():
    assert uap(["s1", "x"], {"s1"}, seen={"s1"}) is None


def test_ranking_only_seen_relevant_scores_zero():
    # a document-only run: returns the seen relevant folder, never the unseen one
    assert uap(["s1", "n1"], {"s1", "u1"}, seen={"s1", "n1"}) == 0.0


def test_which_runs_get_umap():
    assert has_umap("W.TOFS.s---2.c", "g-")
    assert has_umap("-.----.-.e", "go") and has_umap("-.----.-.b", "gv") and has_umap("-.----.-.c", "iv")
    assert not has_umap("-.----.-.e", "g-") and not has_umap("-.----.-.b", "--") and not has_umap("-.----.-.c", "h-")
