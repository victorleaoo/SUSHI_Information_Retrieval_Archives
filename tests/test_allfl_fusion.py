"""Equal-weight fusion of ALLFL rankers (src/allfl_fusion.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from allfl_fusion import ALLFL_FUSIONS, allfl_components, fuse_allfl  # noqa: E402


def test_codes():
    assert {k: set(v) for k, v in ALLFL_FUSIONS.items()} == {
        "x1": {"b", "c"}, "y1": {"b", "e"}, "z1": {"b", "c", "e"}, "n1": {"c", "e"}}
    assert allfl_components("n1") == "ce" and allfl_components("b") == "b"


def test_scores_are_unweighted_reciprocal_ranks():
    # p: 1 + 1/3, q: 1/2 + 1/2, r: 1/3 + 1 -> p and r tie and lead, s is only in one list (1/4)
    assert fuse_allfl({"b": ["p", "q", "r", "s"], "c": ["r", "q", "p"]}) == ["p", "r", "q", "s"]


@pytest.mark.parametrize("keys, winner", [("be", "e"), ("ce", "e"), ("bc", "b")])
def test_tie_goes_to_embeddings_then_bm25(keys, winner):
    lists = {k: (["win", "lose"] if k == winner else ["lose", "win"]) for k in keys}
    assert fuse_allfl(lists) == ["win", "lose"]
    assert fuse_allfl(dict(reversed(lists.items()))) == ["win", "lose"]  # not the order the lists come in


def test_three_way_tie_ignores_float_noise():
    # both score 1/1 + 1/3 + 1/7 with the ranks in another order; Embeddings has "win" first
    def ranking(win, lose):
        out = [f"x{i}" for i in range(7)]
        out[win - 1], out[lose - 1] = "win", "lose"
        return out
    fused = fuse_allfl({"b": ranking(7, 1), "c": ranking(3, 7), "e": ranking(1, 3)})
    assert fused.index("win") < fused.index("lose")


def test_folder_missing_from_a_ranker_is_last_for_it():
    # a: BM25 rank 1 only; z: ColBERT rank 1 only -> tie, BM25 decides
    assert fuse_allfl({"b": ["a"], "c": ["z"]}) == ["a", "z"]
    assert fuse_allfl({"b": [], "e": ["m", "n"]}) == ["m", "n"]


def test_w_fusion_tie_goes_to_the_document_side():
    pytest.importorskip("pyterrier")
    cwd = os.getcwd()
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # run_generator reads from src/
    try:
        from hybrid_models import perform_hybrid_fusion
    finally:
        os.chdir(cwd)

    def ranked(**at):  # 12 folders with the named ones at the given ranks
        out = [f"x{i}" for i in range(12)]
        for name, rank in at.items():
            out[rank - 1] = name
        return [{"Id": "t", "RankedList": out}]
    # 1/3 + 1/4 and 1/12 + 1/2 are equal but not in floating point; the document side has "win" higher
    docs, allfl = ranked(win=3, lose=12), ranked(win=4, lose=2)
    fused = perform_hybrid_fusion(docs, allfl, weight_b=1.0, digits=12)[0]["RankedList"]
    assert fused.index("win") < fused.index("lose")
