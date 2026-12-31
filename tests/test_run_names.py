"""Six-element run names (src/run_names.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from run_names import (evia_config, folder_name, four_char_propagation, legacy_to_evia, llm_to_six,  # noqa: E402
                       nine_part, not_covered_group, parse_six, FOLDER_LETTER, QUERY_LETTERS, run_name, six_name)


@pytest.mark.parametrize("old, new", [
    ("U5.TD-.W.TOFS.s---2.c.gv.--G-P.-", "U5.TD-GP.W.TOVS.s--2.vc"),
    ("U5.TD-.W.TOFS.s---2.c.--.-----.-", "U5.TD---.W.TOFS.s--2.fc"),
    ("U5.T--.W.TOFS.-.-.go.-F---.-", "U5.T--F-.W.TODS.----.--"),
    ("K5.TDN.-.----.-.b.iv.--GI-.-", "K5.TDNI-.-.----.----.jb"),
    ("U5.T--.B.--F-.-.-.f-.-F--A.-", "U5.T--FA.B.--L-.----.--"),
    ("U5.T--.-.----.-.x1.a-.-----.-", "U5.T----.-.----.----.ax"),
])
def test_llm_names(old, new):
    assert llm_to_six(old) == new


@pytest.mark.parametrize("old", ["U5.T--.-.----.-.b.--.HF---.-", "U5.T--.-.----.-.b.--.H----.-",
                                 "U5.T--.-.----.-.b.--.-F-M-.-"])
def test_runs_outside_the_paper_have_no_new_name(old):
    with pytest.raises(ValueError):
        llm_to_six(old)


def test_propagation_and_legacy_names():
    assert [four_char_propagation(x) for x in ("-", "s---2", "mx--2", "--x-2", "-sx-2", "---d2", "m---1")] == [
        "----", "s--2", "mx-2", "-x-2", "sx-2", "--d2", "m--1"]
    with pytest.raises(ValueError):
        four_char_propagation("ms--2")
    assert legacy_to_evia("U5.TD-.V.TOFS.mx--2.b.OfficialECF") == "U5.TD-.V.TOFS.mx-2.b.OfficialECF"


def test_round_trip():
    for table in FOLDER_LETTER:
        for column, query_set in QUERY_LETTERS:
            p = parse_six(six_name("U5", "TD-", "W.TOFS.s---2.c", table, column, query_set))
            assert (p["doc_table"], p["allfl_table"], p["column"], p["query_set"]) == (table, table, column, query_set)
    assert parse_six("U5.TD-.W.TOFS.s--2.c") is None                  # an EVIA name
    assert parse_six("U5.TD-.W.TOFS.s---2.c.gv.--G-P.-") is None      # an old name


def test_folder_name_and_key_are_inverse():
    for table in FOLDER_LETTER:
        for config in ("W.TOFS.s---2.c", "-.----.-.b", "B.--F-.-.-", "W.TOFS.s---2.-", "-.----.-.y1",
                       "W.TOFS.s---2.z1", "W.TOFS.s---2.b1"):
            for column, query_set in QUERY_LETTERS:
                name = run_name("K5", "T--", config, table, column, query_set)
                assert parse_six(name) and folder_name(nine_part(name)) == name
    assert nine_part("U5.TD-GP.W.TOVS.s--2.vc") == "U5.TD-.W.TOFS.s---2.c.gv.--G-P.-"
    assert nine_part("U5.TD-.W.TOFS.s--2.c") is None and nine_part("U5.TD-.W.TOFS.-.-.OfficialECF") is None
    assert run_name("U5", "T--", "-.----.-.b", "PLAIN", "DOC") == "U5.T--.-.----.-.b.--.H----.-"   # no new name
    assert evia_config("W.TOFS.s---2.c") == evia_config("W.TOFS.s--2.c") == "W.TOFS.s--2.c"


@pytest.mark.parametrize("key, group", [
    ("U5.T--.-.----.-.b.--.HF---.-", "hyde"), ("U5.T--.-.----.-.b.--.HF-M-.-", "handbook"),
    ("U5.T--.-.----.-.b.--.-----.R", None), ("U5.T--.-.----.-.x1.a-.-----.-", None),
    ("U5.T--.W.TOFS.s---2.c1.a-.-----.-", "equal_weight_fusion"),
    ("U5.T--.-.----.-.n1.g-.-----.-", "colbert_embeddings_fusion"), ("U5.T--.W.TOFS.s---2.c.g-.HF---.R", "hyde"),
    ("U5.TD-.W.TOFS.s---2.c.gv.--G-P.-", None),
])
def test_runs_set_aside(key, group):
    assert not_covered_group(key) == group


def test_c1_does_not_take_the_name_of_c():
    assert run_name("U5", "TD-", "W.TOFS.s---2.c", "FLAUG", "BASE") == "U5.TD---.W.TOGS.s--2.gc"
    assert run_name("U5", "TD-", "W.TOFS.s---2.c1", "FLAUG", "BASE") == "U5.TD-.W.TOFS.s---2.c1.g-.-----.-"
    assert run_name("U5", "TD-", "W.TOFS.s---2.e1", "FLAUG", "BASE") == "U5.TD---.W.TOGS.s--2.ge"


def test_reranked_run_is_its_first_stage_plus_r():
    key = "U5.TD-.W.TOFS.s---2.c.g-.-----.R"
    assert folder_name(key) == "U5.TD---.W.TOGS.s--2.gc.R" and nine_part("U5.TD---.W.TOGS.s--2.gc.R") == key

# ── the current names (Table tab:runkey, 2026-12-30) ─────────────────────────
def test_every_tuned_run_has_a_current_name():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from run_names import doc_letter, parse_run
    from src.dspy_experiments.tuned import plan
    for r in plan.select([1, 3], [1, 2, 3]):
        p = parse_run(r.name)
        text = r.text or r.docs.lower()
        assert (p["query"], p["propagation"], p["text"], p["ranker"]) == (r.query, r.propagation, text, r.ranker or "-")
        assert p["docs"] == ("W.TO*S" if r.docs else "-") and nine_part(r.name) is None
        assert r.docs is None or r.name.split(".")[3][2] == doc_letter(text)


@pytest.mark.parametrize("name", ["U5.TD-GP.W.TOVS.s--2.vc", "U5.TD-.W.TOFS.s--2.c", "U5.TD-G.W.TODS.s--2.ne",
                                  "U5.TD-G.W.TOGS.s--2.de", "U5.TD--.W.TOFS.s--4.--", "U5.TD--.W.TOFS.sn-2.--"])
def test_other_names_are_not_current(name):
    from run_names import parse_run
    assert parse_run(name) is None


def test_parts_of_a_current_name():
    from run_names import parse_run
    assert parse_run("U5.TD-G.W.TONS.s--2.ne") == {"sample": "U5", "qf": "TD-", "query": "G", "docs": "W.TO*S",
                                                   "propagation": "s--2", "text": "n", "ranker": "e"}
    assert parse_run("K5.TDN-.B.T---.----.--") == {"sample": "K5", "qf": "TDN", "query": "-", "docs": "B.T---",
                                                   "propagation": "----", "text": "-", "ranker": "-"}
