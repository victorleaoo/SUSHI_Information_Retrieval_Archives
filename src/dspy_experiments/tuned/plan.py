"""What the tuned runs are (reports/tuned_runs_plan.md): texts, queries, propagation variants, names and the run list.

No models and no data here, so `python3 -m src.dspy_experiments.tuned.runs list` and the unit tests are instant.
"""
import json
import os
from dataclasses import dataclass
from typing import Optional

from src.run_names import doc_letter

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
TUNING_DIR = os.path.join(PROJECT_ROOT, "data", "tuning_gist")
WEIGHTS_PATH = os.path.join(TUNING_DIR, "weights.json")
RUNS_ROOT = os.path.join(PROJECT_ROOT, "all_runs_luna")             # all_runs_luna_tuned/ until 2026-12-30
SAVED_ROOT = os.path.join(PROJECT_ROOT, "all_runs_luna_untuned")    # the runs with the EVIA weights

OPT_SEEDS = (7, 13, 21, 56, 88)  # the GEPA optimization samples: never reported

# Folder texts, by their letter in element 6. The four below `BORROWS` come from the stored `n` text (hw FL-ev): a folder
# with its own documents always uses it; a folder without them uses it if its documents were borrowed from one of the
# listed groups, and the `g` text otherwise. No LLM call.
TEXTS = "fgdnwjms"
BORROWS = {"d": (), "m": ("same_snc",), "s": ("same_snc", "similar_snc"), "n": ("same_snc", "similar_snc", "same_box")}
SAMPLE_FREE = "fgw"  # the text does not depend on the sample: folder label search alone has one ranking
# The text searched in the sampled documents: they belong to folders with documents, so every borrowing rule gives the `d`
# text there. Only the name tells `n` apart (doc_letter): element 4 is `N` with `n`, as in the paper's table.
DOC_LETTER = {"f": "F", "g": "G", "w": "W", "j": "J", **{t: "D" for t in BORROWS}}

# Letter of element 2 -> (query variant, query set) of running_experiments
QUERIES = {"-": (None, "hw"), "R": ("FL", "hw"), "G": ("CT", "hw"), "W": ("CT", "web")}
QUERY_TYPES = {"T": "T--", "TD": "TD-"}
RANKERS = "bcey"
# b + e always weigh the same, as in the saved `y` runs: never tuned. Ranker -> the key running_experiments knows it by.
RANKER_KEY = {"b": "b", "c": "c", "e": "e", "y": "y1"}

# Propagation: letter -> (code of element 5 without the rank, technique of RunGenerator.produce_expansion_results)
RELATIONS = {"m": ("m--", "same_snc"), "s": ("s--", "similar_snc"), "x": ("-x-", "same_box"), "n": ("n--", "near")}
NEAR_ORDER = ("same snc", "similar snc", "same box")
MAX_RANKS = (1, 2, 3)
BLOCK3_RANKERS = "bey"

# Final weight of folder label search with the plain label, as in the EVIA runs: never tuned.
PLAIN_FINAL = 0.65


@dataclass(frozen=True)
class Run:
    qt: str                          # T | TD
    query: str                       # key of QUERIES
    docs: Optional[str] = None       # text searched in the documents (F G D W J), None = no training document search
    relation: Optional[str] = None   # key of RELATIONS
    rank: int = 0
    text: Optional[str] = None       # element 6's folder text, None = no folder label search
    ranker: Optional[str] = None     # b c e y

    @property
    def propagation(self):
        return f"{RELATIONS[self.relation][0]}{self.rank}" if self.relation else "----"

    @property
    def docs_letter(self):
        """Element 4's letter: `docs`, or N in a run with the `n` text. None = no training document search."""
        return doc_letter(self.text) if self.docs and self.text else self.docs

    @property
    def name(self):
        """The six-element name of the paper's table, e.g. U5.TD-G.W.TONS.s--2.ne."""
        scoring, fields = ("W", f"TO{self.docs_letter}S") if self.docs else ("-", "----")
        return f"U5.{QUERY_TYPES[self.qt]}{self.query}.{scoring}.{fields}.{self.propagation}." \
               f"{self.text + self.ranker if self.text else '--'}"

    @property
    def one_ranking(self):
        """True when the ranking is the same for every sample."""
        return self.docs is None and self.text in SAMPLE_FREE

    @property
    def saved_name(self):
        """Name in all_runs_luna_untuned/ of the same run, when no tuned weight reaches it; else None. Used as a check."""
        query = {"-": "--", "R": "F-", "G": "G-", "W": "I-"}[self.query]
        head = f"U5.{QUERY_TYPES[self.qt]}{query}"
        if self.docs is None:
            text = {"n": "v", "w": "i"}.get(self.text, self.text)
            return f"{head}.-.----.----.{text}{self.ranker}" if self.text in "fgdnwj" else None
        if self.docs == "F" and self.propagation in ("----", "s--2") and self.ranker in (None, "c"):
            return f"{head}.W.TOFS.{self.propagation}.{'fc' if self.ranker else '--'}"
        return None


def _queries():
    return [(qt, q) for qt in QUERY_TYPES for q in QUERIES]


def block1():
    """Questions 1 and 2: every text and query, no propagation."""
    runs = [Run(qt, q, text=t, ranker=r) for qt, q in _queries() for t in TEXTS for r in RANKERS]
    runs += [Run(qt, q, docs=d) for qt, q in _queries() for d in dict.fromkeys(DOC_LETTER[t] for t in TEXTS)]
    runs += [Run(qt, q, docs=DOC_LETTER[t], text=t, ranker=r) for qt, q in _queries() for t in TEXTS for r in RANKERS]
    return runs


def block3(ranks):
    """Question 3: every propagation variant and text, without ColBERT in folder label search."""
    runs = []
    for qt, q in _queries():
        for rel in RELATIONS:
            for k in ranks:
                runs += [Run(qt, q, d, rel, k) for d in dict.fromkeys(DOC_LETTER[t] for t in TEXTS)]
                runs += [Run(qt, q, DOC_LETTER[t], rel, k, t, r) for t in TEXTS for r in BLOCK3_RANKERS]
    return runs


def select(blocks, ranks):
    runs = (block1() if 1 in blocks else []) + (block3(ranks) if 3 in blocks else [])
    assert len({r.name for r in runs}) == len(runs), "two runs share a name"
    return runs


def borrowed_text(text, n_folders, g_folders):
    """{folder: record} of one of the BORROWS texts, from one sample's stored `n` records and the `g` records."""
    allowed = {"own", *BORROWS[text]}
    return {f: rec if rec.get("evidence_source") in allowed else g_folders[f] for f, rec in n_folders.items()}


def add_near(relations):
    """Adds the relation that copies the borrowing order to RunGenerator's relations: per folder, all documents of the
    first group that has any (same SNC, then similar SNC, then same box)."""
    for rel in relations.values():
        rel["near"] = next((rel[k] for k in NEAR_ORDER if rel[k]), [])
    return relations


def load_weights():
    if not os.path.isfile(WEIGHTS_PATH):
        raise SystemExit(f"{WEIGHTS_PATH} does not exist: run the tuning first (reports/tuned_runs_plan.md)")
    with open(WEIGHTS_PATH, encoding="utf-8") as f:
        return json.load(f)


def final_weight(run, tuned):
    """Weight of folder label search against document search (1): EVIA's for the plain label, else the tuned one of the
    ranker. None for a run that uses only one of the two searches."""
    if not (run.docs and run.text):
        return None
    return PLAIN_FINAL if run.text == "f" else tuned["final"][run.ranker]
