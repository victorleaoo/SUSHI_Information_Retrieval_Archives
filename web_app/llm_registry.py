"""
llm_registry.py
---------------
Plain-language names for every run-name slot value (used by the run picker and run card), and one Strategy
entry per LLM experiment (used by the 🤖 LLM Experiments page). All page content comes from here; prompts and
examples themselves are read at runtime by utils_llm.py.

Sources: reports/run_catalog.md §1-§5, src/dspy_experiments/running_experiments.py.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
if os.path.abspath(_SRC) not in sys.path:
    sys.path.insert(0, os.path.abspath(_SRC))
import run_names as rn  # noqa: E402

# ──────────────────────────────────────────────────────────────────────────────
# Slot labels (picker + run card)
# ──────────────────────────────────────────────────────────────────────────────
FAMILY = {"legacy": "Baselines (no LLM)", "luna": "LLM experiments (GPT-6-luna)"}

QF = {"T--": "Title", "TD-": "Title + description", "TDN": "Title + description + narrative"}

SAMPLE = {
    "U5": "uniform sample, 5 docs/box", "U1": "uniform, 1 doc/box", "U2": "uniform, 2 docs/box",
    "U3": "uniform, 3 docs/box", "U4": "uniform, 4 docs/box", "K5": "uneven sample", "A-": "all documents (oracle)",
}

# Retrieval config (run-name elements 3-6 without the folder text; the runner's key) -> label. The label names the scorer, expansion and ALLFL partner
# only: the fields and the sample are read from the code / the Sample selector.
_SCORING = {
    "B": "BM25", "L": "BM25F tuned", "C": "ColBERT", "E": "Embeddings", "W": "RRF(3)",
    "Z": "RRF(BM25F, Emb, ColBERT)", "V": "RRF(BM25F tuned, ColBERT)", "X": "RRF(BM25F, ColBERT)",
    "Y": "RRF(BM25F, Emb)",
}
_EXP_REL = {"m": "same SNC", "s": "similar SNC", "x": "same box", "d": "close date"}
_PARTNER = {"b": "ALLFL BM25", "c": "ALLFL ColBERT", "e": "ALLFL Embeddings",
            "x": "ALLFL BM25+ColBERT (weights 1 / 0.65)", "y": "ALLFL BM25+Emb (weights 1 / 0.65)",
            "z": "ALLFL BM25+Emb+ColBERT (weights 1 / 0.65 / 0.65)",
            # 1 = every list weighs 1.0 (reports/allfl_fusion_runs.md). Only this key has the 1: the run name drops it
            "b1": "ALLFL BM25 (weight 1)", "c1": "ALLFL ColBERT (weight 1)", "e1": "ALLFL Embeddings (weight 1)",
            "x1": "ALLFL BM25+ColBERT (equal weights)", "y1": "ALLFL BM25+Emb (equal weights)",
            "z1": "ALLFL BM25+Emb+ColBERT (equal weights)"}

# Picker order of the retrieval configs; anything missing sorts after these, alphabetically.
CONFIG_ORDER = [
    "W.TOFS.s---2.c", "W.TOFS.s---2.b1", "W.TOFS.s---2.c1", "W.TOFS.s---2.e1", "W.TOFS.s---2.x1",
    "W.TOFS.s---2.y1", "W.TOFS.s---2.z1", "W.TOFS.s---2.-", "W.TOFS.-.c", "W.TOFS.-.-", "B.TOFS.-.-", "C.TOFS.-.-", "E.TOFS.-.-", "B.--F-.-.-",
    "-.----.-.b", "-.----.-.c", "-.----.-.e", "-.----.-.x1", "-.----.-.y1", "-.----.-.z1",
    "-.----.-.x", "-.----.-.y", "-.----.-.z",
]


def describe_config(config: Optional[str]) -> str:
    """Plain-language label for a retrieval config, e.g. 'W.TOFS.s---2.c' or 'W.TOFS.s--2.c' ->
    'RRF(3) + similar SNC k=2 + ALLFL ColBERT (weight 0.65)'."""
    if not config:
        return "—"
    try:
        scoring, _fields, exp, partner = config.split(".")
    except ValueError:
        return config
    if scoring == "-":
        return _PARTNER.get(partner, f"ALLFL {partner}")
    text = _SCORING.get(scoring, scoring)
    if exp.strip("-"):
        rels = [_EXP_REL[c] for c in exp[:-1] if c in _EXP_REL]
        text += f" + {' & '.join(rels)} k={exp[-1]}"
    if partner != "-":
        text += f" + {_PARTNER.get(partner, partner)}" + (" (weight 0.65)" if partner in ("b", "c", "e") else "")
    return text


# Keys are the internal codes (info.json, data paths); the run name shows rn's single-character codes.
TABLE = {"PLAIN": "Folder label only", "FLAUG": "Gist",
         "FLEV": "Gist using docs (evidence)", "FLEVOWN": "Gist using own docs",
         "FW": "Gist using internet notes", "FWEV": "Gist using docs and notes",
         "FLOPTCV": "Gist, held-out GEPA", "FLOPTALL": "Gist, GEPA on all topics",
         "FDQ": "Doc2Query headings", "FDQK": "Headings, keywords",
         "FDQF": "Headings, facet list", "FDQKF": "Headings, keywords, facets",
         None: "— (no LLM)"}
COLUMN = {"BASE": "Plain query", "DOC": "+ HyDE", "FL": "+ Filing",
          "DOCFL": "+ HyDE + Filing", "CT": "+ topic gist", None: "— (no LLM)"}
QUERY_SET = {"hw": "Hand-written prompts", "QWEB": "Hand-written + internet notes",
             "QHB": "Hand-written + records handbook entries",
             "QCV": "GEPA (held-out)", "QALL": "GEPA (all topics)", None: "—"}
RERANKER = {None: "None", "RRN": "LLM listwise rerank of the top 20"}

# Internal code -> what the run name shows for it: the folder text's letter (lowercase, as the paper calls it), the two
# query-text characters of element 2, or its prompt character. Texts outside the paper's notation (HyDE, handbook,
# reranking) keep the code of the former notation.
NAME_CODE = {
    "table": {t: letter.lower() for t, letter in rn.FOLDER_LETTER.items()},
    "column": {c: rn.QUERY_LETTERS.get((c, "hw"), code + "--") for c, code in rn.QUERY_TEXT_CODE.items()},
    "query_set": {"hw": "-", "QCV": "P", "QALL": "A", "QWEB": "I-", "QHB": "-F-M-"},
    "reranker": rn.RERANK_CODE,
}


_QUERY_PROMPT_SHORT = {"hw": "", "QWEB": "internet notes", "QHB": "handbook", "QCV": "GEPA held-out",
                       "QALL": "GEPA all topics",
                       None: ""}


def query_text_code(column, query_set) -> str:
    """The query-text characters of element 2 for a (column, query_set) pair: ('CT', 'QCV') -> 'GP'."""
    return rn.QUERY_LETTERS.get((column, query_set or "hw")) or (
        rn.QUERY_TEXT_CODE.get(column, "---") + rn.QUERY_PROMPT_CODE.get(query_set or "hw", "--"))


def config_code(config: Optional[str], family: str, table: Optional[str] = "PLAIN") -> str:
    """Elements 3-6 of the run name: ('W.TOFS.s---2.c', 'luna', 'FLEV') -> 'W.TOVS.s--2.vc'. The runs without LLM
    have no folder text in element 6: 'W.TOFS.s--2.c'."""
    if not config:
        return "—"
    if family == "legacy":
        return rn.evia_config(config)
    return ".".join(rn.six_name("U5", "T--", config, table or "PLAIN", "BASE").split(".")[2:])


def describe_query_text(column, query_set) -> str:
    """Label of the LLM query text as one choice: ('CT', 'QCV') -> '+ gist, GEPA held-out'."""
    label = COLUMN.get(column, column)
    prompt = _QUERY_PROMPT_SHORT.get(query_set, query_set)
    return f"{label}, {prompt}" if prompt else label


def name_code(slot: str, value) -> Optional[str]:
    """The run-name code of an internal slot value: name_code('table', 'FLEV') -> 'v'."""
    return NAME_CODE.get(slot, {}).get(value)
PROTOCOL = {"30 seeds": "30 random seeds", "OfficialECF": "NTCIR-18 official ECF (3 fixed sets)",
            "ALLFL": "seed-independent (ALLFL)"}

SLOT_LABELS = {"table": TABLE, "column": COLUMN, "query_set": QUERY_SET, "reranker": RERANKER}

RUN_NAME_EXAMPLE = "U5.TD-GP.W.TOVS.s--2.vc"

RUN_NAME_GUIDE = """\
A run name has **6 dot-separated elements**, in the order of processing. Every element has a fixed number of
characters, and `-` marks an option that is not used. The LLM texts are named in the elements of the steps that use
them: the query text in element 2, the folder text in elements 4 and 6.

1. **Training sample** (`U5`): which documents were sampled per box.
    - `U5`: uniform, 5 docs per box
    - `K5`: skewed, 5 docs per box on average
2. **Query** (`TD-GP`): the topic fields (3 characters), then the LLM text added to them (2 characters).
    - `T` / `D` / `N`: title / description / narrative
    - 4th character, the text: `F` Filing · `G` topic gist · `I` gist using internet notes · `-` no LLM text
    - 5th character, the prompt: `-` hand-written · `P` held-out GEPA · `A` GEPA on all topics
3. **Training document scoring** (`W`): the ranker over the sampled documents.
    - `W`: RRF of tuned BM25F + ColBERT + Embeddings
    - `B` / `C` / `E`: untuned BM25F / ColBERT / Embeddings
    - `-`: the sampled documents are not searched
4. **Training document fields** (`TOVS`): `T` title, `O` OCR text, the folder text, `S` summary.
    - 3rd character, the folder text: `F` plain folder label, or one of the LLM texts below in uppercase
5. **Score propagation** (`s--2`): to folders without sampled documents.
    - `s--2`: over similar SNCs, never placing a folder above rank 2
    - `----`: none
6. **All-labels scoring** (`vc`): the folder label search (ALLFL), over every folder.
    - 1st character, the folder text: `f` plain folder label, or one of the LLM texts below in lowercase
    - 2nd character, the ranker: `b` BM25 · `c` ColBERT · `e` Embeddings · `x` RRF of b+c · `y` b+e · `z` b+c+e
    - Weights are not in the name: every list of element 6 weighs 1.0, except ColBERT alone (`c`) fused with element 3,
      at 0.65
    - `--`: no folder label search

**Folder texts** (uppercase in element 4, lowercase in element 6; every one is the folder label plus an LLM text)

| Letter | Text |
|---|---|
| `F` / `f` | Folder label only (no LLM) |
| `G` / `g` | Gist |
| `V` / `v` | Gist using docs (eVidence): the folder's own sampled documents, else borrowed ones |
| `D` / `d` | Gist using own Docs only |
| `I` / `i` | Gist using Internet notes |
| `J` / `j` | Gist using docs and notes (Joint) |
| `P` / `p` | Gist, held-out GEPA prompt |
| `A` / `a` | Gist, GEPA prompt on all topics |
| `H` / `h` | Doc2Query headings |
| `K` / `k` | Headings, keywords |
| `L` / `l` | Headings, facet list |
| `Q` / `q` | Headings, keywords, facets |

With no LLM text the name is `U5.TD---.W.TOFS.s--2.fc`. A folder text is called by its lowercase letter (`g`, `v`) and
a query text by the last two characters of element 2 (`G-`, `GP`).

A **reranked run** is its first stage's name plus `.R`: `U5.TD---.W.TOGS.s--2.gc.R`."""


# ──────────────────────────────────────────────────────────────────────────────
# Strategies (LLM Experiments page)
# ──────────────────────────────────────────────────────────────────────────────
# A prompt spec is a string:
#   "sig:<Class>"            a DSPy signature of src/dspy_experiments/signatures.py (instructions + fields)
#   "sig:<Class>Web"         CoreThemesWeb / DescribeFolderWeb / DescribeFolderWithEvidenceWeb (composed)
#   "d2q"                    Doc2QueryFolder with search_topics = n_topics of d2q/.../folders.json
#   "program:<arm>_<split>"  a GEPA instruction, data/llm_calls_luna/programs/<arm>_<split>.txt
#   "web:<NAME>"             a web-search prompt of src/dspy_experiments/generation/web_notes.py
# Strategy.prompt is a list of groups (title, [(column title, spec), ...]); a group with several columns is
# shown side by side.

PromptGroup = Tuple[str, List[Tuple[str, str]]]

GEPA_NOTE = (
    "GEPA set-up: the metric is mean nDCG@10 over 5 optimization seeds (7, 13, 21, 56, 88) of `W.TOFS.s--2.fc` "
    "plus `-.----.----.fb`; the folder prompts are scored by re-describing all folders and ranking on ALLFL BM25. "
    "A generalizing reflection prompt plus a guard keep topic-specific terms out of the instructions. "
    "The 45 topics are split into folds A and B (`folds.json`): the fold-A program is trained on fold-A topics "
    "and applied to fold-B topics, and vice versa, so every topic's text is out-of-sample."
)
INVALID_NOTE = "Invalid generations are dropped by the runner; those items fall back to the plain label / plain query."


@dataclass
class Strategy:
    code: str                     # "FLEV"
    slot: str                     # "table" | "column" | "query_set" | "reranker" | "sample"
    name: str                     # long name
    aim: str                      # one sentence: the question this experiment answers
    how: List[str]                # bullets
    prompt: List[PromptGroup]     # see above; [] = no LLM call
    example: str                  # loader key: folder, folder_seed, folder_cv, d2q, query, query_cv, rerank, none
    data: Dict = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


_FOLDER = "folder_label_augmentation/2_folder_context"
_FOLDER_EV = "folder_label_augmentation_with_evidence/2_folder_context"

STRATEGIES: List[Strategy] = [
    # ── folder side (TABLE) ──────────────────────────────────────────────────
    Strategy(
        "PLAIN", "table", "Plain label: no folder augmentation",
        "The baseline: how well do the rankers do on the catalogue's own folder text?",
        ["The folder-label field holds the classification text only: the SNC meaning plus the truncated scope note "
         "(or the raw label when there is none).",
         "Letter `F` in element 4 and `f` in element 6. With no query text either (`U5.TD---.W.TOFS.s--2.fc`) the run "
         "is the no-LLM baseline of the luna study."],
        [], "none", {}),
    Strategy(
        "FLAUG", "table", "Gist: a description of each folder written from its metadata only",
        "Does an LLM description of what a folder's classification would contain help match queries to folders?",
        ["One description per folder (core themes + related concepts), written from the classification only: "
         "label, SNC, meaning, scope note, dates. No documents are shown.",
         "The text is appended to the folder-label field in the sampled docs **and** in the ALLFL index.",
         "One description set for all seeds (seed-independent)."],
        [("Hand-written prompt", [("DescribeFolder", "sig:DescribeFolder")])],
        "folder", {"path": f"hw/{_FOLDER}/folders.json"}, [INVALID_NOTE]),
    Strategy(
        "FLEV", "table", "Gist using docs: a folder description grounded in sampled documents",
        "Does grounding the folder description in the seed's sampled documents beat a classification-only description?",
        ["Evidence: all the folder's own sampled docs if it has any; otherwise ≤5 docs borrowed from the first "
         "non-empty pool of same SNC → similar SNC → same box, with a 'NOT in this folder' warning.",
         "One description set **per seed** (the sample changes with the seed), so these runs vary by seed.",
         "Letter `V` in element 4 and `v` in element 6."],
        [("Hand-written prompt", [("DescribeFolderWithEvidence", "sig:DescribeFolderWithEvidence")])],
        "folder_seed", {"template": f"hw/{_FOLDER_EV}/seed_{{seed}}.json",
                        "template_uneven": f"hw/folder_label_augmentation_with_evidence/2_folder_context_uneven/seed_{{seed}}.json"},
        [INVALID_NOTE]),
    Strategy(
        "FLEVOWN", "table", "Gist using own docs: `v` where the evidence is the folder's own, `g` elsewhere",
        "Is it the grounding that helps, or does borrowed evidence hurt?",
        ["No LLM call: for each seed, the `v` text where the folder's evidence was its own sampled docs, "
         "the `g` text everywhere else.",
         "Separates 'grounding helps' from 'borrowed grounding hurts'."],
        [], "folder_seed", {"template": f"hw_ownonly/{_FOLDER_EV}/seed_{{seed}}.json"},
        ["No LLM call: `v` text where the evidence is the folder's own, `g` text elsewhere."]),
    Strategy(
        "FLOPTCV", "table", "Gist from a GEPA-optimized instruction, held-out (2-fold cross-validation)",
        "Can prompt optimization (GEPA) write better folder descriptions than the hand-written prompt, out-of-sample?",
        ["GEPA optimizes the DescribeFolder instruction on the topics of one fold; the other fold's topics are "
         "searched on the index the program wrote.",
         "Two description sets (programs A and B); each topic uses the one trained on the *other* fold."],
        [("Folder instruction", [("Hand-written", "sig:DescribeFolder"), ("GEPA fold A", "program:folder_A"),
                                 ("GEPA fold B", "program:folder_B")])],
        "folder_cv", {"templates": {"A": f"opt_cv/{_FOLDER}/folders_A.json", "B": f"opt_cv/{_FOLDER}/folders_B.json"}},
        [GEPA_NOTE, INVALID_NOTE]),
    Strategy(
        "FLOPTALL", "table", "Gist from a GEPA instruction optimized on all 45 topics",
        "How far can an optimized folder instruction go when it is trained on the evaluation topics (in-sample reference)?",
        ["Same as `p`, but GEPA trains on all 45 topics."],
        [("Folder instruction", [("Hand-written", "sig:DescribeFolder"), ("GEPA all topics", "program:folder_ALL")])],
        "folder", {"path": f"opt_all/{_FOLDER}/folders.json"}, [GEPA_NOTE]),
    Strategy(
        "FDQ", "table", "Doc2Query: subject headings that would lead a searcher to the folder",
        "Does indexing short query-like subject headings work better than descriptive prose?",
        ["From the classification only, the LLM writes 3-5 facets, 10 keywords and N=25 search topics "
         "(noun-phrase subject headings), each tagged with its facet.",
         "`h` indexes the search topics; `k` / `l` / `q` add the keywords / facets / both from the same answer."],
        [("Hand-written prompt", [("Doc2QueryFolder", "d2q")])],
        "d2q", {"raw": "d2q/raw.json", "variant": "d2q"}, [INVALID_NOTE]),
    Strategy(
        "FDQK", "table", "Doc2Query + keywords", "Do the answer's keywords add to the headings?",
        ["Same LLM answer as `h`; the indexed text is the search topics plus the 10 keywords."],
        [("Hand-written prompt", [("Doc2QueryFolder", "d2q")])],
        "d2q", {"raw": "d2q/raw.json", "variant": "d2q_k"}, [INVALID_NOTE]),
    Strategy(
        "FDQF", "table", "Doc2Query + facets", "Do the answer's broad facets add to the headings?",
        ["Same LLM answer as `h`; the indexed text is the search topics plus the 3-5 facets."],
        [("Hand-written prompt", [("Doc2QueryFolder", "d2q")])],
        "d2q", {"raw": "d2q/raw.json", "variant": "d2q_f"}, [INVALID_NOTE]),
    Strategy(
        "FDQKF", "table", "Doc2Query + keywords + facets", "Does adding both keywords and facets help?",
        ["Same LLM answer as `h`; the indexed text is the search topics plus keywords and facets."],
        [("Hand-written prompt", [("Doc2QueryFolder", "d2q")])],
        "d2q", {"raw": "d2q/raw.json", "variant": "d2q_kf"}, [INVALID_NOTE]),
    Strategy(
        "FW", "table", "Gist using internet notes: the gist's prompt plus web-search notes on the folder's subject",
        "Does outside knowledge from a web search improve classification-only folder descriptions?",
        ["A web search (SUSHI/NTCIR domains blocked) writes 100-150 words of notes per distinct folder label.",
         "The gist's prompt gets those notes plus one paragraph on how to use them; nothing else changes.",
         "One description set for all seeds."],
        [("Web-search prompt", [("FOLDER_PROMPT", "web:FOLDER_PROMPT")]),
         ("Description prompt", [("DescribeFolderWeb", "sig:DescribeFolderWeb")])],
        "folder", {"path": f"web/{_FOLDER}/folders.json", "notes": "web/notes/folders.json"}, [INVALID_NOTE]),
    Strategy(
        "FWEV", "table", "Gist using docs and notes: the `v` prompt plus the web notes of `i`",
        "Do web notes add to evidence-grounded descriptions?",
        ["The document evidence of `v` (per seed) plus the web notes of `i` in one prompt.", "One description set per seed."],
        [("Web-search prompt", [("FOLDER_PROMPT", "web:FOLDER_PROMPT")]),
         ("Description prompt", [("DescribeFolderWithEvidenceWeb", "sig:DescribeFolderWithEvidenceWeb")])],
        "folder_seed", {"template": f"web/{_FOLDER_EV}/seed_{{seed}}.json",
                        "template_uneven": f"web/folder_label_augmentation_with_evidence/2_folder_context_uneven/seed_{{seed}}.json",
                        "notes": "web/notes/folders.json"},
        [INVALID_NOTE]),

    # ── query side (COLUMN) ──────────────────────────────────────────────────
    Strategy(
        "BASE", "column", "Plain query: no query expansion",
        "The query-side baseline: the topic text alone.",
        ["The query is the title, `title. description` or `title. description. narrative`.",
         "`--` at the end of element 2: a run with an LLM folder text and this query isolates that folder text."],
        [], "query", {"arm": None}),
    Strategy(
        "DOC", "column", "HyDE: the query plus 3 hypothetical document passages",
        "Does adding passages written as if they were the sought documents help?",
        ["The LLM writes 3 passages of 60-90 words, each as if it were a document of the collection.",
         "Query text = `query. passage 1. passage 2. passage 3`."],
        [("Hand-written prompt", [("HypotheticalDocuments", "sig:HypotheticalDocuments")])],
        "query", {"arm": "DOC"}, [INVALID_NOTE]),
    Strategy(
        "FL", "column", "Filing: the query plus the predicted filing headings",
        "Does predicting where the documents would have been filed (SNC codes) help?",
        ["The LLM picks 3-5 SNC codes from the 378 used in the collection, plus 10-15 subject terms.",
         "Query text = `query. <meanings of the codes> <subject terms>` (raw codes are dropped)."],
        [("Hand-written prompt", [("PredictFiling", "sig:PredictFiling")])],
        "query", {"arm": "FL"}, [INVALID_NOTE]),
    Strategy(
        "DOCFL", "column", "HyDE + filing (the legacy 'AUG')",
        "Do the two expansions combine?",
        ["Query text = `query. <DOC text>. <FL text>`."],
        [("Hand-written prompts", [("HypotheticalDocuments", "sig:HypotheticalDocuments"),
                                   ("PredictFiling", "sig:PredictFiling")])],
        "query", {"arm": "DOCFL"}, [INVALID_NOTE]),
    Strategy(
        "CT", "column", "Topic gist: the query restated in the records' language",
        "Does restating the need in the vocabulary of the period's records help?",
        ["The LLM writes one 80-120 word paragraph plus 15-20 related concepts.",
         "Query text = `query. <core themes> <related concepts, comma-joined>`."],
        [("Hand-written prompt", [("CoreThemes", "sig:CoreThemes")])],
        "query", {"arm": "CT"}, [INVALID_NOTE]),

    # ── query sets ───────────────────────────────────────────────────────────
    Strategy(
        "hw", "query_set", "Hand-written query prompts",
        "The default: the query text comes from the hand-written DSPy prompts.",
        ["Runs with `-` as the 5th character of element 2 use these prompts."],
        [("Hand-written prompts", [("HypotheticalDocuments", "sig:HypotheticalDocuments"),
                                   ("PredictFiling", "sig:PredictFiling"), ("CoreThemes", "sig:CoreThemes")])],
        "query", {"set": "hw"}),
    Strategy(
        "QCV", "query_set", "GEPA-optimized query prompts, 2-fold cross-validated",
        "Can GEPA-optimized query instructions beat the hand-written ones, out-of-sample?",
        ["One GEPA program per arm (docs, filing, core themes) and fold.",
         "Each topic's text comes from the program trained on the *other* fold; the entry's `program` field says which."],
        [("HyDE (docs)", [("Hand-written", "program:docs_hw"), ("GEPA fold A", "program:docs_A"),
                          ("GEPA fold B", "program:docs_B")]),
         ("Filing", [("Hand-written", "program:filing_hw"), ("GEPA fold A", "program:filing_A"),
                     ("GEPA fold B", "program:filing_B")]),
         ("Core themes", [("Hand-written", "program:core_themes_hw"), ("GEPA fold A", "program:core_themes_A"),
                          ("GEPA fold B", "program:core_themes_B")])],
        "query_cv", {"set": "opt_cv"}, [GEPA_NOTE, INVALID_NOTE]),
    Strategy(
        "QALL", "query_set", "GEPA-optimized query prompts, trained on all 45 topics",
        "How far can optimized query instructions go when trained on the evaluation topics (in-sample reference)?",
        ["Same as `P`, but each arm has one program trained on all 45 topics."],
        [("HyDE (docs)", [("Hand-written", "program:docs_hw"), ("GEPA all topics", "program:docs_ALL")]),
         ("Filing", [("Hand-written", "program:filing_hw"), ("GEPA all topics", "program:filing_ALL")]),
         ("Core themes", [("Hand-written", "program:core_themes_hw"), ("GEPA all topics", "program:core_themes_ALL")])],
        "query", {"set": "opt_all"}, [GEPA_NOTE]),
    Strategy(
        "QHB", "query_set", "Filing with the Records Classification Handbook entries",
        "Does the LLM file better when it reads the documents that define the codes, instead of the code table?",
        ["A reviewer's suggestion: the State Department's Records Classification Handbooks (1963 and 1965 "
         "editions, on NARA's site) define the SNC codes in far more detail than the code table FL reads.",
         "Each of the 378 code lines also carries the code's handbook entry (what it covers, what it includes, "
         "SEE cross-references), from its period's edition: 1965 when the code's folders have a `label1965`, else "
         "1963. The entry is found by that printed title in the OCR of the PDFs (`handbook.py`); 246 codes have "
         "one, the rest keep FL's `CODE | MEANING` line (no entry, title only, or rejected on review).",
         "Same task, outputs and query text as FL (the chosen codes' catalogue meanings + subject terms); "
         "zero-shot. DOCFL reuses hw's HyDE passages, so only the filing differs.",
         "`-F-M-` / `HF-M-`, with folder text `--` / `g-` / `gv`; T and TD, uniform sample. Cost $0.26.",
         "Result (`reports/handbook_fl.md`): about half the chosen codes changed (mean Jaccard 0.54), but nDCG@5 "
         "did not: T +0.005, TD −0.002 on average over 43 runs each, 2 of 86 runs at p < 0.05 (chance level). "
         "The code table was already taken from these handbooks."],
        [("Filing prompt", [("FL: PredictFiling", "sig:PredictFiling"),
                            ("QHB: PredictFilingHandbook", "sig:PredictFilingHandbook")])],
        "query", {"set": "handbook"}, [INVALID_NOTE]),
    Strategy(
        "QWEB", "query_set", "Topic gist using internet notes on the topic",
        "Does outside knowledge from a web search improve the topic gist?",
        ["A web search writes 120-200 words of notes per topic and formulation.",
         "CoreThemes' prompt gets the notes plus one paragraph on how to use them.",
         "Letter `I` (`TD-I-`). Gist query text only."],
        [("Web-search prompt", [("TOPIC_PROMPT", "web:TOPIC_PROMPT")]),
         ("Core-themes prompt", [("CoreThemesWeb", "sig:CoreThemesWeb")])],
        "query", {"set": "web", "notes": "web/notes/topics.json"}, [INVALID_NOTE]),

    # ── reranker ─────────────────────────────────────────────────────────────
    Strategy(
        "RRN", "reranker", "LLM listwise reranking of the top 20",
        "Can the LLM reorder a strong first stage's top 20 better than the rankers did?",
        ["Each first stage's per-seed top 20 is reordered by GPT-6-luna in one listwise call, reasoning off.",
         "The model sees the topic's plain text and, per candidate, the label, SNC meaning and scope note "
         "(≤40 words).",
         "First stages that searched sampled docs (`W.TOFS…`) also show up to 3 of the folder's sampled docs "
         "('title - summary'): `RerankFolders`. ALLFL first stages use `RerankFoldersByLabel`.",
         "Invalid orders are repaired: repeats and out-of-range numbers dropped, missing candidates appended "
         "in first-stage order.",
         "6 first stages × T/TD/TDN = 18 runs, picked by a rule fixed beforehand (best family per kind). A seventh, with HyDE text, was left out."],
        [("Reranking prompts", [("RerankFolders (doc-side first stages)", "sig:RerankFolders"),
                                ("RerankFoldersByLabel (ALLFL first stages)", "sig:RerankFoldersByLabel")])],
        "rerank", {}),

]

STRATEGY_BY_CODE = {(s.slot, s.code): s for s in STRATEGIES}


def strategy(slot: str, code: Optional[str]) -> Optional[Strategy]:
    return STRATEGY_BY_CODE.get((slot, code))


def used_values(slot: str, runs) -> set:
    """Slot values of the LLM runs."""
    return {i.slots.get(slot) for i in runs.values() if i.family == "luna"}


def strategies_for(slot: str, runs=None) -> List[Strategy]:
    """The strategies of a slot; with `runs` (utils_runs.scan_runs) only those some run uses (used_values), so the texts
    of the runs left out (runs_not_covered/) are not shown."""
    used = None if runs is None else used_values(slot, runs)
    return [s for s in STRATEGIES if s.slot == slot and (used is None or s.code in used)]


def check_registry(runs) -> List[str]:
    """Slot values present in the scan that have no registry entry (should be empty)."""
    missing = set()
    for info in runs.values():
        if info.family != "luna":
            continue
        for slot in ("table", "column", "query_set", "reranker"):
            v = info.slots.get(slot)
            if v is not None and strategy(slot, v) is None:
                missing.add(f"{slot}={v}")
    return sorted(missing)
