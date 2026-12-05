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

# Retrieval config (run-name segments 3-6) -> label. The label names the scorer, expansion and ALLFL partner
# only: the fields and the sample are read from the code / the Sample selector.
_SCORING = {
    "B": "BM25", "L": "BM25F tuned", "C": "ColBERT", "E": "Embeddings", "W": "RRF(3)",
    "Z": "RRF(BM25F, Emb, ColBERT)", "V": "RRF(BM25F tuned, ColBERT)", "X": "RRF(BM25F, ColBERT)",
    "Y": "RRF(BM25F, Emb)",
}
_EXP_REL = {"m": "same SNC", "s": "similar SNC", "x": "same box", "d": "close date"}
_PARTNER = {"b": "ALLFL BM25", "c": "ALLFL ColBERT", "e": "ALLFL Embeddings", "x": "ALLFL BM25+ColBERT",
            "y": "ALLFL BM25+Emb", "z": "ALLFL BM25+Emb+ColBERT"}

# Picker order of the retrieval configs; anything missing sorts after these, alphabetically.
CONFIG_ORDER = [
    "W.TOFS.s---2.c", "W.TOFS.-.c", "W.TOFS.-.-", "B.TOFS.-.-", "C.TOFS.-.-", "E.TOFS.-.-", "B.--F-.-.-",
    "-.----.-.b", "-.----.-.c", "-.----.-.e", "-.----.-.x", "-.----.-.y", "-.----.-.z",
]


def describe_config(config: Optional[str]) -> str:
    """Plain-language label for a retrieval config (segments 3-6), e.g. 'W.TOFS.s---2.c' ->
    'RRF(3) + similar SNC k=2 + ALLFL ColBERT'."""
    if not config:
        return "—"
    try:
        scoring, _fields, exp, partner = config.split(".")
    except ValueError:
        return config
    if scoring == "-":
        return _PARTNER.get(partner, f"ALLFL {partner}")
    text = _SCORING.get(scoring, scoring)
    if exp != "-":
        rels = [_EXP_REL[c] for c in exp[:-1] if c in _EXP_REL]
        text += f" + {' & '.join(rels)} k={exp[-1]}"
    if partner != "-":
        text += f" + {_PARTNER.get(partner, partner)}"
    return text


# Keys are the internal codes (info.json, data paths); the run name shows rn's single-character codes.
TABLE = {"PLAIN": "Plain label", "FLAUG": "Gist (classification only)",
         "FLEV": "Gist grounded in sampled docs", "FLEVOWN": "Gist grounded in own docs only",
         "FW": "Gist + internet notes", "FWEV": "Gist + internet notes + sampled docs",
         "FLOPTCV": "Gist, GEPA (held-out)", "FLOPTALL": "Gist, GEPA (all topics)",
         "FDQ": "Hypothetical queries (D2Q headings)", "FDQK": "D2Q headings + keywords",
         "FDQF": "D2Q headings + facets", "FDQKF": "D2Q headings + keywords + facets",
         None: "— (no LLM)"}
COLUMN = {"BASE": "Plain query", "DOC": "+ HyDE", "FL": "+ predicted filing",
          "DOCFL": "+ HyDE + filing", "CT": "+ gist", None: "— (no LLM)"}
QUERY_SET = {"hw": "Hand-written prompts", "QWEB": "Hand-written + internet notes",
             "QHB": "Hand-written + records handbook entries",
             "QCV": "GEPA (held-out)", "QALL": "GEPA (all topics)", None: "—"}
RERANKER = {None: "None", "RRN": "LLM listwise rerank of the top 20"}

# Internal code -> what the run name shows for it (segment 7, segment 8 positions 1-3 / 4-5, segment 9).
NAME_CODE = {"table": rn.FOLDER_CODE, "column": rn.QUERY_TEXT_CODE, "query_set": rn.QUERY_PROMPT_CODE,
             "reranker": rn.RERANK_CODE}


_QUERY_PROMPT_SHORT = {"hw": "", "QWEB": "internet notes", "QHB": "handbook", "QCV": "GEPA held-out",
                       "QALL": "GEPA all topics",
                       None: ""}


def query_text_code(column, query_set) -> str:
    """The whole segment 8 of a (column, query_set) pair: ('CT', 'QCV') -> '--G-P'."""
    return rn.QUERY_TEXT_CODE.get(column, "---") + rn.QUERY_PROMPT_CODE.get(query_set or "hw", "--")


def describe_query_text(column, query_set) -> str:
    """Label of segment 8 as one choice: ('CT', 'QCV') -> '+ gist, GEPA held-out'."""
    label = COLUMN.get(column, column)
    prompt = _QUERY_PROMPT_SHORT.get(query_set, query_set)
    return f"{label}, {prompt}" if prompt else label


def name_code(slot: str, value) -> Optional[str]:
    """The run-name code of an internal slot value: name_code('table', 'FLEV') -> 'gv'."""
    return NAME_CODE.get(slot, {}).get(value)
PROTOCOL = {"30 seeds": "30 random seeds", "OfficialECF": "NTCIR-18 official ECF (3 fixed sets)",
            "ALLFL": "seed-independent (ALLFL)"}

SLOT_LABELS = {"table": TABLE, "column": COLUMN, "query_set": QUERY_SET, "reranker": RERANKER}

RUN_NAME_EXAMPLE = "U5.TD-.W.TOFS.s---2.c.gv.--G-P.R"

RUN_NAME_GUIDE = """\
A run name has **9 dot-separated parts**. Each strategy takes one character, and `-` marks a strategy that is
not used, so every part has a fixed width. The first six parts describe the retrieval setup; the last three are
the LLM's contribution.

**Retrieval setup**
- **Sample** (`U5`): which documents were sampled per box.
    - `U5`: uniform, 5 docs per box
    - `K5`: uneven sample
- **QF** (`TD-`): which topic fields form the query.
    - `T`: title
    - `D`: description
    - `N`: narrative
- **Retrieval config** (`W.TOFS.s---2.c`): four parts, *scoring . fields . expansion . ALLFL partner*.
    - `W`: RRF of tuned BM25F + Emb + ColBERT
    - `TOFS`: title + OCR + folder label + summary
    - `s---2`: similar-SNC expansion, ceiling k=2
    - `c`: fused with ALLFL ColBERT

**LLM**
- **Folder text** (`gv`): what the LLM adds to the folder-label field; two characters, *generator + grounding*
  (`--` = plain label).
    - Generator `g`: gist
    - Generator `i`: gist + internet notes
    - Generator `p` / `a`: gist from a GEPA prompt (held-out / all topics)
    - Generator `h`: hypothetical queries (D2Q)
    - Generator `k` / `f` / `q`: D2Q + keywords / + facets / + keywords + facets
    - Grounding `-`: classification only
    - Grounding `v`: sampled docs (the folder's own, else borrowed)
    - Grounding `o`: own docs only
- **Query text** (`--G-P`): what the LLM adds to the query; five positions, `[H][F][G][I|M][P|A]`
  (`-----` = plain query).
    - `H`: HyDE (hypothetical documents)
    - `F`: predicted filing
    - `G`: gist (core themes)
    - `I`: internet notes in the prompt
    - `M`: records-handbook (manual) entries in the Filing prompt
    - `P`: GEPA prompt, held-out
    - `A`: GEPA prompt, all topics
- **Reranker** (`R`):
    - `-`: none
    - `R`: LLM listwise rerank of the first stage's top 20

Lowercase marks a technique on the folder side; the same letter in uppercase marks it on the query side
(`g`/`G` gist, `i`/`I` internet notes, `p`/`P` and `a`/`A` GEPA prompts)."""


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
    "GEPA set-up: the metric is mean nDCG@10 over 5 optimization seeds (7, 13, 21, 56, 88) of `W.TOFS.s---2.c` "
    "plus `-.----.-.b`; the folder side is scored by re-describing all folders and ranking on ALLFL BM25. "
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
         "`--.-----.-` is the no-LLM baseline of the luna study; `--.<query text>` isolates a query-side strategy."],
        [], "none", {}),
    Strategy(
        "FLAUG", "table", "FL-aug: a classification-only description of each folder",
        "Does an LLM description of what a folder's classification would contain help match queries to folders?",
        ["One description per folder (core themes + related concepts), written from the classification only: "
         "label, SNC, meaning, scope note, dates. No documents are shown.",
         "The text is appended to the folder-label field in the sampled docs **and** in the ALLFL index.",
         "One description set for all seeds (seed-independent)."],
        [("Hand-written prompt", [("DescribeFolder", "sig:DescribeFolder")])],
        "folder", {"path": f"hw/{_FOLDER}/folders.json"}, [INVALID_NOTE]),
    Strategy(
        "FLEV", "table", "FL-ev: a folder description grounded in sampled documents",
        "Does grounding the folder description in the seed's sampled documents beat a classification-only description?",
        ["Evidence: all the folder's own sampled docs if it has any; otherwise ≤5 docs borrowed from the first "
         "non-empty pool of same SNC → similar SNC → same box, with a 'NOT in this folder' warning.",
         "One description set **per seed** (the sample changes with the seed), so FL-ev runs vary by seed.",
         "ALLFL rows only by default (`-.----.-.{b,c,e}`)."],
        [("Hand-written prompt", [("DescribeFolderWithEvidence", "sig:DescribeFolderWithEvidence")])],
        "folder_seed", {"template": f"hw/{_FOLDER_EV}/seed_{{seed}}.json",
                        "template_uneven": f"hw/folder_label_augmentation_with_evidence/2_folder_context_uneven/seed_{{seed}}.json"},
        [INVALID_NOTE]),
    Strategy(
        "FLEVOWN", "table", "FL-ev own-only: FL-ev where the evidence is the folder's own, FL-aug elsewhere",
        "Is it the grounding that helps, or does borrowed evidence hurt?",
        ["No LLM call: for each seed, FL-ev's text where the folder's evidence was its own sampled docs, "
         "FL-aug's text everywhere else.",
         "Separates 'grounding helps' from 'borrowed grounding hurts'."],
        [], "folder_seed", {"template": f"hw_ownonly/{_FOLDER_EV}/seed_{{seed}}.json"},
        ["No LLM call: FL-ev text where the evidence is the folder's own, FL-aug text elsewhere."]),
    Strategy(
        "FLOPTCV", "table", "FL-aug with a GEPA-optimized instruction, 2-fold cross-validated",
        "Can prompt optimization (GEPA) write better folder descriptions than the hand-written prompt, out-of-sample?",
        ["GEPA optimizes the DescribeFolder instruction on the topics of one fold; the other fold's topics are "
         "searched on the index the program wrote.",
         "Two description sets (programs A and B); each topic uses the one trained on the *other* fold."],
        [("Folder instruction", [("Hand-written", "sig:DescribeFolder"), ("GEPA fold A", "program:folder_A"),
                                 ("GEPA fold B", "program:folder_B")])],
        "folder_cv", {"templates": {"A": f"opt_cv/{_FOLDER}/folders_A.json", "B": f"opt_cv/{_FOLDER}/folders_B.json"}},
        [GEPA_NOTE, INVALID_NOTE]),
    Strategy(
        "FLOPTALL", "table", "FL-aug with a GEPA instruction optimized on all 45 topics",
        "How far can an optimized folder instruction go when it is trained on the evaluation topics (upper bound)?",
        ["Same as FLOPTCV, but GEPA trains on all 45 topics."],
        [("Folder instruction", [("Hand-written", "sig:DescribeFolder"), ("GEPA all topics", "program:folder_ALL")])],
        "folder", {"path": f"opt_all/{_FOLDER}/folders.json"}, [GEPA_NOTE]),
    Strategy(
        "FDQ", "table", "Doc2Query: subject headings that would lead a searcher to the folder",
        "Does indexing short query-like subject headings work better than descriptive prose?",
        ["From the classification only, the LLM writes 3-5 facets, 10 keywords and N=25 search topics "
         "(noun-phrase subject headings), each tagged with its facet.",
         "FDQ indexes the search topics; FDQK / FDQF / FDQKF add the keywords / facets / both from the same answer."],
        [("Hand-written prompt", [("Doc2QueryFolder", "d2q")])],
        "d2q", {"raw": "d2q/raw.json", "variant": "d2q"}, [INVALID_NOTE]),
    Strategy(
        "FDQK", "table", "Doc2Query + keywords", "Do the answer's keywords add to the headings?",
        ["Same LLM answer as FDQ; the indexed text is the search topics plus the 10 keywords."],
        [("Hand-written prompt", [("Doc2QueryFolder", "d2q")])],
        "d2q", {"raw": "d2q/raw.json", "variant": "d2q_k"}, [INVALID_NOTE]),
    Strategy(
        "FDQF", "table", "Doc2Query + facets", "Do the answer's broad facets add to the headings?",
        ["Same LLM answer as FDQ; the indexed text is the search topics plus the 3-5 facets."],
        [("Hand-written prompt", [("Doc2QueryFolder", "d2q")])],
        "d2q", {"raw": "d2q/raw.json", "variant": "d2q_f"}, [INVALID_NOTE]),
    Strategy(
        "FDQKF", "table", "Doc2Query + keywords + facets", "Does adding both keywords and facets help?",
        ["Same LLM answer as FDQ; the indexed text is the search topics plus keywords and facets."],
        [("Hand-written prompt", [("Doc2QueryFolder", "d2q")])],
        "d2q", {"raw": "d2q/raw.json", "variant": "d2q_kf"}, [INVALID_NOTE]),
    Strategy(
        "FW", "table", "FL-web: FL-aug's prompt plus web-search notes on the folder's subject",
        "Does outside knowledge from a web search improve classification-only folder descriptions?",
        ["A web search (SUSHI/NTCIR domains blocked) writes 100-150 words of notes per distinct folder label.",
         "FL-aug's prompt gets those notes plus one paragraph on how to use them; nothing else changes.",
         "One description set for all seeds."],
        [("Web-search prompt", [("FOLDER_PROMPT", "web:FOLDER_PROMPT")]),
         ("Description prompt", [("DescribeFolderWeb", "sig:DescribeFolderWeb")])],
        "folder", {"path": f"web/{_FOLDER}/folders.json", "notes": "web/notes/folders.json"}, [INVALID_NOTE]),
    Strategy(
        "FWEV", "table", "FL-ev + web: FL-ev's grounded prompt plus FW's web notes",
        "Do web notes add to evidence-grounded descriptions?",
        ["FL-ev's evidence (per seed) plus FW's web notes in one prompt.", "One description set per seed."],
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
         "With any folder text other than `--`, `<folder text>.-----` isolates that folder text."],
        [], "query", {"arm": None}),
    Strategy(
        "DOC", "column", "HyDE: the query plus 3 hypothetical document passages",
        "Does adding passages written as if they were the sought documents help?",
        ["The LLM writes 3 passages of 60-90 words, each as if it were a document of the collection.",
         "Query text = `query. passage 1. passage 2. passage 3`."],
        [("Hand-written prompt", [("HypotheticalDocuments", "sig:HypotheticalDocuments")])],
        "query", {"arm": "DOC"}, [INVALID_NOTE]),
    Strategy(
        "FL", "column", "Filing prediction: the query plus the predicted filing headings",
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
        "CT", "column", "Core themes: the query restated in the records' language",
        "Does restating the need in the vocabulary of the period's records help?",
        ["The LLM writes one 80-120 word paragraph plus 15-20 related concepts.",
         "Query text = `query. <core themes> <related concepts, comma-joined>`."],
        [("Hand-written prompt", [("CoreThemes", "sig:CoreThemes")])],
        "query", {"arm": "CT"}, [INVALID_NOTE]),

    # ── query sets ───────────────────────────────────────────────────────────
    Strategy(
        "hw", "query_set", "Hand-written query prompts",
        "The default: the query text comes from the hand-written DSPy prompts.",
        ["Runs with `--` in query-text positions 4-5 use these prompts (see the 🔎 Query side tab)."],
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
        "How far can optimized query instructions go when trained on the evaluation topics (upper bound)?",
        ["Same as QCV, but each arm has one program trained on all 45 topics."],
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
        "QWEB", "query_set", "Hand-written core themes plus internet notes on the topic",
        "Does outside knowledge from a web search improve the core-themes restatement?",
        ["A web search writes 120-200 words of notes per topic and formulation.",
         "CoreThemes' prompt gets the notes plus one paragraph on how to use them.",
         "Gist query text only (`--GI-`), with folder text `--` / `g-` / `gv` / `i-` / `iv`."],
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
         "7 first stages × T/TD/TDN = 21 runs, picked by a rule fixed beforehand (best family per kind)."],
        [("Reranking prompts", [("RerankFolders (doc-side first stages)", "sig:RerankFolders"),
                                ("RerankFoldersByLabel (ALLFL first stages)", "sig:RerankFoldersByLabel")])],
        "rerank", {}),

]

STRATEGY_BY_CODE = {(s.slot, s.code): s for s in STRATEGIES}


def strategy(slot: str, code: Optional[str]) -> Optional[Strategy]:
    return STRATEGY_BY_CODE.get((slot, code))


def strategies_for(slot: str) -> List[Strategy]:
    return [s for s in STRATEGIES if s.slot == slot]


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
