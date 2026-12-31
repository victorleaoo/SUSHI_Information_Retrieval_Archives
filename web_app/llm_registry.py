"""
llm_registry.py
---------------
Plain-language names for every run-name slot value (used by the run picker and run card), and one Strategy
entry per LLM text (used by the 🤖 LLM Experiments page). All page content comes from here; prompts and
examples themselves are read at runtime by utils_llm.py.

The names are those of the paper (Table tab:runkey); `m` and `s` are explained only here.
Sources: src/dspy_experiments/running_experiments.py, src/dspy_experiments/tuned/plan.py, reports/run_catalog.md.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ──────────────────────────────────────────────────────────────────────────────
# Slot labels (picker + run card)
# ──────────────────────────────────────────────────────────────────────────────
FAMILY = {"legacy": "Baselines (no LLM)", "luna": "LLM experiments (GPT-6-luna)"}

QF = {"T--": "Title", "TD-": "Title + description", "TDN": "Title + description + narrative"}

SAMPLE = {
    "U5": "uniform sample, 5 docs/box", "U1": "uniform, 1 doc/box", "U2": "uniform, 2 docs/box",
    "U3": "uniform, 3 docs/box", "U4": "uniform, 4 docs/box", "K5": "uneven sample", "A-": "all documents (oracle)",
}

QUERY = {"-": "User query", "R": "Related SNC", "G": "Gist query", "W": "Gist query + web"}

TEXT = {"f": "Folder label", "g": "Gist label", "d": "Gist label + own", "m": "Gist label + own + same SNC",
        "s": "Gist label + own + similar SNC", "n": "Gist label + own + near", "w": "Gist label + web",
        "j": "Gist label + own + near + web"}

RANKER = {"-": "Not used", "b": "BM25", "c": "ColBERT", "e": "Embeddings", "x": "BM25 + ColBERT", "y": "BM25 + Embeddings",
          "z": "BM25 + ColBERT + Embeddings"}

_EXP_REL = {"m": "same SNC", "s": "similar SNC", "x": "same box", "d": "close date",
            "n": "same SNC, else similar SNC, else same box"}
PROPAGATION = ["----"] + [f"{r}{k}" for r in ("m--", "s--", "-x-", "n--") for k in "123"]    # picker order

# Baselines: elements 3-6 (one filter) -> label. It names the scorer, the propagation and the folder label search only:
# the fields and the sample are read from the code / the Sample selector.
_SCORING = {
    "B": "BM25", "L": "BM25F tuned", "C": "ColBERT", "E": "Embeddings", "W": "RRF(3)",
    "Z": "RRF(BM25F, Emb, ColBERT)", "V": "RRF(BM25F tuned, ColBERT)", "X": "RRF(BM25F, ColBERT)",
    "Y": "RRF(BM25F, Emb)",
}
_PARTNER = {"b": "ALLFL BM25", "c": "ALLFL ColBERT", "e": "ALLFL Embeddings",
            "x": "ALLFL BM25+ColBERT (weights 1 / 0.65)", "y": "ALLFL BM25+Emb (weights 1 / 0.65)",
            "z": "ALLFL BM25+Emb+ColBERT (weights 1 / 0.65 / 0.65)"}

# Picker order of the baselines' configs; anything missing sorts after these, alphabetically.
CONFIG_ORDER = [
    "W.TOFS.s--2.c", "W.TOFS.s--2.-", "W.TOFS.----.c", "W.TOFS.----.-", "B.TOFS.----.-", "C.TOFS.----.-",
    "E.TOFS.----.-", "B.--F-.----.-",
    "-.----.----.b", "-.----.----.c", "-.----.----.e", "-.----.----.x", "-.----.----.y", "-.----.----.z",
]


def _relations(propagation: str) -> str:
    return " & ".join(_EXP_REL[c] for c in propagation[:-1] if c in _EXP_REL)


def describe_config(config: Optional[str]) -> str:
    """Plain-language label for a baseline's elements 3-6: 'W.TOFS.s--2.c' ->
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
        text += f" + {_relations(exp)} k={exp[-1]}"
    if partner != "-":
        text += f" + {_PARTNER.get(partner, partner)}" + (" (weight 0.65)" if partner in ("b", "c", "e") else "")
    return text


def describe_docs(docs: str) -> str:
    """Label of training document search, elements 3-4 without the folder text: 'W.TO*S'."""
    if docs == "-":
        return "Not used"
    scoring = docs.split(".")[0]
    return "BM25F + ColBERT + Embeddings" if scoring == "W" else _SCORING.get(scoring, scoring)


def describe_propagation(propagation: str) -> str:
    """'s--2' -> 'Similar SNC, rank ≥ 2'."""
    if propagation == "----":
        return "None"
    relation = _relations(propagation)
    return f"{relation[0].upper()}{relation[1:]}, rank ≥ {propagation[-1]}"


PROTOCOL = {"30 seeds": "30 random seeds", "OfficialECF": "NTCIR-18 official ECF (3 fixed sets)"}

RUN_NAME_EXAMPLE = "U5.TD-G.W.TONS.s--2.ne"

RUN_NAME_GUIDE = """\
A run name has **6 dot-separated elements**, in the order of processing. Every element has a fixed number of
characters, and `-` marks an option that is not used. The LLM texts are named in the elements of the steps that use
them: the query text in element 2, the folder text in elements 4 and 6.

1. **Training sample** (`U5`): uniform, 5 documents per box.
2. **Query** (`TD-G`): the topic fields (`T` title, `D` description, `N` narrative), then the LLM text added to them:
   `R` related SNC, `G` gist query, `W` gist query + web, `-` none.
3. **Training document scoring** (`W`): the ranker over the sampled documents. `W` is the RRF of BM25F with learned
   weights, ColBERT and Embeddings. `-`: the sampled documents are not searched.
4. **Training document fields** (`TONS`): `T` title, `O` OCR text, the folder text (uppercase), `S` summary.
5. **Score propagation** (`s--2`): gives folders without sampled documents the average score of the documents of related
   folders.
    - `m--k` same SNC, `s--k` similar SNC, `-x-k` same box, `n--k` the first of these three that has documents
    - `k` (`1`, `2` or `3`): the highest rank a propagated folder can take
6. **Full-collection folder scoring** (`ne`), or folder label search: ranks all 1,336 folders.
    - 1st character, the folder text (lowercase)
    - 2nd character, the ranker: `b` BM25, `c` ColBERT, `e` Embeddings, `y` RRF of b+e

**Folder texts** (every one except `f` is the folder label plus an LLM text)

| Letters | Text | A folder without sampled documents |
|---|---|---|
| `F` / `f` | Folder label only (no LLM) | |
| `G` / `g` | Gist label: written from the folder's metadata | the same for every folder |
| `D` / `d` | Gist label + own: also reads the folder's own sampled documents | uses its gist label (`g`) |
| `N` / `n` | Gist label + own + near | borrows documents: same SNC, else similar SNC, else same box |
| `D` / `m` | As `n`, borrowing from fewer folders (not in the paper's table) | borrows from the same SNC only, else uses `g` |
| `D` / `s` | As `n`, borrowing from fewer folders (not in the paper's table) | borrows from the same SNC, else similar SNC, else uses `g` |
| `W` / `w` | Gist label + web: also reads web notes | the same for every folder |
| `J` / `j` | Gist label + own + near + web | borrows as in `n` |

**`d`, `m`, `s` and `n` give training document search the same text**, because sampled documents always belong to folders
with documents, which never borrow. So `TODS` and `TONS` rank the documents equally, and a run that uses training document
search alone exists only as `TODS`.

**Weights** are not in the name; the card of each run shows them. With the folder label (`F`, `f`) they are those of prior
work. With an LLM text, the BM25F weights and the weight of folder label search were tuned for it."""


# ──────────────────────────────────────────────────────────────────────────────
# Strategies (LLM Experiments page)
# ──────────────────────────────────────────────────────────────────────────────
# A prompt spec is a string:
#   "sig:<Class>"            a DSPy signature of src/dspy_experiments/signatures.py (instructions + fields)
#   "sig:<Class>Web"         CoreThemesWeb / DescribeFolderWeb / DescribeFolderWithEvidenceWeb (composed)
#   "web:<NAME>"             a web-search prompt of src/dspy_experiments/generation/web_notes.py
# Strategy.prompt is a list of groups (title, [(column title, spec), ...]); a group with several columns is
# shown side by side.

PromptGroup = Tuple[str, List[Tuple[str, str]]]

INVALID_NOTE = "Invalid generations are dropped by the runner; those items fall back to the folder label / user query."


@dataclass
class Strategy:
    code: str                     # its letter in the run name: "n", "G", "-"
    slot: str                     # "text" | "query"
    name: str                     # long name
    aim: str                      # one sentence: the question this experiment answers
    how: List[str]                # bullets
    prompt: List[PromptGroup]     # see above; [] = no LLM call
    example: str                  # loader key: folder, folder_seed, query, none
    data: Dict = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


_FOLDER = "folder_label_augmentation/2_folder_context"
_FOLDER_EV = "folder_label_augmentation_with_evidence/2_folder_context"
_GIST = f"hw/{_FOLDER}/folders.json"
_NEAR = f"hw/{_FOLDER_EV}/seed_{{seed}}.json"

STRATEGIES: List[Strategy] = [
    # ── folder text (elements 4 and 6) ───────────────────────────────────────
    Strategy(
        "f", "text", "Folder label: no LLM text",
        "The baseline: how well do the rankers do on the catalogue's own folder text?",
        ["The folder-label field holds the classification text only: the SNC meaning plus the truncated scope note "
         "(or the raw label when there is none).",
         "With no query text either (`U5.TD--.W.TOFS.s--2.fe`), the run uses no LLM."],
        [], "none"),
    Strategy(
        "g", "text", "Gist label: a description of each folder written from its metadata only",
        "Does an LLM description of what a folder's classification would contain help match queries to folders?",
        ["One description per folder (core themes + related concepts), written from the classification only: "
         "label, SNC, meaning, scope note, dates. No documents are shown.",
         "The text is appended to the folder label, in the sampled documents **and** in folder label search.",
         "One set of descriptions for all samples."],
        [("Prompt", [("DescribeFolder", "sig:DescribeFolder")])],
        "folder", {"path": _GIST}, [INVALID_NOTE]),
    Strategy(
        "d", "text", "Gist label + own: the LLM also reads the folder's own sampled documents",
        "Does reading a folder's documents improve its description?",
        ["A folder with sampled documents: the LLM reads all of them (at most 5).",
         "A folder without any keeps its gist label (`g`).",
         "One set of descriptions **per sample**."],
        [], "folder_seed", {"template": f"hw_ownonly/{_FOLDER_EV}/seed_{{seed}}.json"},
        ["No LLM call of its own: the text of `n` where the documents are the folder's own, the text of `g` elsewhere."]),
    Strategy(
        "n", "text", "Gist label + own + near: folders without documents borrow them from related folders",
        "Does a folder without documents get a better description from the documents of related folders?",
        ["A folder with sampled documents: as in `d`.",
         "A folder without any borrows at most 5, drawn at random from the first group that has documents: folders with "
         "the same SNC, then with a similar SNC, then in the same box.",
         "The prompt names the relation, and warns that the documents are NOT in this folder.",
         "One set of descriptions **per sample**."],
        [("Prompt", [("DescribeFolderWithEvidence", "sig:DescribeFolderWithEvidence")])],
        "folder_seed", {"template": _NEAR}, [INVALID_NOTE]),
    Strategy(
        "m", "text", "Gist label + own + same SNC: borrows only from folders with the same SNC",
        "Does it matter which documents a folder borrows?",
        ["As `n`, but a folder borrows only from folders with the same SNC. If they have no documents, it keeps its gist "
         "label (`g`).",
         "Written `D` in element 4: folders with sampled documents never borrow."],
        [], "folder_seed", {"template": _NEAR, "sources": ("own", "same_snc"), "else": _GIST},
        ["No LLM call of its own: the texts of `n` and `g`."]),
    Strategy(
        "s", "text", "Gist label + own + similar SNC: borrows from folders with the same or a similar SNC",
        "Does it matter which documents a folder borrows?",
        ["As `n`, but a folder borrows from folders with the same SNC, then with a similar SNC, and never from the same "
         "box. If they have no documents, it keeps its gist label (`g`).",
         "Written `D` in element 4: folders with sampled documents never borrow."],
        [], "folder_seed", {"template": _NEAR, "sources": ("own", "same_snc", "similar_snc"), "else": _GIST},
        ["No LLM call of its own: the texts of `n` and `g`."]),
    Strategy(
        "w", "text", "Gist label + web: the prompt of `g` plus web notes on the folder's subject",
        "Does outside knowledge from a web search improve the descriptions written from metadata only?",
        ["A web search (SUSHI/NTCIR domains blocked) writes 100-150 words of notes per distinct folder label.",
         "The prompt of `g` gets those notes plus one paragraph on how to use them; nothing else changes.",
         "One set of descriptions for all samples."],
        [("Web-search prompt", [("FOLDER_PROMPT", "web:FOLDER_PROMPT")]),
         ("Description prompt", [("DescribeFolderWeb", "sig:DescribeFolderWeb")])],
        "folder", {"path": f"web/{_FOLDER}/folders.json", "notes": "web/notes/folders.json"}, [INVALID_NOTE]),
    Strategy(
        "j", "text", "Gist label + own + near + web: the prompt of `n` plus the web notes of `w`",
        "Do web notes add to descriptions that already read documents?",
        ["The documents of `n` and the web notes of `w` in one prompt.", "One set of descriptions **per sample**."],
        [("Web-search prompt", [("FOLDER_PROMPT", "web:FOLDER_PROMPT")]),
         ("Description prompt", [("DescribeFolderWithEvidenceWeb", "sig:DescribeFolderWithEvidenceWeb")])],
        "folder_seed", {"template": f"web/{_FOLDER_EV}/seed_{{seed}}.json", "notes": "web/notes/folders.json"},
        [INVALID_NOTE]),

    # ── query text (element 2) ───────────────────────────────────────────────
    Strategy(
        "-", "query", "User query: no LLM text",
        "The baseline: the topic text alone.",
        ["The query is the title, or `title. description`."],
        [], "query"),
    Strategy(
        "R", "query", "Related SNC: the query plus the codes it could be filed under",
        "Does predicting where the documents would have been filed (SNC codes) help?",
        ["The LLM picks 3-5 SNC codes from the 378 used in the collection, plus 10-15 subject terms.",
         "Query text = `query. <meanings of the codes> <subject terms>` (raw codes are dropped)."],
        [("Prompt", [("PredictFiling", "sig:PredictFiling")])],
        "query", {"set": "hw"}, [INVALID_NOTE]),
    Strategy(
        "G", "query", "Gist query: the query restated in the records' language",
        "Does restating the need in the vocabulary of the period's records help?",
        ["The LLM writes one 80-120 word paragraph plus 15-20 related concepts.",
         "Query text = `query. <core themes> <related concepts, comma-joined>`."],
        [("Prompt", [("CoreThemes", "sig:CoreThemes")])],
        "query", {"set": "hw"}, [INVALID_NOTE]),
    Strategy(
        "W", "query", "Gist query + web: the prompt of `G` plus web notes on the topic",
        "Does outside knowledge from a web search improve the gist query?",
        ["A web search writes 120-200 words of notes per topic and formulation.",
         "The prompt of `G` gets the notes plus one paragraph on how to use them."],
        [("Web-search prompt", [("TOPIC_PROMPT", "web:TOPIC_PROMPT")]),
         ("Gist prompt", [("CoreThemesWeb", "sig:CoreThemesWeb")])],
        "query", {"set": "web", "notes": "web/notes/topics.json"}, [INVALID_NOTE]),
]

SLOT_LABELS = {"sample": SAMPLE, "qf": QF, "query": QUERY, "text": TEXT, "ranker": RANKER}


def used_values(slot: str, runs) -> set:
    """Slot values of the LLM runs."""
    return {i.slots.get(slot) for i in runs.values() if i.family == "luna"}


def strategies_for(slot: str, runs) -> List[Strategy]:
    """The strategies of a slot that some run uses (runs: utils_runs.scan_runs)."""
    used = used_values(slot, runs)
    return [s for s in STRATEGIES if s.slot == slot and s.code in used]


def check_registry(runs) -> List[str]:
    """Texts used by a run that have no registry entry (should be empty). '-' = a run without a folder text."""
    known = {(s.slot, s.code) for s in STRATEGIES} | {("text", "-")}
    return sorted(f"{slot}={v}" for slot in ("text", "query") for v in used_values(slot, runs) if (slot, v) not in known)
