"""
run_names.py
------------
Codec for the LLM segments of a run name (RUN_NOTATION.md §5). The single source of truth shared by the
runner, the rename script and the web app.

A luna run name is the six base segments plus three LLM segments, always present:

    U5 . TD- . W . TOFS . s---2 . c . gv . --G-P . R
                                      │    │       └ 9 reranker    (1 char)  `-` none · `R` LLM listwise rerank
                                      │    └ 8 query text          (5 chars) [H][F][G][I|M][P|A]
                                      └ 7 folder text              (2 chars) [generator][grounding]

Lowercase = the technique applied to the folder side, uppercase = the same technique on the query side.

Internally (info.json, data/llm_calls_luna paths, the web app's strategy registry) the factors keep their
descriptive codes: table (PLAIN, FLAUG, ...), column (BASE, DOC, ...), query_set (hw, QCV, ...), reranker
(None, RRN). This module translates between the two.
"""

from typing import Dict, Optional, Tuple

# Segment 7: folder-side table -> [generator][grounding]
FOLDER_CODE: Dict[str, str] = {
    "PLAIN": "--",      # plain folder label
    "FLAUG": "g-",      # gist: core themes + related concepts, from the classification only
    "FLEV": "gv",       # gist grounded in sampled docs (e-v-idence): own docs, else borrowed
    "FLEVOWN": "go",    # gist grounded in the folder's own docs only (FL-aug text elsewhere)
    "FW": "i-",         # gist written with internet (web) notes
    "FWEV": "iv",       # gist with internet notes + sampled-doc evidence
    "FLOPTCV": "p-",    # gist from a GEPA-optimized prompt, held-out (2-fold CV)
    "FLOPTALL": "a-",   # gist from a GEPA-optimized prompt trained on all topics (in-sample)
    "FDQ": "h-",        # hypothetical queries (Doc2Query subject headings)
    "FDQK": "k-",       # headings + keywords
    "FDQF": "f-",       # headings + facets
    "FDQKF": "q-",      # headings + keywords + facets (the full Doc2Query answer)
}

# Segment 8, positions 1-3: query-side column -> [H][F][G]
QUERY_TEXT_CODE: Dict[str, str] = {
    "BASE": "---",      # plain query
    "DOC": "H--",       # + hypothetical documents (HyDE)
    "FL": "-F-",        # + predicted filing (SNC meanings + subject terms)
    "DOCFL": "HF-",     # + both
    "CT": "--G",        # + gist: core themes + related concepts
}

# Segment 8, positions 4-5: who wrote the query text -> [I][P|A]
QUERY_PROMPT_CODE: Dict[str, str] = {
    "hw": "--",         # hand-written prompts
    "QWEB": "I-",       # hand-written + internet (web) notes
    "QHB": "M-",        # hand-written Filing + the Records Classification Handbook (manual) entries
    "QCV": "-P",        # GEPA-optimized prompt, held-out (2-fold CV)
    "QALL": "-A",       # GEPA-optimized prompt trained on all topics (in-sample)
}

# Segment 9
RERANK_CODE: Dict[Optional[str], str] = {None: "-", "RRN": "R"}

_FOLDER_DECODE = {v: k for k, v in FOLDER_CODE.items()}
_QTEXT_DECODE = {v: k for k, v in QUERY_TEXT_CODE.items()}
_QPROMPT_DECODE = {v: k for k, v in QUERY_PROMPT_CODE.items()}
_RERANK_DECODE = {v: k for k, v in RERANK_CODE.items()}

N_BASE_SEGMENTS = 6


def encode_llm(table: str, column: str, query_set: str = "hw", reranker: Optional[str] = None) -> str:
    """'FLEV', 'CT', 'QCV', None -> 'gv.--G-P.-'. `column` BASENQ is the runner's alias of BASE."""
    column = "BASE" if column == "BASENQ" else column
    return f"{FOLDER_CODE[table]}.{QUERY_TEXT_CODE[column]}{QUERY_PROMPT_CODE[query_set or 'hw']}." \
           f"{RERANK_CODE[reranker]}"


def decode_llm(folder: str, query: str, rerank: str) -> Tuple[str, str, str, Optional[str]]:
    """'gv', '--G-P', '-' -> ('FLEV', 'CT', 'QCV', None). Raises KeyError on an unknown code."""
    return (_FOLDER_DECODE[folder], _QTEXT_DECODE[query[:3]], _QPROMPT_DECODE[query[3:]],
            _RERANK_DECODE[rerank])


def is_llm_name(name: str) -> bool:
    """True for a name with the three LLM segments (9 segments; legacy names have 6 or 7)."""
    parts = name.split(".")
    if len(parts) != N_BASE_SEGMENTS + 3:
        return False
    try:
        decode_llm(*parts[N_BASE_SEGMENTS:])
    except KeyError:
        return False
    return True


def run_name(sample: str, qf: str, config: str, table: str, column: str, query_set: str = "hw",
             reranker: Optional[str] = None) -> str:
    """Full luna run name: run_name('U5', 'TD-', 'W.TOFS.s---2.c', 'FLEV', 'CT', 'QCV')."""
    return f"{sample}.{qf}.{config}.{encode_llm(table, column, query_set, reranker)}"


# Old (descriptive) name -> new name, for the one-off rename and for reading old references.
_OLD_QUERY_SETS = ("QCV", "QALL", "QWEB")


def old_to_new(old: str) -> str:
    """'U5.TD-.W.TOFS.s---2.c.FLEV.CT.QCV.RRN' -> 'U5.TD-.W.TOFS.s---2.c.gv.--G-P.R'."""
    parts = old.split(".")
    base, rest = parts[:N_BASE_SEGMENTS], parts[N_BASE_SEGMENTS:]
    reranker = None
    if rest and rest[-1] == "RRN":
        reranker, rest = "RRN", rest[:-1]
    table, column, *tail = rest
    query_set = tail[0] if tail else "hw"
    if query_set not in _OLD_QUERY_SETS + ("hw",) or len(tail) > 1:
        raise ValueError(f"unrecognized old run name: {old!r}")
    return ".".join(base) + "." + encode_llm(table, column, query_set, reranker)
