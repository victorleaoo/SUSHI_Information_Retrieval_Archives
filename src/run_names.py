"""
run_names.py
------------
Codec for run names. The single source of truth shared by the runner, the rename scripts and the web app.

1. The current names (since 2026-12-30): Table tab:runkey of the paper, used in all_runs_luna/. See RUN_NAME, `parse_run`
   and `doc_letter` at the end of this module.

    U5.TD-G.W.TONS.s--2.ne

2. The names before that, for the runs made before the weights were tuned for LLM text (all_runs_luna_untuned/, local only;
   in git under the tag `runs-before-tuning`). Everything else in this module is about them. Their folders use six elements
   since 2026-12-27, with a five-character element 2 and other letters (second half of this module):

    U5.TD-GP.W.TOVS.s--2.vc

The nine-segment names below are the former folder names. They stay in use as the internal key, because they keep the
retrieval config apart from the LLM texts (nine_part: folder name -> key; folder_name: key -> folder name):

    U5 . TD- . W . TOFS . s---2 . c . gv . --G-P . R
                                      │    │       └ 9 reranker    (1 char)  `-` none · `R` LLM listwise rerank
                                      │    └ 8 query text          (5 chars) [H][F][G][I|M][P|A]
                                      └ 7 folder text              (2 chars) [generator][grounding]

Runs left out at that time (HyDE, handbook, two baselines, the ColBERT + embeddings fusion `n1`) and the `c1` fusions,
whose name would collide, keep their former names in runs_not_covered/ (gitignored; NOT_COVERED.tsv lists them). A reranked
run (runs_not_covered/all_runs_luna_rerank/) is its first stage's name plus `.R`: U5.TD---.W.TOGS.s--2.gc.R.

Internally (info.json, data/llm_calls_luna paths, the web app's strategy registry) the factors keep their
descriptive codes: table (PLAIN, FLAUG, ...), column (BASE, DOC, ...), query_set (hw, QCV, ...), reranker
(None, RRN). This module translates between the two.
"""

import os
import re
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
    """Folder name of a luna run: run_name('U5', 'TD-', 'W.TOFS.s---2.c', 'FLEV', 'CT', 'QCV') ->
    'U5.TD-GP.W.TOVS.s--2.vc' (the former name for a run without a six-element one)."""
    return folder_name(f"{sample}.{qf}.{config}.{encode_llm(table, column, query_set, reranker)}")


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


# ──────────────────────────────────────────────────────────────────────────────
# Six-element names: the LLM text sits in the elements of the steps that use it
#
#     U5 . TD-GP . W . TOVS . s--2 . vc
#          │  ││         │      │     │└ ranker over all folder labels (b c e, or a fusion: x y z)
#          │  ││         │      │     └ folder text in the ALLFL index (lowercase)
#          │  ││         │      └ [m|s][x][d][1|2|3], as in the EVIA paper (the old names had one dash too many)
#          │  ││         └ folder text in the folder-label field of the sampled documents (uppercase)
#          │  │└ prompt: `-` hand-written, `P` GEPA held-out, `A` GEPA on all topics
#          │  └ LLM query text, appended to the user query: `F` Filing, `G` gist, `I` gist using internet notes
#          └ user query
#
# HyDE and handbook runs have no six-element name and keep the old one. A reranked run ends in `.R`.
#
# Fusion weights are not in the name. The nine-segment key has them: `x1 y1 z1` (and `b1 e1` fused with the documents)
# weigh every list 1.0, and are written without the `1` (2026-12-27). `c` fused with the documents weighs ColBERT 0.65; its
# weight-1 version `c1` would get the same name, so it has none. Neither has `n1` (ColBERT + embeddings), left out.
# ──────────────────────────────────────────────────────────────────────────────
FOLDER_LETTER: Dict[str, str] = {
    "PLAIN": "F", "FLAUG": "G", "FLEV": "V", "FLEVOWN": "D", "FW": "I", "FWEV": "J",
    "FLOPTCV": "P", "FLOPTALL": "A", "FDQ": "H", "FDQK": "K", "FDQF": "L", "FDQKF": "Q",
}
QUERY_LETTERS: Dict[Tuple[str, str], str] = {
    ("BASE", "hw"): "--",
    ("FL", "hw"): "F-", ("FL", "QCV"): "FP", ("FL", "QALL"): "FA",
    ("CT", "hw"): "G-", ("CT", "QCV"): "GP", ("CT", "QALL"): "GA",
    ("CT", "QWEB"): "I-",
}
_FOLDER_LETTER_DECODE = {v: k for k, v in FOLDER_LETTER.items()}
_QUERY_LETTERS_DECODE = {v: k for k, v in QUERY_LETTERS.items()}

_SIX_NAME = re.compile(
    r"(?P<sample>A-|[UK][1-5])\.(?P<qf>[T-][D-][N-])(?P<query>[FGI-][PA-])\.(?P<scoring>[BCEXYZLVW-])"
    r"\.(?P<fields>[T-][O-][FGVDIJPAHKLQ-][S-])\.(?P<propagation>[ms-][x-][d-][123-])"
    r"\.(?P<allfl>--|[fgvdijpahklq][bcexyz])")


def four_char_propagation(old: str) -> str:
    """'s---2' -> 's--2', '-' -> '----': element 5 as in the EVIA paper. ValueError for `ms--2`, which combines two
    alternatives of the same character. A four-character form is returned unchanged."""
    if old in ("-", "----"):
        return "----"
    letters, rank = old[:-1].replace("-", ""), old[-1]
    snc = "".join(c for c in letters if c in "ms")
    if len(snc) > 1 or set(letters) - set("msxd") or rank not in "123":
        raise ValueError(f"no four-character form for {old!r}")
    return (snc or "-") + ("x" if "x" in letters else "-") + ("d" if "d" in letters else "-") + rank


def _ranker_letter(scoring: str, partner: str) -> str:
    """Element 6's ranker for the key's partner code: 'x1' -> 'x'. ValueError for a weighting that has no name."""
    equal_weight = partner.endswith("1")
    if partner == "n1":
        raise ValueError("n1 was left out: no code for ColBERT + embeddings")
    if equal_weight != (partner[0] in "xyz" or (scoring != "-" and partner[0] in "be")):
        raise ValueError(f"{partner} on {scoring}: another weighting has this name")
    return partner[0]


def six_name(sample: str, qf: str, config: str, table: str, column: str, query_set: str = "hw") -> str:
    """six_name('U5', 'TD-', 'W.TOFS.s---2.c', 'FLEV', 'CT', 'QCV') -> 'U5.TD-GP.W.TOVS.s--2.vc'. `config` is the
    runner's (old elements 3-6). ValueError when the run has no six-element name."""
    column = "BASE" if column == "BASENQ" else column
    letters = QUERY_LETTERS.get((column, query_set or "hw"))
    if letters is None:
        raise ValueError(f"no six-element code for the query text {column}/{query_set}")
    scoring, fields, propagation, partner = config.split(".")
    text = FOLDER_LETTER[table]
    if fields[2] == "F":
        fields = fields[:2] + text + fields[3]
    elif partner == "-" and table != "PLAIN":
        raise ValueError(f"{config} uses no folder text, so {table} cannot be named")
    allfl = "--" if partner == "-" else text.lower() + _ranker_letter(scoring, partner)
    return f"{sample}.{qf}{letters}.{scoring}.{fields}.{four_char_propagation(propagation)}.{allfl}"


def parse_six(name: str) -> Optional[Dict[str, Optional[str]]]:
    """The parts of a six-element name, or None for any other name. doc_table / allfl_table: the folder text of
    element 4 / element 6 (None when that place is not used)."""
    m = _SIX_NAME.fullmatch(name)
    if not m or m["query"] not in _QUERY_LETTERS_DECODE:
        return None
    column, query_set = _QUERY_LETTERS_DECODE[m["query"]]
    return {"sample": m["sample"], "qf": m["qf"], "column": column, "query_set": query_set,
            "scoring": m["scoring"], "fields": m["fields"], "propagation": m["propagation"],
            "doc_table": _FOLDER_LETTER_DECODE.get(m["fields"][2]),
            "allfl_table": _FOLDER_LETTER_DECODE.get(m["allfl"][0].upper()),
            "allfl_ranker": None if m["allfl"] == "--" else m["allfl"][1:]}


def llm_to_six(name: str) -> str:
    """Nine-segment name -> six-element name. ValueError for HyDE and handbook runs and for `c1` and `n1`."""
    parts = name.split(".")
    table, column, query_set, reranker = decode_llm(*parts[N_BASE_SEGMENTS:])
    name = six_name(parts[0], parts[1], ".".join(parts[2:N_BASE_SEGMENTS]), table, column, query_set)
    return name if reranker is None else f"{name}.{RERANK_CODE[reranker]}"


def legacy_to_evia(name: str) -> str:
    """all_runs/ name -> the form printed in the EVIA paper: only element 5 changes (an `.OfficialECF` ending stays)."""
    parts = name.split(".")
    parts[4] = four_char_propagation(parts[4])
    return ".".join(parts)


# ──────────────────────────────────────────────────────────────────────────────
# Folder name <-> nine-segment key, and the runs the notation does not cover
# ──────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
NOT_COVERED_ROOT = os.path.join(PROJECT_ROOT, "runs_not_covered")


def evia_config(config: str) -> str:
    """Retrieval config with element 5 in four characters: 'W.TOFS.s---2.c' -> 'W.TOFS.s--2.c'."""
    scoring, fields, propagation, partner = config.split(".")
    try:
        propagation = four_char_propagation(propagation)
    except ValueError:                                 # ms--2
        pass
    return f"{scoring}.{fields}.{propagation}.{partner}"


def nine_part(name: str) -> Optional[str]:
    """The nine-segment key of an LLM run, from its folder name in either notation; None for any other name.
    'U5.TD-GP.W.TOVS.s--2.vc' -> 'U5.TD-.W.TOFS.s---2.c.gv.--G-P.-'."""
    if is_llm_name(name):
        return name
    reranker = "RRN" if name.endswith("." + RERANK_CODE["RRN"]) else None
    p = parse_six(name[:-2] if reranker else name)
    if p is None:
        return None
    tables = {t for t in (p["doc_table"], p["allfl_table"]) if t}
    if len(tables) > 1:
        raise ValueError(f"{name}: two different folder texts have no nine-segment key")
    fields = p["fields"][:2] + ("F" if p["doc_table"] else "-") + p["fields"][3]
    prop = p["propagation"]
    prop = "-" if prop == "----" else f"{prop[:3]}-{prop[3]}"
    ranker = p["allfl_ranker"] or "-"
    if ranker in "xyz" or (ranker in "be" and p["scoring"] != "-"):
        ranker += "1"                                  # equal weights (see _ranker_letter)
    config = f"{p['scoring']}.{fields}.{prop}.{ranker}"
    return f"{p['sample']}.{p['qf']}.{config}." + encode_llm(tables.pop() if tables else "PLAIN", p["column"],
                                                            p["query_set"], reranker)


def folder_name(name: str) -> str:
    """The six-element folder name of a run given by its nine-segment key; a name with no six-element form is
    returned unchanged."""
    if not is_llm_name(name):
        return name
    try:
        return llm_to_six(name)
    except ValueError:
        return name


def not_covered_group(name: str) -> Optional[str]:
    """The subfolder of runs_not_covered/ an LLM run belongs in, or None for a run of the study."""
    key = nine_part(name)
    if key is None:
        return None
    parts = key.split(".")
    _, column, query_set, _ = decode_llm(*parts[N_BASE_SEGMENTS:])
    if query_set == "QHB":
        return "handbook"
    if column in ("DOC", "DOCFL"):
        return "hyde"
    if parts[5] == "c1":
        return "equal_weight_fusion"
    if parts[5] == "n1":
        return "colbert_embeddings_fusion"
    return None


def run_dir(root: str, name: str) -> str:
    """Folder of an LLM run given in either notation: in `root`, or in runs_not_covered/ when it was set aside."""
    path = os.path.join(root, folder_name(name))
    group = not_covered_group(name)
    if group and not os.path.isdir(path):
        aside = os.path.join(NOT_COVERED_ROOT, group, nine_part(name))
        if os.path.isdir(aside):
            return aside
    return path


# ──────────────────────────────────────────────────────────────────────────────
# The current names (2026-12-30): Table tab:runkey of the paper, methodology.tex
#
#     U5 . TD-G . W . TONS . s--2 . ne
#
# Two things are not in the table: the folder texts `m` and `s`, which borrow from fewer folders than `n`, and that they are
# written `D` in element 4. Sampled documents belong to folders with documents, which never borrow, so `d`, `m`, `s` and `n`
# give training document search the same text. A run with `n` is written `N` there, so that the same letter in elements 4
# and 6 means the same text; training document search alone is `D`.
# ──────────────────────────────────────────────────────────────────────────────
QUERY_TEXTS = "-RGW"          # element 2, 4th character
FOLDER_TEXTS = "fgdnwjms"     # element 6, 1st character; uppercase in element 4 (doc_letter)

RUN_NAME = re.compile(
    r"(?P<sample>A-|[UK][1-5])\.(?P<qf>[T-][D-][N-])(?P<query>[RGW-])\.(?P<scoring>[BCEXYZLVW-])"
    r"\.(?P<fields>[T-][O-][FGDNWJ-][S-])\.(?P<propagation>[ms-][x-][d-][123-]|n--[123])"
    r"\.(?P<allfl>--|[fgdnwjms][bcexyz])")


def doc_letter(text: str) -> str:
    """Element 4's letter of a run whose folder text is `text`: 'n' -> 'N', 'm' -> 'D'."""
    return "D" if text in "ms" else text.upper()


def parse_run(name: str) -> Optional[Dict[str, str]]:
    """The parts of a current run name, or None for any other name. `docs` is elements 3-4 without the folder text
    ('W.TO*S'; '-' = the sampled documents are not searched), `text` the folder text by its element 6 letter ('-' = none)
    and `ranker` the one of folder label search ('-' = none):
    'U5.TD-G.W.TONS.s--2.ne' -> U5, TD-, G, W.TO*S, s--2, n, e."""
    m = RUN_NAME.fullmatch(name)
    if not m:
        return None
    letter, allfl = m["fields"][2], m["allfl"]
    text = allfl[0] if allfl != "--" else letter.lower()
    if allfl != "--" and letter != "-" and letter != doc_letter(text):
        return None                                    # two different folder texts
    docs = "-" if m["scoring"] == "-" else f"{m['scoring']}.{m['fields'][:2]}{'-' if letter == '-' else '*'}{m['fields'][3]}"
    return {"sample": m["sample"], "qf": m["qf"], "query": m["query"], "docs": docs, "propagation": m["propagation"],
            "text": text, "ranker": allfl[1]}
