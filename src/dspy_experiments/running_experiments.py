"""Retrieval runs for the luna generations, from scratch, for T, TD and TDN.

Tables per query type, over 10 configurations:

  PLAIN    plain folder label     columns BASE, DOC, FL, DOCFL, CT
  FLAUG    folder-label aug (no   columns BASE, FL, DOCFL, CT
           evidence) on the doc field and on the ALLFL ranker/partner
  FLEV     folder-label aug with  columns BASE, FL, CT
           evidence, one set per seed; ALLFL rows only, seeds that have a seed_<s>.json
  FLOPTCV     FLAUG with the GEPA-optimized folder instructions, 2-fold cross-validated: every
              folder is described by folder_A and by folder_B, and each topic is searched on the
              index of the program trained on the other fold (as opt_cv on the query side)
  FLOPTALL    FLAUG with the folder instruction GEPA optimized on all 45 topics (in-sample)
  FLEVOPTCV   FLEV with the fold programs' instructions transferred to the evidence prompt
  FLEVOPTALL  FLEV with folder_ALL's instruction transferred to the evidence prompt
  FDQ         as FLAUG, with Doc2Query folder text (Step 8, generation/generate_d2q.py): the search
              topics (subject headings) that would lead to the folder, written from its classification alone
  FDQK        FDQ plus the keywords of the same answer
  FDQF        FDQ plus the facets of the same answer
  FDQKF       FDQ plus the keywords and the facets
  FW          as FLAUG, with the folder text written with web notes on its label's subject (Step 9,
              generation/generate_web.py): the hand-written prompt, fields and lengths, plus the notes
  FWEV        as FLEV, with the evidence descriptions written with FW's web notes (dissertation_plan.md
              E3, generation/generate_web_grounded.py)
  FLEVOWN     as FLEV, with FL-ev's description only where its evidence is the folder's own documents and
              FL-aug's elsewhere (no LLM call: generation/own_only.py; reanalysis_e2b.md §7, suggestion 6)
The default --tables is PLAIN FLAUG FLEV; the optimized folder tables, the FDQ* tables and FW run only when named.

Query columns: BASE = the plain query, no generated text (PLAIN.BASE is the no-LLM baseline; on any other table
it measures that table's folder text alone), DOC = the 3 hypothetical passages, FL = the predicted filing (label_text +
subject_terms), DOCFL = both (run_generator's 'AUG'), CT = core themes + related concepts.

Output: <out>/<run name>/ (run_names.run_name, the six-element notation of the paper; e.g. TD, W.TOFS.s---2.c:
PLAIN/BASE is U5.TD---.W.TOFS.s--2.fc, FLEV/CT on the opt_cv set U5.TD-GP.W.TOVS.s--2.vc) with one metrics JSON per seed (the
resume marker), the top-20 folder ranking per seed under runs/, and the evaluator's aggregates.

Every generation is read from a set directory under --luna-root (data/llm_calls_luna):
  folder side: FLAUG and FLEV from hw/, the *CV tables from opt_cv/, the *ALL tables from opt_all/,
               FDQ from d2q/, FDQK from d2q_k/, FDQF from d2q_f/, FDQKF from d2q_kf/, FW from web/
               (FOLDER_SIDES; files named by common.folder_desc_path / evidence_path)
  query side (--query-set, one or more, run one after the other in the same process):
  hw       hand-written prompts (Step 2)                                  no suffix
  opt_cv   GEPA, 2-fold cross-validated: each topic's text comes from     .QCV
           the prompt optimized on the other fold
  opt_all  GEPA on all 45 topics (in-sample)                              .QALL
  web      hand-written Core Themes with web notes (Step 9): CT only,     .QWEB
           on PLAIN, FLAUG, FLEV, FLEVOWN, FW and FWEV, uniform sample only (SET_SCOPE)
  handbook Filing with each code's Records Classification Handbook        .QHB
           entry (handbook.py): FL and DOCFL only (DOCFL with hw's HyDE passages), on PLAIN, FLAUG and FLEV,
           uniform sample only (SET_SCOPE)
The other sets skip BASE: it searches the plain query, so it is the hw run.
Run one process at a time: BM25 index directories are named after the current second.

--fixes order qlen clean runs with retrieval fixes (FIXES; reports/dissertation_plan.md E1) into their own
--out, all_runs_luna_fix/<fixes joined by +>/ by default. --evidence-doc-side gives FLEV its doc-side rows:
each seed's sample carries that seed's evidence descriptions, and the hybrids that seed's ALLFL partner.

--sampling uneven runs FLEV (and FWEV, E3c) with the descriptions grounded in the uneven sample
(<set>/.../2_folder_context_uneven/seed_<s>.json, from ecf/random_generated/ECF_UNEVEN_Random_Seed_<s>.json):
run names start with K5 instead of U5, and only FLEV and FWEV are allowed. They have ALLFL rows only, which
search every folder's label and no sampled document, so the sample reaches these runs only through
the descriptions; PLAIN's and FLAUG's ALLFL runs are the same under either sampling.

Equal-weight ALLFL fusions (2026-12-26, reports/allfl_fusion_runs.md, scripts/run_allfl_fusion.sh): -.----.-.x1/y1/z1/n1
rank the folders by a fusion of the ALLFL rankers (src/allfl_fusion.py), and W.TOFS.s---2.x1/y1/z1/n1/b1/c1/e1 fuse the
document side with an ALLFL list at weight 1.0 instead of 0.65. They run only when named in --configs. --one-pass
answers every --query-set from the same indexes, instead of building them again for each set.

How it differs from run_new_experiments.py (same numbers, much less work):
  - Loop order is seed -> index -> (query type x query variant). Each distinct index
    (BM25 untuned/tuned TOFS, BM25 F, Embeddings TOFS, ColBERT TOFS; plain and FL-aug label)
    is built once per seed and answers every query; C/E/W/W.c/W.s---2.-/W.s---2.c are derived from
    the same raw rankings by the existing RRF / expansion / hybrid-fusion code.
  - The ALLFL rankers (plain, FL-aug) are seed-independent: computed once, and reused as
    the hybrid partner for every seed.
  - ColBERT is scored exactly (MaxSim against every document, top 100), not through a PLAID
    index: PLAID's build is random even with seeds fixed, so one ALLFL ColBERT index gave
    nDCG@5 anywhere in 0.118-0.161 across the old 30 identical runs.
  - Model weights are loaded once; query encodings are cached.

Usage (project root):
  python -m src.dspy_experiments.running_experiments --dry-run
  python -m src.dspy_experiments.running_experiments --parity-check
  nohup python -m src.dspy_experiments.running_experiments \
      > data/llm_calls_luna/logs/running_experiments.out 2>&1 &
  python -m src.dspy_experiments.running_experiments --query-types T --tables plain \
      --configs=W.TOFS.-.c,-.----.-.b --seeds 1 42
  python -m src.dspy_experiments.running_experiments --query-set opt_cv --dry-run
  nohup python -m src.dspy_experiments.running_experiments --query-set opt_cv \
      > data/llm_calls_luna/logs/running_experiments_opt_cv.out 2>&1 &
  nohup python -m src.dspy_experiments.running_experiments --tables FLOPTCV FLOPTALL \
      --query-set hw opt_cv opt_all > data/llm_calls_luna/logs/running_experiments_flopt.out 2>&1 &
  nohup python -m src.dspy_experiments.running_experiments --sampling uneven \
      --query-set hw opt_cv opt_all > data/llm_calls_luna/logs/running_experiments_k5.out 2>&1 &
  nohup python -m src.dspy_experiments.running_experiments --tables FDQ FDQK FDQF FDQKF \
      --query-set hw opt_cv opt_all > data/llm_calls_luna/logs/running_experiments_d2q.out 2>&1 &
  nohup python -m src.dspy_experiments.running_experiments --tables PLAIN FLAUG FLEV FW \
      --query-set hw web > data/llm_calls_luna/logs/running_experiments_web.out 2>&1 &
"""
import argparse
import contextlib
import io
import json
import os
import re
import shutil
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd
import torch
from tqdm import tqdm

from src.dspy_experiments.common import (LUNA_ROOT, PROJECT_ROOT, SAMPLINGS, evidence_path, folder_desc_path,
                                         load_json, load_sample, log)

# run_generator.py uses bare imports and a cwd-relative RGdistribution.xlsx, so import it from src/.
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
LAUNCH_DIR = os.getcwd()  # relative --luna-root / --out resolve against this, not src/
sys.path.insert(0, SRC_DIR)
os.chdir(SRC_DIR)
from allfl_fusion import ALLFL_FUSIONS, allfl_components, fuse_allfl  # noqa: E402
from hybrid_models import perform_hybrid_fusion  # noqa: E402
from models import BM25Model, EmbeddingsModel, get_best_device  # noqa: E402
from pylate import models as pylate_models  # noqa: E402
from run_names import run_name  # noqa: E402
from run_generator import (RANDOM_SEED_LIST, RunGenerator, build_augmentation_text,  # noqa: E402
                           build_core_themes_augmentation_text)
from sentence_transformers import util  # noqa: E402

try:  # the per-model "Loading weights" bars only clutter the nohup log
    from transformers.utils import logging as _hf_logging
    _hf_logging.disable_progress_bar()
except ImportError:
    pass

TOFS =["title", "ocr", "folderlabel", "summary"]
ALLFL = ["folderlabel"]
QUERY_TYPES = ["T", "TD", "TDN"]
QT_TAGS = {"T": "T--", "TD": "TD-", "TDN": "TDN"}
DOCS_PER_BOX = 5
EXPANSION_CEILING_K = 2
TOP_RUN_DEPTH = 20
COLBERT_K = 100  # same depth ColBERTModel.search returned

# Retrieval fixes (reports/dissertation_plan.md, E1), off by default: the main tables run without them, and a
# run with any of them writes to its own --out (all_runs_luna_fix/<fixes>/ by default).
BLOB_ORDER = ["title", "folderlabel", "summary", "ocr"]
COLBERT_QLEN_CAP = 256
FIXES = {
    "order": "doc-side text blob as title, folderlabel, summary, OCR (Embeddings and ColBERT truncate the end; "
             "in the original title, OCR, folderlabel, summary order they mostly never read the label)",
    "qlen": f"ColBERT query length max(32, query tokens), at most {COLBERT_QLEN_CAP} (queries of up to 32 "
            f"tokens are unchanged)",
    "clean": "BM25 query cleaner turns punctuation into a space instead of deleting it",
}

# column -> query variant (None = plain query); the variant names are run_generator's
QUERY_VARIANTS = {"BASE": None, "DOC": "DOC", "FL": "FL", "DOCFL": "AUG", "CT": "CT"}
TABLES = {
    "PLAIN": {"label": "plain", "columns": ["BASE", "DOC", "FL", "DOCFL", "CT"]},
    "FLAUG": {"label": "flaug", "columns": ["BASE", "FL", "DOCFL", "CT"]},
    "FLEV": {"label": "flev", "columns": ["BASE", "FL", "CT"]},
    "FLOPTCV": {"label": "floptcv", "columns": ["BASE", "FL", "DOCFL", "CT"]},
    "FLOPTALL": {"label": "floptall", "columns": ["BASE", "FL", "DOCFL", "CT"]},
    "FLEVOPTCV": {"label": "flevoptcv", "columns": ["BASE", "FL", "CT"]},
    "FLEVOPTALL": {"label": "flevoptall", "columns": ["BASE", "FL", "CT"]},
    # Doc2Query: FL (heading-like, as the search topics) and CT (FLAUG's own kind of text), no DOCFL
    "FDQ": {"label": "fdq", "columns": ["BASE", "FL", "CT"]},
    "FDQK": {"label": "fdqk", "columns": ["BASE", "FL", "CT"]},
    "FDQF": {"label": "fdqf", "columns": ["BASE", "FL", "CT"]},
    "FDQKF": {"label": "fdqkf", "columns": ["BASE", "FL", "CT"]},
    # Step 9: the plain query, Filing and Core Themes on web-informed folder text (no DOCFL, as in FDQ)
    "FW": {"label": "fw", "columns": ["BASE", "FL", "CT"]},
    # dissertation_plan.md E3: FLEV's evidence descriptions written with FW's web notes, one set per seed
    "FWEV": {"label": "fwev", "columns": ["BASE", "FL", "CT"]},
    # reanalysis_e2b.md §7, suggestion 6: FL-ev where the evidence is the folder's own, FL-aug elsewhere
    "FLEVOWN": {"label": "flevown", "columns": ["BASE", "FL", "CT"]},
}
DEFAULT_TABLES = ["PLAIN", "FLAUG", "FLEV"]
# folder-side label -> (set directory its descriptions are read from, one description set per seed?)
FOLDER_SIDES = {"flaug": ("hw", False), "flev": ("hw", True),
                "floptcv": ("opt_cv", False), "flevoptcv": ("opt_cv", True),
                "floptall": ("opt_all", False), "flevoptall": ("opt_all", True),
                "fdq": ("d2q", False), "fdqk": ("d2q_k", False), "fdqf": ("d2q_f", False),
                "fdqkf": ("d2q_kf", False), "fw": ("web", False), "fwev": ("web", True),
                "flevown": ("hw_ownonly", True)}
# Cross-validated set -> its fold programs, one description file each; a topic is searched on the
# descriptions of the program that applies to it (folds.json: splits[<program>]["apply_to"]).
CV_SPLITS = {"opt_cv": ["A", "B"]}
# query set -> run-name suffix; the set's files are under data/llm_calls_luna/<set>/
QUERY_SETS = {"hw": "", "opt_cv": ".QCV", "opt_all": ".QALL", "web": ".QWEB", "handbook": ".QHB"}
QUERY_FREE = {"BASE"}  # the plain-query column: the same for every query set, run with hw only
# A query set with text for some columns only, run on some tables only: set -> (tables, columns). Step 9's
# web notes reached Core Themes alone, and run where web_search.md 9.5 compares them, on the uniform sample.
# Every other set has every column of every table. Mirrored in build_luna_tables.
SET_SCOPE = {"web": ({"PLAIN", "FLAUG", "FLEV", "FLEVOWN", "FW", "FWEV"}, {"CT"}),     # FLEVOWN: 2026-12-18, RQ2 n/a cells
             "handbook": ({"PLAIN", "FLAUG", "FLEV"}, {"FL", "DOCFL"})}     # 2026-12-05, reports/handbook_fl.md

# --one-pass takes every table and every set at once: the GEPA sets then keep to the tables they were run on.
_GEPA_TABLES = {"PLAIN", "FLAUG", "FLEV", "FLEVOWN", "FLOPTCV", "FLOPTALL"}
ONE_PASS_TABLES = {"opt_cv": _GEPA_TABLES, "opt_all": _GEPA_TABLES}


def in_scope(query_set, table, column):
    tables, columns = SET_SCOPE.get(query_set, (None, None))
    return (tables is None or table in tables) and (columns is None or column in columns)

# Doc-side rankers: key -> (model, index fields, tuned BM25F weights). All share one training set.
DOC_RANKERS = {
    "bm25F": ("bm25", ["folderlabel"], False),
    "bm25u": ("bm25", TOFS, False),
    "bm25t": ("bm25", TOFS, True),
    "emb": ("embeddings", TOFS, None),
    "colbert": ("colbert", TOFS, None),
}
# ALLFL rankers, keyed by the config's last slot.
ALLFL_RANKERS = {"b": ("bm25", ALLFL, False), "c": ("colbert", ALLFL, None), "e": ("embeddings", ALLFL, None)}
# The name each ranker has in RunGenerator.apply_document_level_rrf (its weights are keyed by it).
RRF_NAME = {"bm25F": "bm25", "bm25u": "bm25", "bm25t": "bm25", "emb": "embeddings", "colbert": "colbert"}

RANKER_NAMES = {"bm25F": "BM25 F", "bm25u": "BM25 TOFS", "bm25t": "BM25-tuned TOFS", "emb": "Embeddings TOFS",
                "colbert": "ColBERT TOFS"}
ALLFL_NAMES = {"b": "BM25", "c": "ColBERT", "e": "Embeddings"}
ALLFL_NAMES.update({key: f"RRF({', '.join(ALLFL_NAMES[r] for r in rankers)}; equal weights)"
                    for key, rankers in ALLFL_FUSIONS.items()})
PARTNER_WEIGHT = 0.65  # perform_hybrid_fusion's default (document side 1.0); a config's partner_weight replaces it

W = ["bm25t", "emb", "colbert"]  # same order as run_new_experiments' models list
CONFIGS = {
    "B.--F-.-.-": {"rankers": ["bm25F"]},
    "B.TOFS.-.-": {"rankers": ["bm25u"]},
    "C.TOFS.-.-": {"rankers": ["colbert"]},
    "E.TOFS.-.-": {"rankers": ["emb"]},
    "W.TOFS.-.-": {"rankers": W},
    "W.TOFS.-.c": {"rankers": W, "partner": "c"},
    # 2026-12-13: propagation without ALLFL, the third cell of the propagation x ALLFL grid on W
    "W.TOFS.s---2.-": {"rankers": W, "expansion": ["similar_snc"]},
    "W.TOFS.s---2.c": {"rankers": W, "expansion": ["similar_snc"], "partner": "c"},
    "-.----.-.b": {"allfl": "b"},
    "-.----.-.c": {"allfl": "c"},
    "-.----.-.e": {"allfl": "e"},
}
DEFAULT_CONFIGS = list(CONFIGS)  # the equal-weight fusions below run only when named in --configs
CONFIGS.update({f"-.----.-.{key}": {"allfl": key} for key in ALLFL_FUSIONS})
CONFIGS.update({f"W.TOFS.s---2.{code}": {"rankers": W, "expansion": ["similar_snc"], "partner": key,
                                         "partner_weight": 1.0}
                for code, key in [*((k, k) for k in ALLFL_FUSIONS), ("b1", "b"), ("c1", "c"), ("e1", "e")]})


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

@dataclass
class Experiment:
    qt: str
    table: str
    config: str
    column: str
    seeds: list = field(default_factory=list)  # empty = one seed-independent run
    query_set: str = "hw"
    prefix: str = "U5"  # the sampling (common.SAMPLINGS)

    @property
    def name(self):
        # run_names takes the set by its suffix code (QCV, QALL, QWEB; hw = none)
        return run_name(self.prefix, QT_TAGS[self.qt], self.config, self.table, self.column,
                        QUERY_SETS[self.query_set].lstrip(".") or "hw")

    @property
    def query(self):
        return self.qt, QUERY_VARIANTS[self.column], self.query_set

    @property
    def label(self):
        return TABLES[self.table]["label"]

    @property
    def cfg(self):
        return CONFIGS[self.config]


def per_seed(label):
    """Whether a folder-side label has its own descriptions per seed (the evidence tables)."""
    return FOLDER_SIDES.get(label, (None, False))[1]


def build_experiments(query_types, tables, configs, seeds, evidence_seeds, query_set="hw", prefix="U5",
                      evidence_doc_side=False):
    """evidence_seeds: {per-seed label: seeds that have a seed_<s>.json}. evidence_doc_side: the evidence
    tables get their doc-side rows too (each seed's sample carries that seed's descriptions)."""
    exps = []
    for qt in query_types:
        for table in tables:
            label = TABLES[table]["label"]
            for config in configs:
                cfg = CONFIGS[config]
                if per_seed(label) and "allfl" not in cfg and not evidence_doc_side:
                    continue  # by default the evidence tables have ALLFL rows only
                if per_seed(label):
                    run_seeds = [s for s in seeds if s in evidence_seeds[label]]
                    if not run_seeds:
                        continue  # no evidence generated yet (an empty seed list means seed-independent)
                else:
                    run_seeds = [] if "allfl" in cfg else list(seeds)
                for column in TABLES[table]["columns"]:
                    if (query_set != "hw" and column in QUERY_FREE) or not in_scope(query_set, table, column):
                        continue
                    exps.append(Experiment(qt, table, config, column, run_seeds, query_set, prefix))
    return exps


def metrics_name(seed):
    return "AllFolderLabel" if seed is None else f"Random{seed}"


def describe(cfg):
    """What a config runs, e.g. 'RRF(BM25-tuned TOFS, Embeddings TOFS, ColBERT TOFS) -> hybrid w/ ALLFL ColBERT'."""
    if "allfl" in cfg:
        return f"ALLFL {ALLFL_NAMES[cfg['allfl']]}"
    names = [RANKER_NAMES[r] for r in cfg["rankers"]]
    parts = [f"RRF({', '.join(names)})" if len(names) > 1 else names[0]]
    if cfg.get("expansion"):
        parts.append(f"{'+'.join(cfg['expansion'])} expansion")
    if "partner" in cfg:
        weight = f" at weight {cfg['partner_weight']}" if "partner_weight" in cfg else ""
        parts.append(f"hybrid w/ ALLFL {ALLFL_NAMES[cfg['partner']]}{weight}")
    return " -> ".join(parts)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def hms(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s" if m else f"{s}s"


@contextlib.contextmanager
def timed(what):
    """Logs `what` with its duration once the block finishes."""
    t0 = time.time()
    yield
    log(f"{what} ({time.time() - t0:.1f}s)")


def query_names(queries):
    return ", ".join("/".join([qt, variant or "plain", *(s for s in query_set if s != "hw")])
                     for qt, variant, *query_set in sorted(queries, key=str))


class Progress:
    """tqdm's bar over the pending (experiment, seed) pairs, written as a log line: the nohup
    log is a file, where tqdm's carriage-return redraws would pile up into one line."""

    def __init__(self, total, overall=None, name="this set"):
        self.total = total
        self.done = 0
        self.t0 = time.time()
        self.overall = overall  # the whole command's Progress, updated with this one
        self.name = name

    def update(self, n=1):
        self.done += n
        if self.overall is not None:
            self.overall.update(n)

    def __str__(self):
        line = f"{self.name}: " + tqdm.format_meter(self.done, self.total, time.time() - self.t0, ncols=110, unit="run")
        if self.overall is not None:
            line += f"\n  {self.overall} | {self.overall.total - self.overall.done} pairs left"
        return line


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class ExactColBERT:
    """ColBERT late interaction, scored exhaustively: MaxSim of the query against every document.

    Deterministic, unlike ColBERTModel's PLAID index, and cheap at this scale (a few thousand
    documents at most). Returns the top COLBERT_K, the depth ColBERTModel.search returned.
    """

    def __init__(self, dynamic_qlen=False):
        self.device = get_best_device()
        self.model = pylate_models.ColBERT(model_name_or_path="lightonai/colbertv2.0", device=self.device)
        self.base_qlen = self.model.query_length  # 32: queries are cut or [MASK]-padded to it
        self.dynamic_qlen = dynamic_qlen  # the qlen fix: a longer query keeps all its tokens (up to the cap)
        self._queries = {}

    def train(self, training_data):
        self.docnos = [str(d["docno"]) for d in training_data]
        self.folders = [d["folder"] for d in training_data]
        embs = self.model.encode([d["text_blob"] for d in training_data], batch_size=512,
                                 is_query=False, show_progress_bar=False)
        embs = [torch.as_tensor(e, dtype=torch.float32) for e in embs]
        lengths = torch.tensor([len(e) for e in embs])
        self.docs = torch.nn.utils.rnn.pad_sequence(embs, batch_first=True).to(self.device)  # [N, L, dim]
        self.pad = (torch.arange(self.docs.shape[1])[None, :] >= lengths[:, None]).to(self.device)

    def encode_query(self, query):
        if query not in self._queries:
            if self.dynamic_qlen:  # +1: the query prefix token pylate inserts
                n = len(self.model.tokenizer(query)["input_ids"]) + 1
                self.model.query_length = min(max(self.base_qlen, n), COLBERT_QLEN_CAP)
            q = self.model.encode([query], is_query=True, show_progress_bar=False)[0]
            self.model.query_length = self.base_qlen
            self._queries[query] = torch.as_tensor(q, dtype=torch.float32).to(self.device)
        return self._queries[query]

    def scores(self, query):
        sim = torch.einsum("qd,nld->nql", self.encode_query(query), self.docs)
        sim = sim.masked_fill(self.pad[:, None, :], float("-inf"))
        return sim.max(dim=-1).values.sum(dim=-1)  # [N]

    def search(self, query):
        scores = self.scores(query)
        top = torch.topk(scores, k=min(COLBERT_K, len(self.docnos)))
        idx, vals = top.indices.tolist(), top.values.tolist()
        return pd.DataFrame({"docno": [self.docnos[i] for i in idx],
                             "folder": [self.folders[i] for i in idx], "score": vals})


class CachedEmbeddingsModel(EmbeddingsModel):
    """EmbeddingsModel with query encodings cached; same scores and ordering."""

    def __init__(self):
        super().__init__()
        self._queries = {}

    def search(self, query):
        if query not in self._queries:
            self._queries[query] = self.model.encode(query, convert_to_tensor=True)
        scores = util.cos_sim(self._queries[query], self.doc_embeddings)[0].tolist()
        df = pd.DataFrame({"docno": [m["docno"] for m in self.metadata_map],
                           "folder": [m["folder"] for m in self.metadata_map], "score": scores})
        return df.sort_values(by="score", ascending=False)


class SpacedBM25Model(BM25Model):
    """The clean fix: punctuation becomes a space before BM25Model's cleaner deletes it, as Terrier's
    tokeniser splits the indexed text, so 'drought-tolerant' stays two terms instead of one the index
    never has."""

    def search(self, query):
        return super().search(re.sub(r"[^a-zA-Z0-9\s]", " ", query))


_last_bm25_second = [0]


def _terrier_dirs():
    root = os.path.join(SRC_DIR, "terrierindex")
    return set(os.listdir(root)) if os.path.isdir(root) else set()


def fresh_bm25(fields, tuned, data, cls=BM25Model):
    """BM25Model names its index dir after the current second: wait for a new one so two
    builds never share (and overwrite) a directory. Returns (model, dirs it created)."""
    while int(time.time()) <= _last_bm25_second[0]:
        time.sleep(0.05)
    before = _terrier_dirs()
    model = cls(fields, tuned_weights=tuned)
    model.train(data)
    _last_bm25_second[0] = int(time.time())
    return model, _terrier_dirs() - before


def drop_terrier_dirs(dirs):
    for d in dirs:
        shutil.rmtree(os.path.join(SRC_DIR, "terrierindex", d), ignore_errors=True)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class Engine:
    def __init__(self, luna_root, out_root, query_set="hw", sampling="uniform", fixes=()):
        self.luna_root = luna_root  # one directory per set: hw/, opt_cv/, opt_all/, d2q*/
        self.out_root = out_root
        self.sampling = sampling  # which sample the per-seed (evidence) descriptions were grounded in
        self.fixes = sorted(fixes)  # FIXES keys
        self.tmp_dir = os.path.join(out_root, "_tmp")
        os.makedirs(self.tmp_dir, exist_ok=True)

        # One RunGenerator supplies the loader, training-data builder, relations, RRF and
        # expansion, so the numbers come from the same code as every earlier run.
        self.gen = RunGenerator()
        self.gen.expansion_ceiling_k = EXPANSION_CEILING_K
        self.evaluator = self.gen.evaluator
        self.topics = self.gen.loader.get_topics()
        self.topic_ids = [t["ID"] for t in self.topics]

        self._sets = {}  # query set -> its (hip, ct) expansions, one entry per set loaded
        self._queries = {}
        self._folder_sides = {}  # seed-independent description file -> valid descriptions, loaded on first use
        self._topic_split = None
        self._emb = None
        self._colbert = None
        self.use_query_set(query_set)

    # -- inputs -------------------------------------------------------------

    def use_query_set(self, query_set):
        """Loads one set's query expansions; the loaded models and folder sides are kept. A set with Core
        Themes only (SET_SCOPE: web) has no 1_doc_folder_hip files, one with FL/DOCFL only (handbook) no core
        themes files; a limited set may also lack a query type (handbook: T and TD only)."""
        self.query_set = query_set
        self.query_root = os.path.join(self.luna_root, query_set)
        expansions = os.path.join(self.query_root, "query_expansion")
        has_hip = any(in_scope(query_set, table, col) for table in TABLES for col in ("DOC", "FL", "DOCFL"))
        has_ct = any(in_scope(query_set, table, "CT") for table in TABLES)
        optional = query_set in SET_SCOPE

        def topics(sub, qt, wanted):
            path = os.path.join(expansions, sub, f"{qt}.json")
            if not wanted or (optional and not os.path.isfile(path)):
                return {}
            return self._valid_arms(self._load(path)["topics"])
        self.hip = {qt: topics("1_doc_folder_hip", qt, has_hip) for qt in QUERY_TYPES}
        self.ct = {qt: topics("2_core_themes_and_related_concepts", qt, has_ct) for qt in QUERY_TYPES}
        for qt in QUERY_TYPES:
            if optional and not (self.hip[qt] or self.ct[qt]):
                continue                     # a query type this limited set has no text for (not run)
            missing = sorted(t for t in self.topic_ids
                             if (has_hip and t not in self.hip[qt]) or (has_ct and t not in self.ct[qt]))
            if missing:
                log(f"  {qt}: no generated text for {missing}, using the plain query for them")
        self._sets[query_set] = (self.hip, self.ct)

    @staticmethod
    def _load(path):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        return load_json(path, None)

    @staticmethod
    def _valid_arms(topics):
        """Drops invalid generations so build_*_augmentation_text falls back to the plain query."""
        out = {}
        for tid, entry in topics.items():
            out[tid] = {k: v for k, v in entry.items() if not isinstance(v, dict) or v.get("valid", True)}
            dropped = [k for k in entry if k not in out[tid]]
            if dropped:
                log(f"  {tid}: invalid {dropped}, using the plain query for them")
        return out

    @staticmethod
    def _valid_folders(data, what):
        """Invalid descriptions are left out, so those folders keep their plain label."""
        folders = data["folders"]
        valid = {fid: e for fid, e in folders.items() if e.get("valid")}
        if len(valid) < len(folders):
            log(f"{what}: {len(folders) - len(valid)} invalid descriptions, plain label used for them")
        return valid

    def folder_root(self, label):
        return os.path.join(self.luna_root, FOLDER_SIDES[label][0])

    @staticmethod
    def splits(label):
        """The fold programs of a cross-validated folder side, else [None] (one description set)."""
        return CV_SPLITS.get(FOLDER_SIDES[label][0], [None])

    @property
    def topic_split(self):
        """topic -> the fold program whose descriptions it is searched on (folds.json's apply_to)."""
        if self._topic_split is None:
            splits = self._load(os.path.join(self.luna_root, "folds.json"))["splits"]
            programs = {p for ps in CV_SPLITS.values() for p in ps}
            self._topic_split = {t: p for p in programs for t in splits[p]["apply_to"]}
            unassigned = [t for t in self.topic_ids if t not in self._topic_split]
            if unassigned:
                raise ValueError(f"folds.json assigns no fold program to {unassigned}")
        return self._topic_split

    def evidence_seeds(self, label):
        """Seeds with every program's seed_<s>[_<split>].json."""
        root = self.folder_root(label)
        return {s for s in RANDOM_SEED_LIST
                if all(os.path.isfile(evidence_path(root, s, split, self.sampling)) for split in self.splits(label))}

    def sample_ecf(self, seed):
        """The seed's training documents under this engine's sampling, from its pinned file (common.load_sample)."""
        return load_sample(seed, self.sampling)

    def descriptions(self, label, seed=None):
        """{split: {folder id: valid description}}: one entry (split None) for every folder side but a
        cross-validated one, which has one per fold program; {None: None} for the plain label."""
        if label == "plain":
            return {None: None}
        root, seeded = self.folder_root(label), per_seed(label)
        out = {}
        for split in self.splits(label):
            path = evidence_path(root, seed, split, self.sampling) if seeded else folder_desc_path(root, split)
            if path in self._folder_sides:
                out[split] = self._folder_sides[path]
                continue
            out[split] = self._valid_folders(self._load(path), os.path.relpath(path, self.luna_root))
            if not seeded:  # one seed's descriptions are used once; the seed-independent ones by every seed
                self._folder_sides[path] = out[split]
        return out

    def per_split(self, label, seed, compute, where):
        """compute(descriptions, where, topics) returns a tree whose leaves are per-topic lists aligned
        with self.topic_ids (only `topics` filled; None = all). A cross-validated folder side runs it
        once per fold program, on the topics that program applies to, and merges the trees: each topic's
        entry comes from the index of the program trained on the other fold."""
        sides = self.descriptions(label, seed)
        if len(sides) == 1:
            return compute(next(iter(sides.values())), where, None)
        parts = {split: compute(d, f"{where}/{split}", {t for t, s in self.topic_split.items() if s == split})
                 for split, d in sides.items()}
        return self._merge(parts)

    def _merge(self, parts):
        first = next(iter(parts.values()))
        if isinstance(first, dict):
            return {k: self._merge({s: tree[k] for s, tree in parts.items()}) for k in first}
        return [parts[self.topic_split[tid]][i] for i, tid in enumerate(self.topic_ids)]

    def query_text(self, qt, variant, topic, query_set=None):
        """Same text RunGenerator.produce_topics_results / get_augmented_query build. query_set: any loaded set
        (default: the last one loaded)."""
        query_set = query_set or self.query_set
        key = (qt, variant, query_set, topic["ID"])
        if key not in self._queries:
            hip, ct = self._sets[query_set]
            title, desc, narr = (topic.get(f, "") for f in ("TITLE", "DESCRIPTION", "NARRATIVE"))
            if qt == "TDN":
                query = f"{title}. {desc}. {narr}".strip()
            elif qt == "TD":
                query = f"{title}. {desc}".strip()
            else:
                query = title.strip()
            if variant == "CT":
                aug = build_core_themes_augmentation_text(ct[qt].get(topic["ID"], {}))
            elif variant:
                aug = build_augmentation_text(hip[qt].get(topic["ID"], {}), variant)
            else:
                aug = ""
            self._queries[key] = f"{query}. {aug}".strip() if aug else query
        return self._queries[key]

    def training_data(self, allfl, folder_aug):
        g = self.gen
        g.current_searching_field = ALLFL if allfl else TOFS
        g.all_folders_folder_label = allfl
        g.all_folders_folder_label_augmented = allfl and folder_aug is not None
        g.folder_label_augmented = (not allfl) and folder_aug is not None
        g._folder_label_augmentation_cache = folder_aug
        data = g.prepare_training_data()
        if "order" in self.fixes and not allfl:
            for d in data:  # RunGenerator's blob format, in BLOB_ORDER (BM25 reads the fields, not the blob)
                d["text_blob"] = "".join(f"{d[f]}. " for f in BLOB_ORDER).strip()
        return data

    # -- rankers ------------------------------------------------------------

    @property
    def emb(self):
        if self._emb is None:
            with timed("loaded Embeddings model all-mpnet-base-v2 (once for the whole run)"):
                self._emb = CachedEmbeddingsModel()
        return self._emb

    @property
    def colbert(self):
        if self._colbert is None:
            with timed(f"loaded ColBERT model lightonai/colbertv2.0 on {get_best_device()} (once for the whole run)"):
                self._colbert = ExactColBERT(dynamic_qlen="qlen" in self.fixes)
        return self._colbert

    def raw_rankings(self, spec, data, queries, where, topics=None):
        """{(qt, variant, query set): [doc DataFrame per topic]} for one index built from `data`; with `topics`,
        only those are searched (None for the others)."""
        kind, fields, tuned = spec
        name = f"{kind}{'-tuned' if tuned else ''} on {'+'.join(fields)}"
        dirs = set()
        t0 = time.time()
        if kind == "bm25":
            model, dirs = fresh_bm25(fields, tuned, data, SpacedBM25Model if "clean" in self.fixes else BM25Model)
        else:
            model = self.emb if kind == "embeddings" else self.colbert
            t0 = time.time()  # model loading is logged on its own
            model.train(data)
        t_index = time.time() - t0
        searched = [t for t in self.topics if topics is None or t["ID"] in topics]
        out = {q: [model.search(self.query_text(q[0], q[1], t, *q[2:])) if topics is None or t["ID"] in topics else None
                   for t in self.topics] for q in sorted(queries, key=str)}
        drop_terrier_dirs(dirs)
        log(f"  {where} | {name}: index {len(data)} docs ({t_index:.1f}s), searched {len(queries)} queries "
            f"x {len(searched)} topics ({time.time() - t0 - t_index:.1f}s) [{query_names(queries)}]")
        return out

    def doc_rankings(self, label, rankers, where, seed=None):
        """rankers: {doc ranker: {query}} -> {ranker: {query: [doc DataFrame per topic]}} on the current
        seed's sample, with the label's descriptions in the folderlabel field (seed: which evidence
        descriptions, for a per-seed label)."""
        def on(descriptions, tag, topics):
            data = self.training_data(allfl=False, folder_aug=descriptions)
            log(f"{tag} training set: {len(data)} sampled docs, rankers {sorted(rankers)}")
            return {r: self.raw_rankings(DOC_RANKERS[r], data, queries, tag, topics)
                    for r, queries in sorted(rankers.items())}
        return self.per_split(label, seed, on, where)

    def folder_ranking(self, docs_df, expansion):
        """Doc scores -> ranked folder list, as RunGenerator.produce_topics_results does it."""
        if expansion:
            self.gen.expansion = expansion
            df = self.gen.produce_expansion_results(docs_df)
        else:
            df = docs_df.groupby("folder", as_index=False)["score"].max()
        return df.sort_values("score", ascending=False)["folder"].drop_duplicates().tolist()

    def allfl_lists(self, needed, label, seed, where):
        """needed: {allfl key: {query}} -> {(allfl key, query): results} on the label's ALLFL index
        (seed: which evidence descriptions, for a per-seed label). A fusion key (x1, ...) is fused from the lists
        of its single rankers, which are searched once even when they are needed themselves."""
        if not needed:
            return {}
        singles = defaultdict(set)
        for key, queries in needed.items():
            for single in allfl_components(key):
                singles[single] |= queries

        def on(descriptions, tag, topics):
            data = self.training_data(allfl=True, folder_aug=descriptions)
            out = {}
            for key, queries in sorted(singles.items()):
                raw = self.raw_rankings(ALLFL_RANKERS[key], data, queries, f"{tag} ALLFL-{key}", topics)
                for q, dfs in raw.items():
                    out[(key, q)] = [None if df is None else {"Id": tid, "RankedList": self.folder_ranking(df, [])}
                                     for tid, df in zip(self.topic_ids, dfs)]
            for key in sorted(set(needed) & set(ALLFL_FUSIONS)):
                for q in needed[key]:
                    parts = {single: out[(single, q)] for single in allfl_components(key)}
                    out[(key, q)] = [
                        None if any(p[i] is None for p in parts.values()) else
                        {"Id": tid, "RankedList": fuse_allfl({k: p[i]["RankedList"] for k, p in parts.items()})}
                        for i, tid in enumerate(self.topic_ids)]
            return out
        return self.per_split(label, seed, on, where)

    def derive_doc(self, cfg, raw, query, partner=None, cache=None):
        """cache: a dict for one `raw`, so configs that differ only in the ALLFL partner share the document side."""
        key = (tuple(cfg["rankers"]), tuple(cfg.get("expansion", [])), query)
        results = cache.get(key) if cache is not None else None
        if results is None:
            results = self._doc_side(cfg, raw, query)
            if cache is not None:
                cache[key] = results
        if partner is None:
            return results
        return perform_hybrid_fusion(results, partner, weight_b=cfg.get("partner_weight", PARTNER_WEIGHT),
                                     digits=12 if "partner_weight" in cfg else None)

    def _doc_side(self, cfg, raw, query):
        results = []
        for i, tid in enumerate(self.topic_ids):
            maps = {RRF_NAME[k]: raw[k][query][i] for k in cfg["rankers"]}
            if len(maps) > 1:
                self.gen.models = [RRF_NAME[k] for k in cfg["rankers"]]
                docs = self.gen.apply_document_level_rrf(maps)
            else:
                docs = next(iter(maps.values()))
            results.append({"Id": tid, "RankedList": self.folder_ranking(docs, cfg.get("expansion", []))})
        return results

    # -- output -------------------------------------------------------------

    def exp_dir(self, exp):
        return os.path.join(self.out_root, exp.name)

    def is_done(self, exp, seed):
        return os.path.isfile(os.path.join(self.exp_dir(exp), f"{metrics_name(seed)}_TopicsFolderMetrics.json"))

    def write(self, exp, seed, results):
        folder = self.exp_dir(exp)
        name = metrics_name(seed)
        info_path = os.path.join(folder, "info.json")
        folder_root = self.folder_root(exp.label) if exp.label in FOLDER_SIDES else None
        info = {"query_type": exp.qt, "table": exp.table, "config": exp.config,
                "column": exp.column, "query_variant": QUERY_VARIANTS[exp.column],
                "query_set": exp.query_set, "folder_label": exp.label, "seeds": exp.seeds or None,
                "llm_root": os.path.relpath(folder_root, PROJECT_ROOT) if folder_root else None,
                "query_root": os.path.relpath(os.path.join(self.luna_root, exp.query_set), PROJECT_ROOT),
                "colbert": "exact MaxSim, top 100"}
        if exp.config not in DEFAULT_CONFIGS:
            key = exp.cfg.get("allfl") or exp.cfg["partner"]
            info["fusion"] = {"allfl_rankers": [ALLFL_NAMES[r] for r in allfl_components(key)],
                              "allfl_weights": "all 1.0; ties by rank in Embeddings, then BM25, then ColBERT",
                              "partner_weight": exp.cfg.get("partner_weight")}
        if self.sampling != "uniform":  # U5 info.json files stay as they were
            info["sampling"] = self.sampling
        if self.fixes:  # likewise the runs without fixes
            info["fixes"] = self.fixes
        if load_json(info_path, None) != info:  # also when an evidence table gains seeds
            os.makedirs(folder, exist_ok=True)
            with open(info_path, "w", encoding="utf-8") as f:
                json.dump(info, f, indent=2)
        top = [{"Id": r["Id"], "RankedList": r["RankedList"][:TOP_RUN_DEPTH]} for r in results]
        self.evaluator.save_run_file(top, os.path.join(folder, "runs", f"{name}.tsv"), exp.name)

        run_tmp = os.path.join(self.tmp_dir, f"run_{os.getpid()}.tsv")
        json_tmp = os.path.join(self.tmp_dir, f"metrics_{os.getpid()}.json")
        self.evaluator.save_run_file(results, run_tmp, exp.name)
        self.evaluator.evaluate(run_tmp, json_tmp)
        os.replace(json_tmp, os.path.join(folder, f"{name}_TopicsFolderMetrics.json"))  # last: resume marker

    def aggregate(self, exp):
        """Writes the evaluator's aggregate files once every seed is in; returns whether it did."""
        seeds = exp.seeds or [None]
        if not all(self.is_done(exp, s) for s in seeds):
            return False
        with contextlib.redirect_stdout(io.StringIO()):  # it prints the stats dict for every run
            self.evaluator.generate_aggregated_metrics(self.exp_dir(exp), "random" if exp.seeds else "all_folder_label")
        return True


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def pending_by_seed(engine, exps, seeds):
    """{seed or None: [experiments still missing that seed]}"""
    out = defaultdict(list)
    for exp in exps:
        for seed in exp.seeds or [None]:
            if (seed is None or seed in seeds) and not engine.is_done(exp, seed):
                out[seed].append(exp)
    return out


def plan_seed(exps):
    """For one seed's pending experiments: doc rankers needed per label, ALLFL keys needed per
    evidence label (FLEV, FLEVOPT), and partner queries needed per label."""
    doc = defaultdict(lambda: defaultdict(set))  # label -> ranker -> {query}
    flev = defaultdict(lambda: defaultdict(set))  # evidence label -> allfl key -> {query}
    partners = defaultdict(lambda: defaultdict(set))  # label -> allfl key -> {query}
    for exp in exps:
        if "allfl" in exp.cfg:
            flev[exp.label][exp.cfg["allfl"]].add(exp.query)
            continue
        for r in exp.cfg["rankers"]:
            doc[exp.label][r].add(exp.query)
        if "partner" in exp.cfg:
            partners[exp.label][exp.cfg["partner"]].add(exp.query)
    return doc, flev, partners


def write_by_config(engine, where, exps, seed, results, progress):
    """Writes `exps` (results: exp -> ranked lists) one config at a time, logging what each
    config is, what it covered, and the overall progress."""
    groups = defaultdict(list)
    for exp in exps:
        groups[(exp.table, exp.config)].append(exp)
    order = lambda key: (list(TABLES).index(key[0]), list(CONFIGS).index(key[1]))  # noqa: E731
    for table, config in sorted(groups, key=order):
        group = groups[(table, config)]
        t0 = time.time()
        for exp in group:
            engine.write(exp, seed, results(exp))
            progress.update()
        qts = [qt for qt in QUERY_TYPES if any(e.qt == qt for e in group)]
        cols = [c for c in TABLES[table]["columns"] if any(e.column == c for e in group)]
        log(f"{where} {table:<5} {config:<14} {describe(CONFIGS[config])} | {len(group)} runs "
            f"[{','.join(qts)} x {','.join(cols)}] ({time.time() - t0:.1f}s)")
        log(f"  {progress}")


def run(engine, exps, seeds, overall=None):
    """overall: a Progress over every query set of the process (main), so each config line also shows how many
    pairs are left in the whole command, not only in this set."""
    t_start = time.time()
    pending = pending_by_seed(engine, exps, seeds)
    seeded = [s for s in seeds if pending.get(s)]
    n_pairs = sum(len(v) for v in pending.values())
    progress = Progress(n_pairs, overall)
    log(f"plan: {len(exps)} experiments, {n_pairs} (experiment, seed) pairs pending: "
        f"{len(pending.get(None, []))} seed-independent + {n_pairs - len(pending.get(None, []))} over "
        f"{len(seeded)} seeds {seeded}")
    if not n_pairs:
        log("nothing to do: every selected (experiment, seed) already has its metrics JSON")

    # 1. Seed-independent ALLFL rankers: the ALLFL rows, and the partners every seed's hybrids use
    #    (a per-seed label's partner is that seed's own ALLFL index, built in phase 2).
    global_needed = defaultdict(lambda: defaultdict(set))
    for exp in pending.get(None, []):
        global_needed[exp.label][exp.cfg["allfl"]].add(exp.query)
    for seed in seeded:
        for label, by_key in plan_seed(pending[seed])[2].items():
            if per_seed(label):
                continue
            for key, queries in by_key.items():
                global_needed[label][key] |= queries
    allfl = {}
    if global_needed:
        log("=== phase 1/2: seed-independent ALLFL rankers (ALLFL rows + hybrid partners) ===")
        for label, needed in sorted(global_needed.items()):
            with timed(f"[global|{label}] ALLFL rankers done"):
                allfl[label] = engine.allfl_lists(needed, label, None, f"[global|{label}]")
        if pending.get(None):
            write_by_config(engine, "[global]", pending[None], None,
                            lambda exp: allfl[exp.label][(exp.cfg["allfl"], exp.query)], progress)
            for exp in pending[None]:
                engine.aggregate(exp)

    # 2. Per seed: every index once, every query against it, every config derived from it.
    if seeded:
        log(f"=== phase 2/2: {len(seeded)} seeds ===")
    t_seeds = time.time()
    for n, seed in enumerate(seeded, 1):
        t0 = time.time()
        tag = f"[seed {seed} | {n}/{len(seeded)}]"
        doc, flev, partners = plan_seed(pending[seed])
        evidence = " ".join(f"{label} ALLFL-{','.join(sorted(keys))}" for label, keys in sorted(flev.items()))
        log(f"{tag} start: {len(pending[seed])} experiments | doc-side labels: {sorted(doc) or '-'} | "
            f"evidence: {evidence or '-'}")
        try:
            with timed(f"{tag} ECF sampled ({engine.sampling})"):
                engine.gen.ecf = engine.sample_ecf(seed)
            if any("expansion" in e.cfg for e in pending[seed]):
                with timed(f"{tag} folder relations for expansion built"):
                    engine.gen.relations = engine.gen.create_folder_relations_for_expansion(
                        engine.training_data(allfl=False, folder_aug=None))
            # A per-seed label's ALLFL index is this seed's: its ALLFL rows and its doc-side partners.
            seed_allfl = {}
            for label in sorted(set(flev) | {lb for lb in partners if per_seed(lb)}):
                needed = defaultdict(set)
                for by_key in (flev.get(label, {}), partners.get(label, {})):
                    for key, queries in by_key.items():
                        needed[key] |= queries
                seed_allfl[label] = engine.allfl_lists(needed, label, seed, f"{tag}[{label}]")
            for label, rankers in sorted(doc.items()):
                where = f"{tag}[{label}]"
                raw = engine.doc_rankings(label, rankers, where, seed)
                todo = [e for e in pending[seed] if e.label == label and "allfl" not in e.cfg]
                lists = seed_allfl[label] if per_seed(label) else allfl.get(label, {})
                doc_side = {}

                def derived(exp):  # RRF / expansion / hybrid from the raw rankings above
                    partner = lists[(exp.cfg["partner"], exp.query)] if "partner" in exp.cfg else None
                    return engine.derive_doc(exp.cfg, raw, exp.query, partner, doc_side)

                write_by_config(engine, where, todo, seed, derived, progress)
                del raw
            for label in sorted(flev):
                where = f"{tag}[{label}]"
                todo = [e for e in pending[seed] if e.label == label and "allfl" in e.cfg]
                write_by_config(engine, where, todo, seed,
                                lambda exp: seed_allfl[exp.label][(exp.cfg["allfl"], exp.query)], progress)
        except Exception:
            log(f"{tag} FAILED; seeds before it are saved, rerun the same command to resume.\n"
                f"{traceback.format_exc()}")
            raise
        avg = (time.time() - t_seeds) / n
        log(f"{tag} done in {hms(time.time() - t0)} | elapsed {hms(time.time() - t_start)} | "
            f"avg {hms(avg)}/seed | ETA {hms(avg * (len(seeded) - n))}")

    with timed("aggregated metrics written"):
        complete = sum(engine.aggregate(exp) for exp in exps)
    log(f"{complete}/{len(exps)} experiments have every seed; "
        f"{len(exps) - complete} still incomplete for their seed list")
    log(f"finished {n_pairs} (experiment, seed) pairs in {hms(time.time() - t_start)}")


def dry_run(engine, exps, seeds):
    pending = pending_by_seed(engine, exps, seeds)
    by_table = defaultdict(int)
    for exp in exps:
        by_table[(exp.qt, exp.table)] += 1
    for (qt, table), n in sorted(by_table.items()):
        seed_counts = sorted({len(e.seeds) for e in exps if e.qt == qt and e.table == table})
        print(f"{qt:>3} {table:<5} {n:>3} experiments, seeds per experiment: "
              f"{', '.join(str(c) if c else '1 (seed-independent ALLFL)' for c in seed_counts)}")
    builds = 0
    for seed in seeds:
        if pending.get(seed):
            doc, flev, _ = plan_seed(pending[seed])
            builds += sum(len(r) for r in doc.values()) + sum(
                len({single for key in keys for single in allfl_components(key)}) for keys in flev.values())
    print(f"\n{len(exps)} experiments; {sum(len(v) for v in pending.values())} (experiment, seed) pairs pending")
    print(f"index builds: ~{builds} seeded (x2 for a cross-validated label) + the seed-independent ALLFL ones")
    for label in sorted({e.label for e in exps if per_seed(e.label)}):
        found = sorted(engine.evidence_seeds(label))
        print(f"{label} evidence seeds ({len(found)}): {found}")
    for exp in exps[:3] + exps[-3:]:
        print(f"  e.g. {exp.name}")


# ---------------------------------------------------------------------------
# Parity check
# ---------------------------------------------------------------------------

def parity_check(engine, seed, qt="TD"):
    """The new derivation against RunGenerator.run_single_seed on one seed, for the
    deterministic rankers (BM25, Embeddings), plus exact MaxSim against a per-document loop."""

    flaug_desc = engine.descriptions("flaug")[None]

    def old_gen(fields, folder_aug=False, allfl=False, variant=None, **kw):
        g = RunGenerator(searching_fields=[fields], query_fields=[qt], all_folders_folder_label=allfl,
                         all_folders_folder_label_augmented=allfl and folder_aug,
                         folder_label_augmented=folder_aug and not allfl, query_augmentation=variant, **kw)
        g.expansion_ceiling_k = EXPANSION_CEILING_K
        g._augmentation_data_cache[qt] = engine.hip[qt]  # luna, not the Llama files
        g._core_themes_data_cache[qt] = engine.ct[qt]
        g._folder_label_augmentation_cache = flaug_desc
        return g

    def old_run(g, fields):
        while int(time.time()) <= _last_bm25_second[0]:
            time.sleep(0.05)
        before = _terrier_dirs()
        res = g.run_single_seed(seed, fields, qt)
        _last_bm25_second[0] = int(time.time())
        drop_terrier_dirs(_terrier_dirs() - before)
        return res

    def compare(name, old, new):
        same = [o["RankedList"] == n["RankedList"] for o, n in zip(old, new)]
        print(f"  {'OK  ' if all(same) else 'DIFF'} {name}: {sum(same)}/{len(same)} topics identical")
        return all(same)

    engine.gen.ecf = engine.sample_ecf(seed)
    plain = engine.training_data(allfl=False, folder_aug=None)
    engine.gen.relations = engine.gen.create_folder_relations_for_expansion(plain)
    flaug = engine.training_data(allfl=False, folder_aug=flaug_desc)
    ok = True

    def new_doc(rankers, data, variant, expansion=None, partner=None):
        q = (qt, variant)
        raw = {r: engine.raw_rankings(DOC_RANKERS[r], data, {q}, "[parity]") for r in rankers}
        cfg = {"rankers": rankers, **({"expansion": expansion} if expansion else {})}
        return engine.derive_doc(cfg, raw, q, partner)

    print(f"parity check, seed {seed}, {qt}:")
    ok &= compare("B.TOFS PLAIN BASE", old_run(old_gen(TOFS, models=["bm25"], bm25_tuned=False), TOFS),
                  new_doc(["bm25u"], plain, None))
    ok &= compare("B.--F- FLAUG CT", old_run(old_gen(ALLFL, True, models=["bm25"], bm25_tuned=False,
                                                     variant="CT"), ALLFL),
                  new_doc(["bm25F"], flaug, "CT"))
    ok &= compare("E.TOFS PLAIN DOCFL", old_run(old_gen(TOFS, models=["embeddings"], variant="AUG"), TOFS),
                  new_doc(["emb"], plain, "AUG"))
    ok &= compare("-.----.-.e FLAUG FL", old_run(old_gen(ALLFL, True, True, "FL", models=["embeddings"]), ALLFL),
                  engine.allfl_lists({"e": {(qt, "FL")}}, "flaug", None, "[parity]")[("e", (qt, "FL"))])
    # RRF + similar_snc expansion + hybrid fusion, with deterministic rankers in place of ColBERT.
    gen_a = old_gen(TOFS, True, models=["bm25", "embeddings"], bm25_tuned=True, expansion=["similar_snc"],
                    variant="FL")
    gen_b = old_gen(ALLFL, True, True, "FL", models=["bm25"], bm25_tuned=False)
    old = perform_hybrid_fusion(old_run(gen_a, TOFS), old_run(gen_b, ALLFL))
    partner = engine.allfl_lists({"b": {(qt, "FL")}}, "flaug", None, "[parity]")[("b", (qt, "FL"))]
    ok &= compare("bm25t+emb s---2 + ALLFL bm25, FLAUG FL", old,
                  new_doc(["bm25t", "emb"], flaug, "FL", ["similar_snc"], partner))

    # Exact MaxSim: the batched, padded scores against a plain per-document loop. (Not against
    # pylate's rank.rerank: it zero-pads documents without masking, so short documents gain up
    # to ~1.2 whenever a query token's real similarities are all negative.)
    allfl_data = engine.training_data(allfl=True, folder_aug=None)
    cb = engine.colbert
    cb.train(allfl_data)
    doc_embs = [torch.as_tensor(e, dtype=torch.float32) for e in cb.model.encode(
        [d["text_blob"] for d in allfl_data], batch_size=512, is_query=False, show_progress_bar=False)]
    worst = 0.0
    for topic in engine.topics[:5]:
        q = engine.query_text(qt, None, topic)
        qe = cb.encode_query(q).cpu()
        ref = [float((qe @ e.T).max(dim=1).values.sum()) for e in doc_embs]
        worst = max(worst, max(abs(r - s) for r, s in zip(ref, cb.scores(q).tolist())))
    exact_ok = worst < 1e-3
    print(f"  {'OK  ' if exact_ok else 'DIFF'} exact MaxSim vs per-document loop: max |score diff| {worst:.2e}")
    ok &= exact_ok
    print("parity: all identical" if ok else "parity: MISMATCH (see above)")
    return ok


# ---------------------------------------------------------------------------

def config_list(value):
    configs = [c.strip() for c in value.split(",") if c.strip()]
    unknown = [c for c in configs if c not in CONFIGS]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown configs {unknown}; choices: {','.join(CONFIGS)}")
    return configs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query-types", nargs="+", default=QUERY_TYPES, choices=QUERY_TYPES)
    ap.add_argument("--tables", nargs="+", default=None, type=str.upper, choices=list(TABLES),
                    help=f"default: {' '.join(DEFAULT_TABLES)} (FLEV with --sampling uneven)")
    ap.add_argument("--sampling", default="uniform", choices=list(SAMPLINGS),
                    help="the sample the evidence descriptions were grounded in: uniform (U5 runs) or uneven "
                         "(K5 runs, FLEV and FWEV only)")
    ap.add_argument("--configs", type=config_list, default=DEFAULT_CONFIGS,
                    help="default: all but the equal-weight fusions. Comma-separated; write it as --configs=... since the ALLFL names start with '-' "
                         f"(choices: {','.join(CONFIGS)})")
    ap.add_argument("--seeds", nargs="+", type=int, default=RANDOM_SEED_LIST)
    ap.add_argument("--query-set", nargs="+", default=["hw"], choices=list(QUERY_SETS),
                    help="prompts behind the query expansions: <luna-root>/<set>/query_expansion/; several "
                         "sets run one after the other, sharing the loaded models")
    ap.add_argument("--one-pass", action="store_true",
                    help="answer every --query-set from the same indexes (built once per seed) instead of one set "
                         "after the other; same runs, fewer index builds")
    ap.add_argument("--luna-root", default=LUNA_ROOT,
                    help="one directory per set (hw/, opt_cv/, opt_all/): query side per --query-set, "
                         "folder side per FOLDER_SIDES")
    ap.add_argument("--fixes", nargs="+", default=[], choices=list(FIXES),
                    help="retrieval fixes (reports/dissertation_plan.md E1): "
                         + "; ".join(f"{k}: {v}" for k, v in FIXES.items()))
    ap.add_argument("--evidence-doc-side", action="store_true",
                    help="also run the evidence tables' doc-side configs: every seed's sampled documents carry "
                         "that seed's descriptions in folderlabel, and the hybrids that seed's ALLFL partner")
    ap.add_argument("--out", default=None,
                    help="default: all_runs_luna_untuned/, or all_runs_luna_fix/<fixes joined by +>/ with --fixes")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--parity-check", action="store_true")
    args = ap.parse_args()

    unknown = set(args.seeds) - set(RANDOM_SEED_LIST)
    if unknown:
        ap.error(f"seeds not in RANDOM_SEED_LIST: {sorted(unknown)}")
    if args.tables is None:
        args.tables = ["FLEV"] if args.sampling == "uneven" else DEFAULT_TABLES
    if args.sampling == "uneven" and not set(args.tables) <= {"FLEV", "FWEV"}:
        ap.error("--sampling uneven runs FLEV and FWEV only: the uneven sample has evidence descriptions and nothing else")
    if args.sampling == "uneven" and set(args.query_set) & set(SET_SCOPE):
        ap.error(f"--sampling uneven runs the full query sets only, not {' '.join(set(args.query_set) & set(SET_SCOPE))}")
    prefix = SAMPLINGS[args.sampling]
    seeds = [s for s in RANDOM_SEED_LIST if s in args.seeds]
    query_sets = list(dict.fromkeys(args.query_set))
    fixes = sorted(set(args.fixes))
    if args.out is None:
        args.out = (os.path.join(PROJECT_ROOT, "all_runs_luna_fix", "+".join(fixes)) if fixes
                    else os.path.join(PROJECT_ROOT, "all_runs_luna_untuned"))
    luna_root, out_root = (os.path.join(LAUNCH_DIR, p) for p in (args.luna_root, args.out))

    log(f"running_experiments pid {os.getpid()} | device {get_best_device()}"
        f"{' (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else ''}")
    suffixes = [f"{s} (run names end in '{QUERY_SETS[s] or '<no suffix>'}')" for s in query_sets]
    log(f"  query sets: {', '.join(suffixes)}")
    log(f"  luna root : {luna_root}")
    log(f"  out       : {out_root}")
    log(f"  query     : {' '.join(args.query_types)} | tables: {' '.join(args.tables)}")
    log(f"  sampling  : {args.sampling} (run names start with {prefix}.)")
    log(f"  configs   : {' '.join(args.configs)}")
    log(f"  seeds     : {len(seeds)} {seeds}")
    log(f"  fixes     : {' '.join(fixes) or 'none'}{' | evidence tables with doc-side rows' if args.evidence_doc_side else ''}")
    with timed("loaded collection, topics and luna generations"):
        engine = Engine(luna_root, out_root, query_sets[0], args.sampling, fixes)
    evidence = {}
    for table in args.tables:
        label = TABLES[table]["label"]
        if label not in FOLDER_SIDES:
            continue
        programs = [s for s in engine.splits(label) if s]
        source = FOLDER_SIDES[label][0] + (f" (fold programs {', '.join(programs)})" if programs else "")
        if per_seed(label):
            evidence[label] = engine.evidence_seeds(label)
            skipped = [s for s in seeds if s not in evidence[label]]
            log(f"  {table:<10}: {len(evidence[label])} seeds with {source} evidence ({args.sampling} sample); "
                f"skips {skipped or 'none'}")
        else:
            engine.descriptions(label)  # fails now, not mid-run, if the descriptions were never generated
            log(f"  {table:<10}: descriptions from {source}")
    if args.parity_check:
        if args.sampling != "uniform":
            ap.error("--parity-check compares with RunGenerator on the uniform sample: leave out --sampling")
        sys.exit(0 if parity_check(engine, seeds[0]) else 1)
    if args.one_pass:
        exps = []
        for query_set in query_sets:
            engine.use_query_set(query_set)
            tables = [t for t in args.tables if t in ONE_PASS_TABLES.get(query_set, TABLES)]
            exps += build_experiments(args.query_types, tables, args.configs, seeds, evidence, query_set, prefix,
                                      args.evidence_doc_side)
        log(f"=== one pass over the query sets {', '.join(query_sets)} ===")
        (dry_run if args.dry_run else run)(engine, exps, seeds)
        log("done")
        return
    overall = None
    if not args.dry_run:
        per_set = {qs: sum(len(v) for v in pending_by_seed(
            engine, build_experiments(args.query_types, args.tables, args.configs, seeds, evidence, qs, prefix,
                                      args.evidence_doc_side), seeds).values()) for qs in query_sets}
        overall = Progress(sum(per_set.values()), name="whole command")
        log(f"whole command: {overall.total} (experiment, seed) pairs pending: "
            + ", ".join(f"{qs} {n}" for qs, n in per_set.items()))
    for k, query_set in enumerate(query_sets, 1):
        if overall is not None:
            log(f"=== query set {k}/{len(query_sets)}: {query_set} | whole command: {overall.done}/{overall.total} "
                f"pairs done, {overall.total - overall.done} left ===")
        if query_set != engine.query_set:
            with timed(f"loaded the {query_set} query expansions"):
                engine.use_query_set(query_set)
        log(f"=== query set {query_set} ({engine.query_root}) ===")
        exps = build_experiments(args.query_types, args.tables, args.configs, seeds, evidence, query_set, prefix,
                                 args.evidence_doc_side)
        if args.dry_run:
            dry_run(engine, exps, seeds)
            continue
        run(engine, exps, seeds, overall)
    log("done")


if __name__ == "__main__":
    main()
