"""The GPU half of the tuned runs: running_experiments' Engine with the texts of plan.py and the tuned BM25F weights.
The CPU half (document fusion inside W, propagation, final fusion, evaluation) is worker.py."""
import atexit
import fcntl
import functools
import os
import shutil
import sys
import tempfile

import torch

from src.dspy_experiments.common import LUNA_ROOT, evidence_path, folder_desc_path, load_json
from src.dspy_experiments import running_experiments as rx  # changes the working directory to src/
from src.dspy_experiments.tuned import plan

W_NAMES = {"bm25t": "bm25", "emb": "embeddings", "colbert": "colbert"}  # in W's fusion order
REMEMBERED, RECOMBINED = "gdn", "ms"  # every folder text of m and s is the one of g, d or n


_lock = None


def only_one():
    """Refuses to start while another tuned program runs: together they could delete each other's temporary BM25 index
    and fill the GPU memory. The lock ends with the program, however it ends."""
    global _lock
    if _lock is None:
        os.makedirs(plan.TUNING_DIR, exist_ok=True)
        file = open(os.path.join(plan.TUNING_DIR, "engine.lock"), "w")
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("another tuned program is running: wait until it ends, then run this command again")
        _lock = file


class _Reuse:
    """Keeps the encoded folder texts of some indexes, so an index made only of those texts is not encoded again."""
    remember = reuse = False

    def _recall(self, texts):
        """[(stored index, row)] per text, or None when one of them was never encoded."""
        where = [next(((k, s["rows"][t]) for k, s in self.stored.items() if t in s["rows"]), None) for t in texts]
        return None if None in where else where


class ColBERT(_Reuse, rx.ExactColBERT):
    def __init__(self):
        super().__init__()
        self.stored, self.docs, self.pad = {}, None, None

    def train(self, data):
        # The previous index would still be in GPU memory while this one is encoded: with it, 8 GB overflow and
        # encoding takes 1.5 to 2 times longer. Freeing it first changes no number.
        self.docs = self.pad = None
        torch.cuda.empty_cache()
        texts = [d["text_blob"] for d in data]
        where = self._recall(texts) if self.reuse else None
        if where is None:
            super().train(data)
            if self.remember:
                self.stored[self.remember] = {"rows": {t: i for i, t in enumerate(texts)}, "docs": self.docs.cpu(),
                                              "pad": self.pad.cpu()}
            return
        self.docnos, self.folders = [str(d["docno"]) for d in data], [d["folder"] for d in data]
        first = next(iter(self.stored.values()))["docs"]
        length = max(s["docs"].shape[1] for s in self.stored.values())
        docs = torch.zeros(len(data), length, first.shape[2], dtype=first.dtype)
        pad = torch.ones(len(data), length, dtype=torch.bool)
        for i, (k, row) in enumerate(where):
            n = self.stored[k]["docs"].shape[1]
            docs[i, :n], pad[i, :n] = self.stored[k]["docs"][row], self.stored[k]["pad"][row]
        self.docs, self.pad = docs.to(self.device), pad.to(self.device)


class Embeddings(_Reuse, rx.CachedEmbeddingsModel):
    def __init__(self):
        super().__init__()
        self.stored = {}

    def train(self, data):
        texts = [d["text_blob"] for d in data]
        where = self._recall(texts) if self.reuse else None
        if where is None:
            super().train(data)
            if self.remember:
                self.stored[self.remember] = {"rows": {t: i for i, t in enumerate(texts)}, "docs": self.doc_embeddings}
            return
        self.metadata_map = [{"docno": d["docno"], "folder": d["folder"]} for d in data]
        self.doc_embeddings = torch.stack([self.stored[k]["docs"][row] for k, row in where])


class TunedEngine(rx.Engine):
    def __init__(self, bm25f=None):
        """bm25f: {field: [w, c]} for the documents whose F field has LLM text (None = not needed)."""
        only_one()
        tmp = tempfile.mkdtemp(prefix="tuned_engine_")
        atexit.register(shutil.rmtree, tmp, ignore_errors=True)
        super().__init__(LUNA_ROOT, tmp, "web")
        self.use_query_set("hw")  # both sets stay loaded; every query names its own
        self.bm25f = None if bm25f is None else {
            f: {"index_col": f, "w": float(w), "c": float(c)} for f, (w, c) in bm25f.items()}
        self._records_of = {}
        self._own_models = None

    # -- models: loaded on first use ----------------------------------------

    def _models(self):
        if self._own_models is None:
            with rx.timed("loaded the Embeddings and ColBERT models"):
                self._own_models = Embeddings(), ColBERT()
        return self._own_models

    emb = property(lambda self: self._models()[0])
    colbert = property(lambda self: self._models()[1])

    # -- folder texts -------------------------------------------------------

    def _records(self, folder_set, seed=None):
        root = os.path.join(LUNA_ROOT, folder_set)
        path = folder_desc_path(root) if seed is None else evidence_path(root, seed)
        if path not in self._records_of:
            if seed is not None:  # keep one sample's texts in memory
                self._records_of = {p: r for p, r in self._records_of.items()
                                    if "seed_" not in p or p.endswith(f"seed_{seed}.json")}
            data = load_json(path, None)
            if data is None:
                raise SystemExit(f"missing folder texts: {path}")
            self._records_of[path] = data["folders"]
        return self._records_of[path]

    def descriptions(self, text, seed=None):
        """{None: {folder: valid record}} for a letter of plan.TEXTS ({None: None} = plain label)."""
        if text == "f":
            return {None: None}
        if text == "g":
            records = self._records("hw")
        elif text == "w":
            records = self._records("web")
        elif text == "j":
            records = self._records("web", seed)
        else:
            records = plan.borrowed_text(text, self._records("hw", seed), self._records("hw"))
        return {None: {f: r for f, r in records.items() if r.get("valid")}}

    # -- rankings -----------------------------------------------------------

    def folder_lists(self, text, rankers, queries, seed, where):
        """{(ranker, query): [ranked folders per topic]} of folder label search."""
        neural = [m for m, r in zip((self.emb, self.colbert), "ec") if r in rankers or (r == "e" and "y" in rankers)]
        for m in neural:
            m.remember, m.reuse = text if text in REMEMBERED else False, text in RECOMBINED
        try:
            out = self.allfl_lists({plan.RANKER_KEY[r]: set(queries) for r in rankers}, text, seed, where)
        finally:
            for m in neural:
                m.remember = m.reuse = False
        # one object per folder name: the lists sent to the worker processes become several times smaller
        return {(r, q): [[sys.intern(f) for f in x["RankedList"]] for x in out[(plan.RANKER_KEY[r], q)]]
                for r in rankers for q in queries}

    def new_sample(self):
        """Forgets the encoded texts of the last sample; `g` is the same for all."""
        for m in self._own_models or ():
            m.stored = {k: v for k, v in m.stored.items() if k == "g"}

    def use_sample(self, ecf):
        """Loads a sample and returns its relations between folders and sampled documents."""
        self.gen.ecf = ecf
        return plan.add_near(
            self.gen.create_folder_relations_for_expansion(self.training_data(allfl=False, folder_aug=None)))

    def document_rankings(self, text, queries, seed, where):
        """{query: [{ranker of W: document DataFrame} per topic]} on the current sample, with `text` in the F field."""
        data = self.training_data(allfl=False, folder_aug=self.descriptions(text, seed)[None])
        raw = {r: self.raw_rankings(rx.DOC_RANKERS[r], data, queries, where) for r in ("emb", "colbert")}
        if text == "f":
            raw["bm25t"] = self.raw_rankings(rx.DOC_RANKERS["bm25t"], data, queries, where)  # EVIA's weights
        else:
            if self.bm25f is None:
                raise SystemExit("LLM text in the F field needs the tuned BM25F weights")
            model, dirs = rx.fresh_bm25(rx.TOFS, True, data, functools.partial(rx.BM25Model, field_weights=self.bm25f))
            raw["bm25t"] = {q: [model.search(self.query_text(q[0], q[1], t, q[2])) for t in self.topics] for q in queries}
            rx.drop_terrier_dirs(dirs)
        return {q: [{name: raw[r][q][i] for r, name in W_NAMES.items()} for i in range(len(self.topics))] for q in queries}


def query_keys():
    """{(query type, letter of element 2): the engine's query}"""
    return {(qt, q): (qt, *plan.QUERIES[q]) for qt in plan.QUERY_TYPES for q in plan.QUERIES}
