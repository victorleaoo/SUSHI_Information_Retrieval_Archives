"""Step 3: the multi-seed retrieval scorer, the metric behind every optimization step.

score(topic_id, qf, expansion) runs the expanded query through
  - W.TOFS.s---2.c for each of the 5 optimization seeds (main ranker + ALLFL ColBERT, fused), and
  - -.----.-.b (the ALLFL BM25 ranker, independent of the seed),
and returns the mean of their nDCG@10, plus the rankings the feedback needs.

ColBERT is scored exactly (MaxSim against every document), with running_experiments.py's ExactColBERT,
as the reported runs are: a PLAID index is random to build, so it would not reproduce them.

Every index is built once, when the scorer is created (about 2 minutes), and kept in memory.
Scores are cached on disk, so a restarted optimization never pays for the same query twice.
"""
import copy
import hashlib
import os
import statistics
import sys
import threading

import pytrec_eval
from diskcache import Cache

from src.dspy_experiments.common import LUNA_ROOT, PROJECT_ROOT, load_sample, load_topics, log

# run_generator.py uses bare imports and cwd-relative paths (index folders, RGdistribution.xlsx),
# so import it the way the other experiment scripts run it: from src/.
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
sys.path.insert(0, SRC_DIR)
os.chdir(SRC_DIR)
from hybrid_models import perform_hybrid_fusion  # noqa: E402
from models import BM25Model  # noqa: E402
from run_generator import FOLDER_QRELS_PATH, RANDOM_SEED_LIST, RunGenerator  # noqa: E402
from run_new_experiments import ALLFL_FIELDS, CONFIGS, TOFS_FIELDS  # noqa: E402
from src.dspy_experiments.running_experiments import CachedEmbeddingsModel, ExactColBERT  # noqa: E402

OPT_SEEDS = (7, 13, 21, 56, 88)
assert not set(OPT_SEEDS) & set(RANDOM_SEED_LIST), "optimization seeds must not be reporting seeds"
W_KWARGS = next(c for c in CONFIGS if c["suffix"] == "W.TOFS.s---2.c")["kwargs"]
SCORER_VERSION = "v2"   # bump after any change to retrieval code: it invalidates the disk cache
CACHE_DIR = os.path.join(LUNA_ROOT, "scorer_cache")


def load_folder_qrels(path=FOLDER_QRELS_PATH):
    """{topic_id: {folder_id: grade}} from the TREC-format folder qrels (grades 0, 1, 3)."""
    qrels = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4:
                qrels.setdefault(parts[0], {})[parts[2]] = int(parts[3])
    return qrels


def fuse(main_ranking, allfl_ranking):
    """The same weighted RRF run_hybrid() applies (defaults: k=0, weights 1.0 / 0.65)."""
    fused = perform_hybrid_fusion([{"Id": "q", "RankedList": main_ranking}],
                                  [{"Id": "q", "RankedList": allfl_ranking}])
    return fused[0]["RankedList"]


class MultiSeedScorer:
    def __init__(self, seeds=OPT_SEEDS, cache_dir=CACHE_DIR):
        self.seeds = tuple(seeds)
        self.tag = f"{SCORER_VERSION}|{','.join(map(str, self.seeds))}"
        self._lock = threading.Lock()
        self.topics = {t["ID"]: t for t in load_topics()}
        self.qrels = load_folder_qrels()
        self._evaluators = {t: pytrec_eval.RelevanceEvaluator({t: q}, {"ndcg_cut_10"})
                            for t, q in self.qrels.items()}
        self.cache = Cache(cache_dir)

        log("Loading model weights (once, shared by every index)")
        emb, col = CachedEmbeddingsModel(), ExactColBERT()
        self.main = {}
        for seed in self.seeds:
            log(f"Building W.TOFS.s---2 for seed {seed}")
            self.main[seed] = self._build_main(seed, emb, col)
        log("Building the ALLFL ColBERT and ALLFL BM25 rankers")
        self.allfl_colbert = self._build_allfl("colbert", col)
        self.allfl_bm25 = self._build_allfl("bm25", None)
        log("Scorer ready")

    # ------------------------------------------------------------------ building
    def _build_main(self, seed, emb, col):
        """What run_single_seed() does for W.TOFS.s---2, but with shared weights and kept in memory."""
        g = RunGenerator(searching_fields=[TOFS_FIELDS], query_fields=["TD"], **W_KWARGS)
        g.current_searching_field, g.random_seed = TOFS_FIELDS, seed
        assert g.docs_per_box == 5, "only the 5-per-box samples are pinned"
        g.ecf = load_sample(seed, g.sampling)
        data = g.prepare_training_data()
        g.relations = g.create_folder_relations_for_expansion(data)
        bm25 = BM25Model(TOFS_FIELDS, tuned_weights=g.bm25_tuned)
        e = copy.copy(emb)                      # shares the encoder, gets its own doc matrix
        c = copy.copy(col)                      # shares the encoder, gets its own doc tensor
        for model in (bm25, e, c):
            model.train(data)
        g.active_models = {"bm25": bm25, "embeddings": e, "colbert": c}
        return g

    def _build_allfl(self, model_name, col):
        """make_allfl_colbert() / make_allfl_bm25() from run_new_experiments.py, trained once."""
        g = RunGenerator(searching_fields=[ALLFL_FIELDS], query_fields=["TD"], models=[model_name],
                         bm25_tuned=False, expansion=[], all_folders_folder_label=True)
        g.current_searching_field, g.random_seed = ALLFL_FIELDS, 0
        data = g.prepare_training_data()
        if model_name == "bm25":
            model = BM25Model(ALLFL_FIELDS, tuned_weights=False)
        else:
            model = copy.copy(col)
        model.train(data)
        g.active_models = {model_name: model}
        return g

    # ------------------------------------------------------------------ scoring
    def query(self, topic_id, qf, expansion=""):
        """Exactly the string run_generator.py searches: base query, then '. ' + expansion."""
        base = RunGenerator.base_query(self.topics[topic_id], qf)
        return f"{base}. {expansion}".strip() if expansion else base

    def rankings(self, query):
        """Ranked folder IDs: {seed: W.TOFS.s---2.c ranking} and the ALLFL BM25 ranking."""
        with self._lock:   # PyTerrier's JVM and the GPU are shared: one query at a time
            allfl_c = self.allfl_colbert.rank_query(query)
            w = {seed: fuse(g.rank_query(query), allfl_c) for seed, g in self.main.items()}
            allfl_b = self.allfl_bm25.rank_query(query)
        return w, allfl_b

    def ndcg10(self, topic_id, ranking):
        if topic_id not in self._evaluators:
            return 0.0
        run = {topic_id: {f: float(len(ranking) - i) for i, f in enumerate(ranking)}}
        return self._evaluators[topic_id].evaluate(run)[topic_id]["ndcg_cut_10"]

    def score(self, topic_id, qf, expansion="", use_cache=True):
        key = (self.tag, topic_id, qf, hashlib.sha1(expansion.encode("utf-8")).hexdigest())
        if use_cache:
            hit = self.cache.get(key)
            if hit is not None:
                return hit
        w, allfl_b = self.rankings(self.query(topic_id, qf, expansion))
        w_per_seed = {seed: self.ndcg10(topic_id, r) for seed, r in w.items()}
        w_mean = statistics.mean(w_per_seed.values())
        b = self.ndcg10(topic_id, allfl_b)
        result = {"score": (w_mean + b) / 2, "w": w_mean, "allfl_bm25": b, "w_per_seed": w_per_seed,
                  "w_top10": {seed: r[:10] for seed, r in w.items()}, "bm25_top10": allfl_b[:10]}
        self.cache.set(key, result)
        return result

    def relevant(self, topic_id):
        return sorted(f for f, g in self.qrels.get(topic_id, {}).items() if g > 0)
