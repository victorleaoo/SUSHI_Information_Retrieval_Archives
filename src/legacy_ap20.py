"""
legacy_ap20.py
--------------
Writes seed_ap20.json (AP@20 and AP^u per seed and topic, web_app/utils_ap.py) for the legacy runs of all_runs/,
which saved metrics but not their rankings. Nothing else in all_runs/ is touched.

AP@20 is exact, for the original runs: no retrieval is repeated. The stored metric files hold ndcg_cut_5/10/15/20,
recip_rank and count_relevant_top5 at full precision, and together they leave one possible relevance grade for each
of the top 20 ranks (decode_grades). AP@20 only needs those grades.

AP^u also needs to know *which* relevant folder is at a rank, to tell seen from unseen. The rankings are therefore
rebuilt with the runner's own fusion code (run_generator.py) and matched with the decoded grades: when the rebuilt
top 20 has the decoded grades, its folders are taken; otherwise the k-th folder of a grade in the rebuilt ranking is
put at the k-th decoded rank of that grade. The rebuild is not bit-identical where ColBERT is involved (the legacy
runs used PLAID, whose index is random; here MaxSim is exact). Each summary records the share of topics that
matched outright ("uap_exact").

The indexed text changed while the legacy runs were made (August 2026, see git log of run_generator.py): the folder
label was the parent-expanded title alone, later followed by its scope note; and T-FS put the summary before the
label. So a U5 TD run is rebuilt once per candidate (text of the documents' label, text of the ALLFL partner, tuned or
untuned BM25F) and keeps the one that matches most topics over its seeds ("uap_rebuild" in the summary; ties go
to the current code). All other runs use the current code's text, which matched best for them.

The samples are the ones the runs drew: DataLoader.create_random_ecf on data/raw as it was before 2026-12-05, when an
empty folder of box N1906 was removed (it took a sampling slot; it is put back in memory, and the U5 draws are
checked against the pinned ECF_UNIFORM files). A- runs index every document, so no folder is unseen and AP^u does
not exist.

    cd src
    python3 legacy_ap20.py dense --cache DIR                 # Embeddings + ColBERT scores (GPU, ~15 min)
    python3 legacy_ap20.py bm25  --cache DIR --part 0/4      # BM25 scores, one process per part (~2 min each)
    python3 legacy_ap20.py fuse  --cache DIR --part 0/6      # the legacy rankings, one process per part
    python3 legacy_ap20.py write --cache DIR --part 0/6      # all_runs/<run>/seed_ap20.json
"""

import argparse
import collections
import functools
import itertools
import json
import math
import os
import pickle
import re
import shutil
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path[:0] = [p for p in (SRC, os.path.join(ROOT, "web_app"), ROOT) if p not in sys.path]
import utils_ap as ua  # noqa: E402

LEGACY = os.path.join(ROOT, "all_runs")
DEPTH = 20
QUERY_FIELDS = ("T", "TD", "TDN")
FIELD = {"T": "title", "O": "ocr", "F": "folderlabel", "S": "summary"}
EXPANSION = {"m": "same_snc", "s": "similar_snc", "x": "same_box", "d": "close_date"}
# letter of a run name -> rankers, in fusion order (u / t = untuned / tuned BM25F, e = Embeddings, c = ColBERT)
RANKERS = {"B": "u", "L": "t", "C": "c", "E": "e", "V": "tc", "X": "uc", "Y": "ue", "Z": "uec", "W": "tec",
           "b": "u", "c": "c", "e": "e", "x": "uc", "y": "ue", "z": "uec"}
MODEL = {"u": "bm25", "t": "bm25", "e": "embeddings", "c": "colbert"}


# ── exact top-20 grades from the stored metrics ──────────────────────────────
@functools.lru_cache(None)
def qrels():
    out = collections.defaultdict(dict)
    with open(ua.QRELS) as fh:
        for line in fh:
            t, _, f, r = line.split()
            out[t][f] = int(r)
    return dict(out)


def decode_grades(topic, m):
    """The relevance grade (0, 1, 3) at each of the 20 first ranks, from one topic's stored metrics. nDCG at 5, 10,
    15 and 20 gives the gain of each block of 5 ranks; recip_rank and count_relevant_top5 settle the one tie
    (3 at rank 3 = 1 + 1 at ranks 1 and 3). Raises unless exactly one assignment fits."""
    disc = [1 / math.log2(r + 1) for r in range(1, DEPTH + 1)]
    grades = [g for g in qrels()[topic].values() if g > 0]
    ideal = sorted(grades, reverse=True)
    blocks, prev = [], 0.0
    for b, k in enumerate((5, 10, 15, 20)):
        dcg = m[f"ndcg_cut_{k}"] * sum(g * d for g, d in zip(ideal[:k], disc))
        blocks.append([c for c in itertools.product((0, 1, 3), repeat=5)
                       if abs(sum(g * disc[b * 5 + i] for i, g in enumerate(c)) - (dcg - prev)) < 1e-9])
        prev = dcg
    fits = []
    for combo in itertools.product(*blocks):
        p = sum(combo, ())
        first = next((i for i, g in enumerate(p, 1) if g), None)
        if (p.count(3) <= grades.count(3) and p.count(1) <= grades.count(1)
                and sum(1 for g in p[:5] if g) == m["count_relevant_top5"]
                and (abs(m["recip_rank"] - 1 / first) < 1e-9 if first else m["recip_rank"] < 1 / DEPTH)):
            fits.append(p)
    if len(fits) != 1:
        raise ValueError(f"{topic}: {len(fits)} grade assignments fit the stored metrics")
    return fits[0]


def place_folders(topic, grades, rebuilt):
    """(top-20 ranking with the decoded grades, whether the rebuilt ranking had them already). Ranks without a
    relevant folder hold None: AP and AP^u only count them as misses."""
    g = qrels()[topic]
    top = [f if g.get(f, 0) > 0 else None for f in rebuilt[:DEPTH]]
    top += [None] * (DEPTH - len(top))
    if tuple(g.get(f, 0) for f in top) == tuple(grades):
        return top, True
    order = {v: [f for f in rebuilt if g.get(f, 0) == v] for v in (1, 3)}
    for v in order:                                          # relevant folders the rebuilt ranking does not reach
        order[v] += sorted(f for f, x in g.items() if x == v and f not in order[v])
    nxt = {v: iter(order[v]) for v in order}
    return [next(nxt[v]) if v else None for v in grades], False


# ── runs and samples ─────────────────────────────────────────────────────────
def legacy_runs():
    """Every finished legacy run, decoded from its name (sample.query fields.rankers.fields.expansion.partner)."""
    out = []
    for name in sorted(os.listdir(LEGACY)):
        if not os.path.isfile(os.path.join(LEGACY, name, "topics_mean_margin.json")):
            continue
        sample, qf, letter, fs, exp, partner, *protocol = name.split(".")
        out.append({"name": name, "sample": "OFF" if protocol else sample, "qf": qf.rstrip("-"), "letter": letter,
                    "fields": fs.replace("-", ""), "partner": partner,
                    "expansion": [EXPANSION[c] for c in exp[:-1] if c != "-"] if exp.strip("-") else [],
                    "k": int(exp[-1]) if exp.strip("-") else 2})
    return out


def samples():
    from run_generator import RANDOM_SEED_LIST
    return [(u, s) for u in ("U5", "U1", "U2", "U3", "U4", "K5") for s in RANDOM_SEED_LIST] + [("OFF", i)
                                                                                              for i in range(3)]


def field_sets(sample):
    """[(fields in text order, label text)]. Label text: "now" = parent-expanded title + scope note (the current
    code), "aug" = the title alone."""
    one = [(f, "now") for f in ("TOFS", "T", "O", "F", "S")]
    aug = [(f, "aug") for f in ("TOFS", "F", "TSF", "TOF")]
    return {"U5": one + aug, "OFF": one}.get(sample, one[:1])


def candidates(r):
    """The (documents' label text, ALLFL label text, untuned BM25F instead of tuned) a run may have been made with."""
    now = [("now", "now", False)]
    if r["sample"] != "U5" or r["qf"] != "TD":
        return now
    docs = ["now"] if r["letter"] == "-" or "F" not in r["fields"] else \
        ["aug"] if r["fields"] in ("TFS", "TOF") else ["now", "aug"]
    allfl = ["now", "aug"] if r["partner"] != "-" else ["now"]
    untuned = [False, True] if "t" in RANKERS.get(r["letter"], "") and len(r["fields"]) > 1 else [False]
    return list(itertools.product(docs, allfl, untuned))


class Samples:
    """RunGenerator set to one sample at a time."""

    def __init__(self):
        os.chdir(SRC)                                        # DataLoader reads a cwd-relative file
        from run_generator import RunGenerator
        self.gen = RunGenerator()
        self.gen.loader.full_collection["N1906"].setdefault("(empty folder removed 2026-12-05)", [])
        self.labels = {"now": self.gen.folderMetadata, "aug": {}}
        for f, m in self.gen.folderMetadata.items():         # no scope: prepare_training_data falls back to `label`
            m = dict(m)
            m["label"] = m.pop("label_parent_expanded", m["label"])
            self.labels["aug"][f] = m
        self.official = self.gen.loader.load_official_ecf()["ExperimentSets"]

    def use(self, sample, seed):
        g = self.gen
        if sample == "OFF":
            g.ecf = {"ExperimentSets": [self.official[seed]]}
        else:
            g.ecf = g.loader.create_random_ecf(seed, "uneven" if sample == "K5" else "uniform",
                                               docs_per_box=int(sample[1]))
        if sample == "U5":
            with open(os.path.join(ua.ECF_DIR, ua.SAMPLE_FILE["U5"].format(seed))) as fh:
                if json.load(fh)["ExperimentSets"][0]["TrainingDocuments"] != self.docs():
                    raise SystemExit(f"U5 seed {seed}: this copy of data/raw does not draw the pinned sample")

    def docs(self):
        return self.gen.ecf["ExperimentSets"][0]["TrainingDocuments"]

    def seen(self):
        return {d.split("/")[1] for d in self.docs()}

    def topics(self):
        return self.gen.ecf["ExperimentSets"][0]["Topics"]

    def training_data(self, fs, label="now"):
        """fs: a field set, or ALLFL (one entry per folder)."""
        g = self.gen
        g.folderMetadata = self.labels[label]
        g.all_folders_folder_label = fs == "ALLFL"
        g.current_searching_field = ["folderlabel"] if fs == "ALLFL" else [FIELD[c] for c in fs]
        data = g.prepare_training_data()
        g.all_folders_folder_label, g.folderMetadata = False, self.labels["now"]
        return data

    def queries(self):
        return {(t, q): self.gen.base_query(topic, q) for t, topic in self.topics().items() for q in QUERY_FIELDS}


def _save(path, obj):
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(obj, fh)
    os.replace(path + ".tmp", path)


# ── scores ───────────────────────────────────────────────────────────────────
def stage_dense(cache, _part):
    """dense_<sample>_<seed>_<fields>_<label text>.pkl: {(topic, query field): {"e"|"c": (docnos, folders, scores)}}"""
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    import torch
    from src.dspy_experiments.running_experiments import CachedEmbeddingsModel, ExactColBERT
    os.environ["TOKENIZERS_PARALLELISM"] = "true"            # run_generator turns it off on import
    sm, emb, col = Samples(), CachedEmbeddingsModel(), ExactColBERT()
    vec_e, vec_c = {}, {}                                    # text -> encoding: samples share documents

    def score(name, fs, label):
        path = os.path.join(cache, f"dense_{name}_{fs}_{label}.pkl")
        if os.path.exists(path):
            return
        data = sm.training_data(fs, label)
        texts = [d["text_blob"] for d in data]
        new = list(dict.fromkeys(t for t in texts if t not in vec_e))
        if new:
            vec_e.update(zip(new, emb.model.encode(new, convert_to_tensor=True, batch_size=128).cpu()))
            enc = col.model.encode(new, batch_size=128, is_query=False, show_progress_bar=False)
            vec_c.update((t, torch.as_tensor(v, dtype=torch.float16)) for t, v in zip(new, enc))
        emb.metadata_map = [{"docno": d["docno"], "folder": d["folder"]} for d in data]
        emb.doc_embeddings = torch.stack([vec_e[t] for t in texts]).to(col.device)
        col.docnos, col.folders = [str(d["docno"]) for d in data], [d["folder"] for d in data]
        docs = [vec_c[t].float() for t in texts]
        n = torch.tensor([len(d) for d in docs])
        col.docs = torch.nn.utils.rnn.pad_sequence(docs, batch_first=True).to(col.device)
        col.pad = (torch.arange(col.docs.shape[1])[None, :] >= n[:, None]).to(col.device)
        out = {}
        for key, q in sm.queries().items():
            dfs = {"e": emb.search(q), "c": col.search(q)}
            out[key] = {m: (list(d.docno), list(d.folder), list(d.score)) for m, d in dfs.items()}
        _save(path, out)

    sm.use("U5", 1)
    for label in sm.labels:
        score("ALL_0", "ALLFL", label)
    for sample, seed in samples():
        sm.use(sample, seed)
        for fs, label in field_sets(sample) if sample != "OFF" else [("TOFS", "now")]:
            score(f"{sample}_{seed}", fs, label)
        print("dense", sample, seed, flush=True)


def stage_bm25(cache, part):
    """bm25_<sample>_<seed>_<fields>_<label text>_<u|t>.pkl: {(topic, query field): (docnos, folders, scores)}"""
    import pandas as pd
    from models import BM25Model
    sm = Samples()
    work = os.path.join(cache, f"terrier_{part[0]}")         # BM25Model indexes under the current directory
    os.makedirs(work, exist_ok=True)
    os.chdir(work)

    def score(name, fs, label, tuned):
        path = os.path.join(cache, f"bm25_{name}_{fs}_{label}_{'t' if tuned else 'u'}.pkl")
        if os.path.exists(path):
            return
        model = BM25Model(["folderlabel"] if fs == "ALLFL" else [FIELD[c] for c in fs], tuned_weights=tuned)
        model.train(sm.training_data(fs, label))
        qs = sm.queries()
        keys = list(qs)
        res = model.retriever.transform(pd.DataFrame({           # BM25Model.search's cleaning, all queries at once
            "qid": [str(i) for i in range(len(keys))],
            "query": [re.sub(r"[^a-zA-Z0-9\s]", "", qs[k]) for k in keys]}))
        out = {k: ([], [], []) for k in keys}
        for qid, d in res.groupby("qid", sort=False):
            out[keys[int(qid)]] = (list(d.docno), list(d.folder), list(d.score))
        _save(path, out)
        shutil.rmtree(os.path.join(work, "terrierindex"), ignore_errors=True)

    if part[0] == 0:
        sm.use("U5", 1)
        for label in sm.labels:
            score("ALL_0", "ALLFL", label, False)
    for sample, seed in samples()[part[0]::part[1]]:
        sm.use(sample, seed)
        for fs, label in field_sets(sample):
            if len(fs) > 1:                                  # one field: BM25, which has no tuned weights
                score(f"{sample}_{seed}", fs, label, True)
            if sample in ("U5", "OFF"):
                score(f"{sample}_{seed}", fs, label, False)
        print("bm25", sample, seed, flush=True)


# ── rankings ─────────────────────────────────────────────────────────────────
class Fuser:
    """The legacy rankings of the current sample, from the cached scores and RunGenerator.rank_query."""

    def __init__(self, cache, sm):
        self.cache, self.sm, self.partners = cache, sm, {}

    @functools.lru_cache(maxsize=40)
    def scores(self, name, fs, label, m):
        kind = f"bm25_{name}_{fs}_{label}_{m}" if m in "ut" else f"dense_{name}_{fs}_{label}"
        with open(os.path.join(self.cache, kind + ".pkl"), "rb") as fh:
            res = pickle.load(fh)
        return res if m in "ut" else {k: v[m] for k, v in res.items()}

    def rank(self, name, fs, label, letter, qf, untuned=False, expansion=(), k=2):
        import pandas as pd
        ms = ["u" if m == "t" and (untuned or len(fs) == 1) else m for m in RANKERS[letter]]

        class Cached:
            def __init__(self, res):
                self.res = res

            def search(self, key):
                return pd.DataFrame(dict(zip(("docno", "folder", "score"), self.res[key])))

        g = self.sm.gen
        g.models, g.expansion, g.expansion_ceiling_k = [MODEL[m] for m in ms], list(expansion), k
        g.rrf_input, g.run_type = "docs", "random"
        g.active_models = {MODEL[m]: Cached(self.scores(name, fs, label, m)) for m in ms}
        return [{"Id": t, "RankedList": g.rank_query((t, qf))} for t in self.sm.topics()]

    def allfl(self, letter, qf, label):
        key = (letter, qf, label, tuple(self.sm.topics()))   # an official-ECF set has 15 topics
        if key not in self.partners:
            self.partners[key] = self.rank("ALL_0", "ALLFL", label, letter, qf)
        return self.partners[key]

    def run(self, r, name):
        """{candidate: ranked topics}"""
        from hybrid_models import perform_hybrid_fusion
        out, main = {}, {}
        for cand in candidates(r):
            docs, allfl, untuned = cand
            if r["letter"] == "-":
                out[cand] = self.allfl(r["partner"], r["qf"], allfl)
                continue
            if (docs, untuned) not in main:
                fs = "TSF" if r["fields"] == "TFS" else r["fields"]
                main[docs, untuned] = self.rank(name, fs, docs if "F" in fs else "now", r["letter"], r["qf"], untuned,
                                                r["expansion"], r["k"])
            out[cand] = main[docs, untuned] if r["partner"] == "-" else \
                perform_hybrid_fusion(main[docs, untuned], self.allfl(r["partner"], r["qf"], allfl))
        return out


def stage_fuse(cache, part):
    """fused_<sample>_<seed>.pkl: {"seen": folders of the sample,
                                   "runs": {run: {candidate: {topic: folders, best first}}}}"""
    sm = Samples()
    fuser, runs = Fuser(cache, sm), legacy_runs()
    for sample, seed in samples()[part[0]::part[1]]:
        sm.use(sample, seed)
        todo = [r for r in runs if r["sample"] == sample]
        if any(r["expansion"] for r in todo):
            sm.gen.relations = sm.gen.create_folder_relations_for_expansion(sm.training_data("TOFS"))
        out = {r["name"]: {c: {x["Id"]: x["RankedList"] for x in ranked}
                           for c, ranked in fuser.run(r, f"{sample}_{seed}").items()} for r in todo}
        _save(os.path.join(cache, f"fused_{sample}_{seed}.pkl"), {"seen": sm.seen(), "runs": out})
        fuser.scores.cache_clear()
        print("fuse", sample, seed, len(out), flush=True)


# ── summaries ────────────────────────────────────────────────────────────────
def stage_write(cache, part):
    rel, rnd = ua.load_qrels(), lambda x: None if x is None else round(x, 6)
    mine = {r["name"] for r in legacy_runs()[part[0]::part[1]]}
    by_run = collections.defaultdict(dict)                   # run -> {seed: ({candidate: rankings}, seen folders)}
    for sample, seed in samples():
        with open(os.path.join(cache, f"fused_{sample}_{seed}.pkl"), "rb") as fh:
            d = pickle.load(fh)
        for name, ranked in d["runs"].items():
            if name not in mine:
                continue
            by_run[name][seed] = (ranked, d["seen"])
    for r in legacy_runs()[part[0]::part[1]]:
        name, path = r["name"], os.path.join(LEGACY, r["name"])
        with_u = r["sample"] != "A-"
        keys = {"OFF": ["OfficialECF"], "A-": ["AllDocuments"]}.get(r["sample"]) or \
            [f"Random{s}" for s in sorted(by_run[name])]
        grades = {}
        for key in keys:
            with open(os.path.join(path, f"{key}_TopicsFolderMetrics.json"), encoding="utf-8") as fh:
                stored = json.load(fh)
            grades[key] = [decode_grades(t, stored[t]) if t in stored else (0,) * DEPTH      # nothing retrieved
                           for t in ua.QRELS_TOPICS]

        def rebuilt(key, i):
            return by_run[name][i // 15 if r["sample"] == "OFF" else int(key[6:])]

        best = None
        for cand in candidates(r) if with_u else [None]:
            tops = {k: [place_folders(t, g, rebuilt(k, i)[0][cand][t] if with_u else [])
                        for i, (t, g) in enumerate(zip(ua.QRELS_TOPICS, grades[k]))] for k in keys}
            n = sum(same for ts in tops.values() for _, same in ts)
            if best is None or n > best[0]:
                best = (n, cand, tops)
        n, cand, tops = best
        out = {}
        for k in keys:
            out[k] = {"ap": [rnd(ua.ap(top, rel[t])) for t, (top, _) in zip(ua.QRELS_TOPICS, tops[k])]}
            if with_u:
                out[k]["uap"] = [rnd(ua.uap(top, rel[t], rebuilt(k, i)[1]))
                                 for i, (t, (top, _)) in enumerate(zip(ua.QRELS_TOPICS, tops[k]))]
        summary = {"metric": "ap@20, ap^u@20", "topics": ua.TOPIC_KEYS, "has_uap": with_u,
                   "source": "src/legacy_ap20.py: AP@20 decoded from the stored metrics (exact)"
                             + ("; AP^u with folders from rebuilt rankings" if with_u else "")}
        note = "no AP^u"
        if with_u:
            summary["uap_exact"] = round(n / (45 * len(keys)), 4)
            summary["uap_rebuild"] = {"documents_label": cand[0], "allfl_label": cand[1], "untuned_bm25f": cand[2]}
            note = f"uap_exact {summary['uap_exact']:.3f}  {cand}"
        with open(os.path.join(path, ua.AP_SUMMARY), "w", encoding="utf-8") as fh:
            json.dump(summary | {"seeds": out}, fh, separators=(",", ":"))
        print(f"{name:42s} seeds {len(keys):2d}  {note}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("dense", "bm25", "fuse", "write"))
    ap.add_argument("--cache", required=True, help="directory for the scores and rankings (~2 GB)")
    ap.add_argument("--part", default="0/1", help="i/n: this process takes every n-th sample (write: run) from the i-th")
    args = ap.parse_args()
    cache = os.path.abspath(args.cache)
    os.makedirs(cache, exist_ok=True)
    part = tuple(int(x) for x in args.part.split("/"))
    globals()[f"stage_{args.stage}"](cache, part)


if __name__ == "__main__":
    main()
