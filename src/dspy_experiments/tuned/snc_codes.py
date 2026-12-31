"""Small test (2026-12-30): should the `R` query (Related SNC) also have the SNC codes the LLM chose, not only their
meanings? No LLM calls. Uses the 5 tuning samples, which are never reported, and the folder texts that exist for them
(f, g, w). Writes only to data/tuning_gist/snc_codes/.

  python3 -m src.dspy_experiments.tuned.snc_codes rankings   GPU, once
  python3 -m src.dspy_experiments.tuned.snc_codes compare                 no GPU: the runs without propagation
  python3 -m src.dspy_experiments.tuned.snc_codes compare --propagation   no GPU: the runs with propagation

Four cases: code in the query or not x code in the folder text or not.
- Query: each code right before its meaning ("SP 10 SPACE & ASTRONAUTICS: ..."). BM25 gets "POL 15 1" for POL 15-1, as
  Terrier splits the indexed text; BM25Model's cleaner would make it "POL 151", which no text has.
- Folder text: the folder's own code (metadata) before its label, in both searches. Unknown codes are left out.

Rule, fixed before the results: over the 54 runs without propagation, each topic's mean difference to the case without
codes; randomization test, p < 0.05, on nDCG@5 and on MAP^u. Codes are used only if one metric gets significantly better
and the other does not get significantly worse. Everything else printed is only to understand the result.
"""
import argparse
import os
import pickle
import sys
import warnings
from collections import defaultdict

import numpy as np

from src.dspy_experiments.common import PROJECT_ROOT, log
from src.dspy_experiments.tuned import fusion, plan

OUT = os.path.join(plan.TUNING_DIR, "snc_codes")
RANKINGS = os.path.join(OUT, "rankings.pkl")
TEXTS = "fgw"
WITH_CODES = "hw+codes"  # name of the query set with the codes
KEYS = [(qt, code) for qt in plan.QUERY_TYPES for code in (False, True)]  # code: the query has the codes
CASES = {"query": (True, False), "folder text": (False, True), "both": (True, True)}  # (query, folder text)


def coded_query(plain, parsed, spaced):
    """The R query with each code before its meaning. plain: the topic's text without LLM text."""
    code = (lambda c: c.replace("-", " ")) if spaced else (lambda c: c)
    assert len(parsed["snc_codes"]) == len(parsed["label_text"])
    meanings = " ".join(f"{code(c)} {m}" for c, m in zip(parsed["snc_codes"], parsed["label_text"]))
    return f"{plain}. {meanings} {', '.join(parsed['subject_terms'])}".strip()


def coded_folders(metadata):
    """A copy of the folder metadata whose searched label starts with the folder's code."""
    out = {}
    for f, x in metadata.items():
        field = "label_parent_expanded" if "label_parent_expanded" in x and "scope_truncated" in x else "label"
        known = x["snc"] != "Unknown" and not (field == "label" and x["label"].startswith(x["snc"] + " "))
        out[f] = {**x, field: f"{x['snc']} {x[field]}"} if known else x
    return out


def make_engine():
    from src.dspy_experiments import running_experiments as rx
    from src.dspy_experiments.tuned.engine import TunedEngine

    class Engine(TunedEngine):
        spaced = True  # TunedEngine.document_rankings asks for the BM25 queries outside raw_rankings

        def raw_rankings(self, spec, *args, **kwargs):
            self.spaced = spec[0] == "bm25"
            try:
                return super().raw_rankings(spec, *args, **kwargs)
            finally:
                self.spaced = True

        def query_text(self, qt, variant, topic, query_set=None):
            if query_set != WITH_CODES:
                return super().query_text(qt, variant, topic, query_set)
            parsed = self._sets["hw"][0][qt][topic["ID"]]["folder_label"]["parsed"]
            return coded_query(super().query_text(qt, None, topic, "hw"), parsed, self.spaced)

    return Engine(plan.load_weights()["bm25f"]), rx


def rankings():
    engine, _ = make_engine()
    from src.dspy_experiments.tuned import worker
    queries = {k: (k[0], "FL", WITH_CODES if k[1] else "hw") for k in KEYS}
    for qt, _ in KEYS[::2]:
        for spaced in (False, True):
            engine.spaced = spaced
            log(f"{qt}, {'BM25' if spaced else 'neural'}: {engine.query_text(*queries[(qt, True)][:2], engine.topics[1], WITH_CODES)}")
    samples = fusion.optimization_samples(engine)
    plain, coded = engine.gen.folderMetadata, coded_folders(engine.gen.folderMetadata)
    log(f"folder texts that get a code: {sum(plain[f] != coded[f] for f in plain)} of {len(plain)}")
    out = {"topics": engine.topic_ids, "folders": {}, "docs": {}, "seen": {}, "relations": {}}
    for in_folder in (False, True):
        engine.gen.folderMetadata = coded if in_folder else plain
        tag = "code in the folder text" if in_folder else "folder text as it is"
        for text in TEXTS:
            lists = engine.folder_lists(text, plan.RANKERS, set(queries.values()), None, f"[{tag}][{text}]")
            for r in plan.RANKERS:
                for k, q in queries.items():
                    out["folders"][(in_folder, text, r, k)] = lists[(r, q)]
        for n, (seed, ecf) in enumerate(samples.items(), 1):
            out["relations"][seed] = engine.use_sample(ecf)
            out["seen"][seed] = {d.split("/")[1] for d in ecf["ExperimentSets"][0]["TrainingDocuments"]}
            for text in TEXTS:
                docs = engine.document_rankings(text, set(queries.values()), None, f"[{tag}][sample {n}/5][{text}]")
                for k, q in queries.items():
                    out["docs"][(in_folder, seed, text, k)] = [worker.document_scores(d) for d in docs[q]]
    os.makedirs(OUT, exist_ok=True)
    with open(RANKINGS + ".tmp", "wb") as f:
        pickle.dump(out, f)
    os.replace(RANKINGS + ".tmp", RANKINGS)
    log(f"saved {RANKINGS}")


_JOB = None  # (rankings, final weights, scorer): the worker processes are copies of this one
WITH_PROPAGATION = [(rel, k) for rel in plan.RELATIONS for k in plan.MAX_RANKS]


def _job(in_folder, seed, text, key, variants):
    """{(search, ranker, propagation): (nDCG@5, AP@20, AP^u) per topic} of one case, sample, folder text and query."""
    from src.dspy_experiments.tuned import worker
    data, final, score = _JOB
    topics, seen, out = data["topics"], data["seen"][seed], {}

    def measure(lists):
        ap = [score.ua.ap(x[:20], score.rel[t]) if score.rel[t] else np.nan for t, x in zip(topics, lists)]
        return score.ndcg(lists, 5), np.array(ap, dtype=float), score.apu(lists, seen)

    for r in plan.RANKERS if (None, 0) in variants else ():
        out[("folder", r, "")] = measure(data["folders"][(in_folder, text, r, key)])
    for rel, k in variants:
        name = f"{plan.RELATIONS[rel][0]}{k}" if rel else ""
        base = [worker.ranked_folders(d, data["relations"][seed], rel, k) for d in data["docs"][(in_folder, seed, text, key)]]
        out[("document", "", name)] = measure(base)
        for r in plan.BLOCK3_RANKERS if rel else plan.RANKERS:
            weight = plan.PLAIN_FINAL if text == "f" else final[r]
            out[("both", r, name)] = measure(
                worker.fuse(topics, base, data["folders"][(in_folder, text, r, key)], weight, text))
    return out


def _p_value(diffs):
    from utils_stats import randomization_p_value
    return randomization_p_value(diffs)["p_value"]


def compare(workers, propagation):
    global _JOB
    from src.dspy_experiments.tuned import worker
    with open(RANKINGS, "rb") as f:
        data = pickle.load(f)
    _JOB = data, plan.load_weights()["final"], fusion.Scorer(data["topics"])
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "web_app"))
    import utils_stats  # noqa: F401  (before the worker processes, which are copies of this one)
    warnings.simplefilter("ignore", RuntimeWarning)  # topics without an unseen relevant folder

    # The case without codes must be the saved `R` rankings of the tuning
    saved, same = fusion.load_rankings(), []
    for (in_folder, text, r, (qt, code)), lists in data["folders"].items():
        if not in_folder and not code and text in "fg":
            same.append(saved["folders"][text][(r, (qt, "R"))] == lists)
    for (in_folder, seed, text, (qt, code)), docs in data["docs"].items():
        if not in_folder and not code and text in "fg":
            old = saved["docs"][(seed, text)][(qt, "R")]
            same.append([worker.ranked_folders(d) for d in docs] == [worker.ranked_folders(d) for d in old])
    print(f"rankings without codes equal to the saved ones: {sum(same)} of {len(same)}")

    scores = defaultdict(list)  # (case, run) -> per sample, (3 metrics x 45 topics)
    variants = WITH_PROPAGATION if propagation else [(None, 0)]
    with worker.Pool(workers) as pool:
        jobs = {(i, s, t, k): pool.submit(_job, i, s, t, k, variants)
                for i in (False, True) for s in plan.OPT_SEEDS for t in TEXTS for k in KEYS}
        for (in_folder, _, text, (qt, code)), job in jobs.items():
            for (search, ranker, prop), m in job.result().items():
                scores[((code, in_folder), (qt, text, search, ranker, prop))].append(m)
        runs = list(dict.fromkeys(run for _, run in scores))
        table = {c: np.array([np.nanmean(np.array(scores[(c, run)]), axis=0) for run in runs])
                 for c in [(False, False), *CASES.values()]}  # case -> runs x metrics x topics
        with open(os.path.join(OUT, f"scores{'_propagation' if propagation else ''}.pkl"), "wb") as f:
            pickle.dump({"runs": runs, "topics": data["topics"], "metrics": ["ndcg5", "map20", "map_u"], "table": table}, f)

        reports = []
        for title, chosen in groups(propagation):
            rows = [i for i, run in enumerate(runs) if chosen(*run)]
            base, cases = np.nanmean(table[(False, False)][rows], axis=0), {}
            for name, case in CASES.items():
                diffs = np.nanmean(table[case][rows], axis=0) - base
                cases[name] = [(d := x[~np.isnan(x)], pool.submit(_p_value, d)) for x in diffs]
            reports.append((title, len(rows), np.nanmean(base, axis=1), cases))
        print("\nDifference to the case without codes; p of the randomization test; topics better + and worse -")
        print(f"{'':<22}{'nDCG@5':>10}{'':21}{'MAP@20':>10}{'':21}{'MAP^u':>10}")
        for title, n, base, cases in reports:
            print(f"\n{title} ({n} runs)\n  {'without codes':<20}" + "".join(f"{b:>10.4f}{'':21}" for b in base))
            for name, cells in cases.items():
                print(f"  code in {name:<12}" + "".join(
                    f"{d.mean():>+10.4f} p={p.result():<6.3f}{'*' if p.result() < 0.05 else ' '} "
                    f"{sum(d > 1e-9):>2}+{sum(d < -1e-9):>3}- " for d, p in cells))


def groups(propagation):
    """[(title, which runs)]; the first one without propagation is the one that decides."""
    out = [("with propagation" if propagation else "DECISION: all runs without propagation", lambda *run: True)]
    for x, title in (("folder", "folder label search alone"), ("document", "document search alone"), ("both", "both searches")):
        if not (propagation and x == "folder"):
            out.append((title, lambda qt, t, s, r, p, x=x: s == x))
    for x, title in zip(TEXTS, ("plain label (f)", "gist (g)", "gist with web notes (w)")):
        out.append((title, lambda qt, t, s, r, p, x=x: t == x))
    for x, title in zip(plan.RANKERS, ("BM25", "ColBERT", "Embeddings", "BM25 + Embeddings")) if not propagation else ():
        out.append((f"folder label search alone, {title}", lambda qt, t, s, r, p, x=x: s == "folder" and r == x))
    return out + [(f"query {x}", lambda qt, t, s, r, p, x=x: qt == x) for x in plan.QUERY_TYPES]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["rankings", "compare"])
    ap.add_argument("--propagation", action="store_true", help="compare: the runs with propagation instead")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    rankings() if args.what == "rankings" else compare(args.workers, args.propagation)
