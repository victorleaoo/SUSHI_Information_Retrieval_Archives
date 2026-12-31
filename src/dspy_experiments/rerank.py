"""Step 10: listwise LLM reranking of the top 20, on seven first stages chosen by a fixed rule.

Reads the runs running_experiments.py writes to all_runs_luna_untuned/: one folder per run with info.json, one
<name>_TopicsFolderMetrics.json per seed (<name> is Random<seed>, or AllFolderLabel for a seed-independent
run) and that seed's top-20 ranking in runs/<name>.tsv. Writes each reranked run, in the same layout, to
runs_not_covered/all_runs_luna_rerank/<name>, the first stage's name with its reranker segment (the last) set to the reranker's
code (run_names.RERANK_CODE: RRN -> R), and the before/after report to runs_not_covered/all_runs_luna_rerank/rerank_results.md.
The model's answers are cached under data/llm_calls_luna/rerank/<the same name>/.

Rule (fixed 17 October, before any reranking). A family is table x configuration x query column x query
set; its score is the mean nDCG@5 of its T, TD and TDN runs (each run: its cell in build_luna_tables, the
mean over seeds of the mean over topics). Only U5 runs (uniform sample) count, and in-sample query text
(opt_all) never does.
  1 PLAIN  plain query            4 FLWEB  plain query            6 FLEV  plain query
  2 FLAUG  plain query            5 FLWEB  query expansion        7 FLEV  query expansion
  3 FLAUG  query expansion
FLWEB is running_experiments' FW table. "Query expansion" is any column but the plain query, with
hand-written, cross-validated or web text. Each pick is the best finished family of its kind, reranked with
one hand-written prompt with reasoning off (RRN). RRM, the same prompt with reasoning medium, has no run-name
code (run_names.RERANK_CODE), so it cannot be run until it gets one. The model sees the topic's plain
text for the formulation and, per candidate, the folder's label, subject meaning and scope note. The
configurations whose first stage searched the sampled documents (*.TOFS: W., and B., C., E. if one is
picked) also show the title and summary of up to 3 of the folder's documents in that seed's sample; the
all-folder-label configurations (-.----.-.b/c/e) and B.--F- show no documents.

Usage (project root):
  python3 -m src.dspy_experiments.rerank --list        every family found, by table, with its score
  python3 -m src.dspy_experiments.rerank --select      applies the rule once -> data/llm_calls_luna/rerank_picks.json
  python3 -m src.dspy_experiments.rerank --dry-run     calls still to make per pick, and an estimated cost
  nohup python3 -m src.dspy_experiments.rerank --run > data/llm_calls_luna/logs/rerank.out 2>&1 &
  python3 -m src.dspy_experiments.rerank --status      which reranked runs are finished, tokens spent
  python3 -m src.dspy_experiments.rerank --report      before and after, per run -> runs_not_covered/all_runs_luna_rerank/rerank_results.md

Plan stages (PLAN_STAGES): first stages reports/dissertation_plan.md §4 names beyond the rule's seven, numbered
from 8. A stage run with retrieval fixes is read from all_runs_luna_fix/<fixes>/ and reranked into the same
subfolder of runs_not_covered/all_runs_luna_rerank/ (and of the answer cache).
"""
import argparse
import contextlib
import glob
import io
import os
import re
import sys
from datetime import datetime

import dspy
import numpy as np

from src.dspy_experiments import lm as _lm  # noqa: F401  (configures DSPy: task LM, adapter, cache)
from src.dspy_experiments.common import (CTX, LUNA_ROOT, PROJECT_ROOT, QUERY_TYPE_FIELDS, build_folder_fields,
                                         build_query_text, load_folders, load_json, load_sample, load_topics, log,
                                         normalize_field, save_json, usage_of)
from src.dspy_experiments.stats import ALPHA, holm, paired, topic_means
from src.dspy_experiments.signatures import (RerankFolders, RerankFoldersByLabel, ok_permutation, refined,
                                             repair_permutation, run_batch)
from src.run_names import RERANK_CODE, decode_llm, folder_name, nine_part, old_to_new, run_name

SRC_DIR = os.path.join(PROJECT_ROOT, "src")
RUNS_ROOT = os.path.join(PROJECT_ROOT, "all_runs_luna_untuned")
FIX_ROOT = os.path.join(PROJECT_ROOT, "all_runs_luna_fix")
OUT_ROOT = os.path.join(PROJECT_ROOT, "runs_not_covered/all_runs_luna_rerank")
PICKS_PATH = os.path.join(LUNA_ROOT, "rerank_picks.json")
CACHE_DIR = os.path.join(LUNA_ROOT, "rerank")
QRELS_PATH = os.path.join(PROJECT_ROOT, "qrels", "formal-folder-qrel.txt")  # run_generator.FOLDER_QRELS_PATH
METRICS_SUFFIX = "_TopicsFolderMetrics.json"
QTS = ("T", "TD", "TDN")
DEPTH = 20                       # the runner keeps the top 20 of every seed (TOP_RUN_DEPTH)
DOCS_PER_BOX = 5                 # the U5 sample, as in running_experiments.py
DOCS_PER_CANDIDATE = 3           # sampled documents shown per candidate, as 'title - summary'
SCOPE_WORDS = 40
DOC_CONFIGS = ("W.TOFS", "B.TOFS", "C.TOFS", "E.TOFS")   # first stages that searched the sampled documents
PLAIN_COLUMNS = ("BASE",)
TABLE_ALIASES = {"FW": "FLWEB"}
QUERY_SET_TAGS = {"QH": "hw", "QCV": "opt_cv", "QALL": "opt_all", "QWEB": "web", "QHB": "handbook",
                  "hw": "hw", "opt_cv": "opt_cv", "opt_all": "opt_all", "web": "web", "handbook": "handbook"}
NAME_CODE = {"hw": "hw", "opt_cv": "QCV", "opt_all": "QALL", "web": "QWEB", "handbook": "QHB"}  # run_names' code
IN_SAMPLE = ("opt_all",)
PICKS = [(1, "PLAIN", "plain"), (2, "FLAUG", "plain"), (3, "FLAUG", "expanded"), (4, "FLWEB", "plain"),
         (5, "FLWEB", "expanded"), (6, "FLEV", "plain"), (7, "FLEV", "expanded")]
# number -> (table, configuration, column, query set, fixes). 8 is stage 3 of C7/C8 (plan §4): the best RQ2 folder
# text + CT on W, FL-ev+web (C6 passed the spend rule on 30 seeds; the user's go 2026-11-04), with the order fix
# W's FL-ev rows were run with (E2).
PLAN_STAGES = {8: ("FWEV", "W.TOFS.s---2.c", "CT", "hw", "order")}
RERANKERS = {"RRN": None, "RRM": "medium"}   # suffix -> reasoning effort (None = the task LM's: off)
RERANKER_TEXT = {"RRN": "reasoning off", "RRM": "reasoning medium"}
PRICE_IN, PRICE_OUT = 0.10, 0.50             # $ per million tokens, standard tier
# Only the top 20 exist, so before and after are compared on metrics cut at 20 or less: on these the
# first-stage metrics (computed on its full ranking) equal those of its top 20.
REPORT_METRICS = ("ndcg_cut_5", "ndcg_cut_10", "ndcg_cut_15", "ndcg_cut_20", "success_1", "success_5",
                  "success_10", "count_relevant_top5")
RULE = ("family = table x configuration x query column x query set, scored by the mean nDCG@5 of its T, TD "
        "and TDN runs; U5 runs only; in-sample (opt_all) query text excluded; picks: best PLAIN plain-query "
        "family; best FLAUG, FLWEB (FW) and FLEV family with the plain query and with a query expansion")


# ---------------------------------------------------------------- the runs
def query_set_of(name, info):
    """hw, opt_cv, opt_all, web or handbook for a run with a query expansion. Looks at info.json's query_set,
    then the run name's query-text segment (run_names: --G-P -> QCV), then the last folder of info.json's
    query_root; hw if none says (the early PLAIN and FLAUG runs, whose info.json predates query_set). Not
    llm_root: that is the folder side's set. Check what it finds with --list."""
    if info.get("query_set") in QUERY_SET_TAGS.values():
        return info["query_set"]
    if nine_part(name):
        return QUERY_SET_TAGS[decode_llm(*nine_part(name).split(".")[-3:])[2]]
    if info.get("query_root"):
        last = os.path.basename(os.path.normpath(info["query_root"]))
        if last in QUERY_SET_TAGS:
            return QUERY_SET_TAGS[last]
    return "hw"


def run_keys(folder):
    """The metric files a finished run has: Random<seed> for each of info.json's seeds, else AllFolderLabel."""
    seeds = load_json(os.path.join(folder, "info.json"), {}).get("seeds")
    return [f"Random{s}" for s in seeds] if seeds else ["AllFolderLabel"]


def finished(folder):
    """Every seed of the run has its metrics. The aggregate files are no marker: a seed-independent run gets
    all_documents_model_overall_stats.json, not model_overall_stats.json."""
    return all(os.path.isfile(os.path.join(folder, k + METRICS_SUFFIX)) for k in run_keys(folder))


def discover():
    """{(table, config, column, query set): {qt: run}} for every U5 run folder with an info.json."""
    families = {}
    for path in sorted(glob.glob(os.path.join(RUNS_ROOT, "U5.*", "info.json"))):
        folder = os.path.dirname(path)
        name, info = os.path.basename(folder), load_json(path, {})
        table = str(info.get("table", "")).upper()
        table = TABLE_ALIASES.get(table, table)
        qt, config, column = info.get("query_type"), info.get("config"), info.get("column")
        if qt not in QTS or not (table and config and column):
            continue
        key = (table, config, column, None if column in PLAIN_COLUMNS else query_set_of(name, info))
        runs = families.setdefault(key, {})
        if qt in runs:
            raise SystemExit(f"{runs[qt]['name']} and {name} map to the same family {key}: "
                             "adjust query_set_of() so the two query sets are told apart")
        runs[qt] = {"name": name, "folder": folder, "done": finished(folder)}
    return families


def metric_files(folder):
    return sorted(glob.glob(os.path.join(folder, "*" + METRICS_SUFFIX)))


def key_of(path):
    """Random<seed> or AllFolderLabel, from a metrics file's path."""
    return os.path.basename(path)[:-len(METRICS_SUFFIX)]


def run_score(folder, metric="ndcg_cut_5", seeds=None):
    """The run's cell in build_luna_tables: mean over topics of the per-topic mean over seeds (a topic
    missing from a seed's file scores 0); seeds: only these (topic_means)."""
    values, _ = topic_means(folder, metric, seeds)
    return float(np.mean(list(values.values()))) if values else None


def label_of(table, config, column, query_set):
    return f"{table} {config} {column}" + (f" ({query_set})" if query_set else "")


def scored_families():
    out = []
    for (table, config, column, query_set), runs in discover().items():
        unfinished = [q for q in QTS if not (q in runs and runs[q]["done"])]
        complete = not unfinished
        out.append({"table": table, "config": config, "column": column, "query_set": query_set,
                    "label": label_of(table, config, column, query_set), "complete": complete,
                    "unfinished": unfinished,
                    "runs": {q: runs[q]["name"] for q in QTS if q in runs},
                    "score": round(float(np.mean([run_score(runs[q]["folder"]) for q in QTS])), 4)
                    if complete else None})
    return out


def kind_of(family):
    return "plain" if family["column"] in PLAIN_COLUMNS else "expanded"


def shows_documents(config):
    return config.startswith(DOC_CONFIGS)


# ---------------------------------------------------------------- selection
def list_families():
    families = scored_families()
    for table in dict.fromkeys(f["table"] for f in sorted(families, key=lambda f: f["table"])):
        rows = sorted((f for f in families if f["table"] == table),
                      key=lambda f: (f["score"] is None, -(f["score"] or 0), f["label"]))
        print(f"\n{table}: {len(rows)} families, {sum(f['complete'] for f in rows)} complete")
        for f in rows:
            score = f"{f['score']:.4f}" if f["complete"] else f"unfinished: {' '.join(f['unfinished'])}"
            note = "  in-sample, never picked" if f["query_set"] in IN_SAMPLE else ""
            print(f"  {score:<22} {f['config']:<16} {f['column']:<7} {f['query_set'] or '-':<8}{note}")


def select(allow_incomplete):
    if os.path.exists(PICKS_PATH):
        raise SystemExit(f"Already selected: {PICKS_PATH}. The rule is applied once.")
    families = scored_families()
    picks, empty, waiting = [], [], []
    for number, table, kind in PICKS:
        here = [f for f in families if f["table"] == table and kind_of(f) == kind
                and f["query_set"] not in IN_SAMPLE]
        waiting += [f["label"] for f in here if not f["complete"]]
        pool = sorted((f for f in here if f["complete"]), key=lambda f: (-f["score"], f["label"]))
        if not pool:
            empty.append(f"{number} {table} {kind}")
            continue
        best = pool[0]
        picks.append({"pick": number, "kind": kind, **best, "documents": shows_documents(best["config"]),
                      "runners_up": [(f["label"], f["score"]) for f in pool[1:4]]})
    if empty or waiting:
        print(f"no finished family for: {empty or 'none'}; unfinished families: {len(waiting)}, e.g. {waiting[:5]}")
        if not allow_incomplete:
            raise SystemExit("Finish them first, or pass --allow-incomplete for families you decided not to run.")
    save_json(PICKS_PATH, {"rule": RULE, "decided_at": datetime.now().isoformat(timespec="seconds"),
                           "picks": picks, "no_family": empty, "unfinished": waiting})
    for p in picks:
        print(f"pick {p['pick']}: {p['label']}  mean nDCG@5 {p['score']}  "
              f"({'with' if p['documents'] else 'no'} documents)")


def plan_stage(number):
    """A PLAN_STAGES entry as a pick: its runs are the fixes directory's, by running_experiments' names."""
    table, config, column, query_set, fixes = PLAN_STAGES[number]
    runs = {qt: run_name("U5", tag, config, table, column, NAME_CODE[query_set])
            for qt, tag in zip(QTS, ("T--", "TD-", "TDN"))}
    root = os.path.join(FIX_ROOT, fixes)
    missing = [r for r in runs.values() if not finished(os.path.join(root, r))]
    if missing:
        raise SystemExit(f"plan stage {number}: {missing} not finished in {root}")
    return {"pick": number, "kind": "plain" if column in PLAIN_COLUMNS else "expanded", "table": table,
            "config": config, "column": column, "query_set": None if column in PLAIN_COLUMNS else query_set,
            "label": f"{label_of(table, config, column, query_set)}, {fixes} fix", "fixes": fixes,
            "runs": runs, "documents": shows_documents(config),
            "score": round(float(np.mean([run_score(os.path.join(root, r)) for r in runs.values()])), 4)}


def load_picks(wanted=None):
    """The rule's picks, then the plan stages; wanted: only these numbers (a plan stage only when named or when
    wanted is None and its runs are finished)."""
    decision = load_json(PICKS_PATH, None)
    if decision is None:
        raise SystemExit("Run --select first")
    picks = [p for p in decision["picks"] if not wanted or p["pick"] in wanted]
    for p in picks:  # picks made before the runs were renamed (twice) name them the old way
        p["runs"] = {qt: folder_name(nine_part(r) or old_to_new(r)) for qt, r in p["runs"].items()}
    return picks + [plan_stage(n) for n in PLAN_STAGES if not wanted or n in wanted]


def root_of(pick):
    """(directory of the first-stage runs, subfolder of the reranked runs and their cache)."""
    fixes = pick.get("fixes")
    return (os.path.join(FIX_ROOT, fixes), fixes) if fixes else (RUNS_ROOT, "")


def pick_name(pick):
    fixes = f", {pick['fixes']} fix" if pick.get("fixes") else ""
    return f"{pick['pick']} {pick['table']} {'plain query' if pick['kind'] == 'plain' else 'expansion'}{fixes}"


# ---------------------------------------------------------------- first stages
def read_ranking(path):
    """{topic: [folder, ...]} from a run file written by Evaluator.save_run_file."""
    ranked = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            if parts[1] == "Q0":                       # the TREC layout, in case a file has it
                parts = parts[:1] + parts[2:]
            ranked.setdefault(parts[0], []).append((int(parts[2]), parts[1]))
    return {t: [folder for _, folder in sorted(v)] for t, v in ranked.items()}


def first_stage(name, root=RUNS_ROOT):
    """{Random<seed> or AllFolderLabel: ranking} for every seed the first-stage run was evaluated on."""
    folder = os.path.join(root, name)
    out = {}
    for path in metric_files(folder):
        key = key_of(path)
        tsv = os.path.join(folder, "runs", f"{key}.tsv")
        if not os.path.isfile(tsv):
            raise SystemExit(f"{tsv} is missing: rerun {name} with running_experiments.py, which keeps the top 20")
        out[key] = read_ranking(tsv)
    return out


def seed_of(key):
    m = re.fullmatch(r"Random(\d+)", key)
    return int(m.group(1)) if m else None


def read_qrels():
    """{topic: relevant folders} (relevance > 0)."""
    qrels = {}
    with open(QRELS_PATH, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4 and int(parts[3]) > 0:
                qrels.setdefault(parts[0], set()).add(parts[2])
    return qrels


def recall_at(stages, qrels, k=DEPTH):
    """Share of each topic's relevant folders in the top k, mean over seeds and topics: the most any
    reordering of the top k can reach."""
    return float(np.mean([len(set(r.get(t, [])[:k]) & rel) / len(rel)
                          for r in stages.values() for t, rel in qrels.items()]))


# ---------------------------------------------------------------- reranking
def sampled_documents(helper, seed):
    """{folder: 'title - summary' of each of its documents in this seed's sample}: the sample the first stage
    searched, in the text FLEV's evidence uses (generate_folder_grounded.doc_text)."""
    ecf = load_sample(seed)  # the pinned U5 draw the first stage searched
    docs = {}
    for doc in ecf["ExperimentSets"][0]["TrainingDocuments"]:
        item = helper.items[doc[-10:-4]]
        text = " - ".join(p for p in (normalize_field(item.get("title")), normalize_field(item.get("summary"))) if p)
        if text:
            docs.setdefault(item["Sushi Folder"], []).append(text)
    return docs


def candidate(n, fid, folders, docs=None):
    f = build_folder_fields(folders.get(fid, {}))
    scope = " ".join((f["scope_note"] or "None").split()[:SCOPE_WORDS])
    text = f"[{n}] {f['folder_label'] or fid} | {f['parent_expanded_snc'] or 'None'} | {scope}"
    if docs is not None:                       # summaries contain ';', so each document is its own part
        shown = docs.get(fid, [])[:DOCS_PER_CANDIDATE]
        text += "".join(f" | document: {d}" for d in shown) if shown else " | documents: none"
    return text


class Context:
    """What every reranked run shares: the data loader and evaluator, catalogue, topics and qrels."""

    def __init__(self):
        # run_generator.py uses bare imports and a cwd-relative RGdistribution.xlsx, so import it from src/;
        # here rather than at the top, since only --run and --dry-run need it (it takes a few seconds).
        sys.path.insert(0, SRC_DIR)
        os.chdir(SRC_DIR)
        from run_generator import RunGenerator
        self.helper = RunGenerator()
        self.folders = load_folders()
        self.topics = {t["ID"]: t for t in load_topics()}
        self.qrels = read_qrels()
        self._docs = {}

    def sampled(self, seed):
        if seed not in self._docs:
            self._docs[seed] = sampled_documents(self.helper, seed)
        return self._docs[seed]

    def inputs(self, ranking, topics, qt, documents, seed):
        docs = self.sampled(seed) if documents else None
        missing = [t for t in topics if t not in self.topics]
        if missing:
            raise SystemExit(f"topics {missing[:3]} of the run are not in topics_output.txt")
        return [{"collection_context": CTX,
                 "information_need": build_query_text(self.topics[t], QUERY_TYPE_FIELDS[qt]),
                 "candidates": [candidate(n, fid, self.folders, docs)
                                for n, fid in enumerate(ranking[t][:DEPTH], 1)]} for t in topics]


def reranked_name(first, suffix):
    """The reranked run's name: the first stage's with the reranker's code at the end
    (U5.TD---.W.TOGS.s--2.gc -> U5.TD---.W.TOGS.s--2.gc.R); None for a reranker with no code (RRM)."""
    if suffix not in RERANK_CODE:
        return None
    parts = (nine_part(first) or "").split(".")
    if parts[-1] != RERANK_CODE[None]:
        raise SystemExit(f"{first}: not the name of a first stage (no reranker)")
    return folder_name(".".join(parts[:-1] + [RERANK_CODE[suffix]]))


def out_folder(first, suffix, sub=""):
    name = reranked_name(first, suffix)
    return None if name is None else os.path.join(OUT_ROOT, sub, name)


def cache_key(first, suffix, sub=""):
    """The answer cache's folder under CACHE_DIR."""
    return os.path.join(sub, reranked_name(first, suffix))


def cached_answers(out, keys=None):
    """The model's answers cached for a reranked run: every seed's, or only these keys'."""
    paths = sorted(glob.glob(os.path.join(CACHE_DIR, out, "*.json")))
    return [a for p in paths if keys is None or os.path.basename(p)[:-len(".json")] in keys
            for a in load_json(p, {}).values()]


def rerank_run(ctx, pick, qt, suffix, effort, lm, threads):
    first = pick["runs"][qt]
    root, sub = root_of(pick)
    out = cache_key(first, suffix, sub)
    folder = out_folder(first, suffix, sub)
    summary_path = os.path.join(folder, "rerank_summary.json")
    if os.path.isfile(summary_path):                              # written last
        log(f"skip (done): {out}")
        return
    stages = first_stage(first, root)
    documents = pick["documents"]
    signature = RerankFolders if documents else RerankFoldersByLabel
    module = refined(signature, ok_permutation)
    run_lm = lm if effort is None else lm.copy(reasoning_effort=effort)
    save_json(os.path.join(folder, "info.json"),
              {**load_json(os.path.join(root, first, "info.json"), {}), "first_stage": first,
               "reranker": suffix, "reasoning_effort": effort or "none", "depth": DEPTH,
               "documents_per_candidate": DOCS_PER_CANDIDATE if documents else 0,
               "document_text": "title - summary" if documents else None,
               "signature": signature.__name__, "pick": pick["pick"]})
    recall = recall_at(stages, ctx.qrels)
    log(f"{out}: {len(stages)} first-stage ranking(s), recall@{DEPTH} {recall:.3f}")
    for key, ranking in sorted(stages.items(), key=lambda kv: (seed_of(kv[0]) is None, seed_of(kv[0]) or 0)):
        metrics = os.path.join(folder, key + METRICS_SUFFIX)
        if os.path.isfile(metrics):
            continue
        seed = seed_of(key)
        if documents and seed is None:
            raise SystemExit(f"{first}: a seed-independent run cannot show its seed's documents")
        cache_path = os.path.join(CACHE_DIR, out, f"{key}.json")
        answers = load_json(cache_path, {})
        todo = [t for t in ranking if t not in answers]
        if todo:
            inputs = ctx.inputs(ranking, todo, qt, documents, seed)
            with dspy.context(lm=run_lm):
                results = run_batch(module, ok_permutation, inputs, num_threads=threads)
            for t, x, (pred, valid) in zip(todo, inputs, results):
                order, fixed = repair_permutation(getattr(pred, "ranking", None) if pred is not None else None,
                                                  len(x["candidates"]))
                tin, tout = usage_of(pred) if pred is not None else (None, None)
                answers[t] = {"order": order, "valid": valid, "repaired": fixed, "in": tin, "out": tout}
            save_json(cache_path, answers)
        final = [{"Id": t, "RankedList": [ranking[t][i - 1] for i in answers[t]["order"]] + ranking[t][DEPTH:]}
                 for t in ranking]
        tsv = os.path.join(folder, "runs", f"{key}.tsv")
        ctx.helper.evaluator.save_run_file(final, tsv, out)
        tmp = os.path.join(folder, f"_{key}.json.tmp")
        ctx.helper.evaluator.evaluate(tsv, tmp)
        os.replace(tmp, metrics)                                  # last: the seed's resume marker
        only = [seed] if seed is not None else []
        log(f"  {out} {key}: nDCG@5 {run_score(os.path.join(root, first), seeds=only):.4f} -> "
            f"{run_score(folder, seeds=only):.4f}, {sum(answers[t]['repaired'] for t in ranking)} repaired")
    seeded = any(seed_of(k) is not None for k in stages)
    with contextlib.redirect_stdout(io.StringIO()):
        ctx.helper.evaluator.generate_aggregated_metrics(folder, "random" if seeded else "all_folder_label")
    answers = cached_answers(out, set(stages))
    summary = {"first_stage": first, "reranker": suffix, "rankings": len(answers),
               "invalid": sum(not a["valid"] for a in answers), "repaired": sum(a["repaired"] for a in answers),
               "input_tokens": sum(a.get("in") or 0 for a in answers),
               "output_tokens": sum(a.get("out") or 0 for a in answers),
               "first_stage_recall20": round(recall, 4),
               "first_stage_ndcg5": round(run_score(os.path.join(root, first)), 4),
               "reranked_ndcg5": round(run_score(folder), 4)}
    save_json(summary_path, summary)                              # last: the run's resume marker
    log(f"{out}: nDCG@5 {summary['first_stage_ndcg5']} -> {summary['reranked_ndcg5']}; "
        f"{summary['repaired']}/{summary['rankings']} rankings repaired")


def run(wanted, rerankers, threads):
    picks = load_picks(wanted)
    ctx = Context()
    for suffix in rerankers:                              # every .RRN first: the cheap half
        for pick in picks:
            for qt in QTS:
                rerank_run(ctx, pick, qt, suffix, RERANKERS[suffix], dspy.settings.lm, threads)
    report("ndcg_cut_5")


# ---------------------------------------------------------------- dry run and status
def prompt_tokens(signature, x):
    messages = dspy.JSONAdapter().format(signature, demos=[], inputs=x)
    return sum(len(m["content"]) for m in messages) / 4          # about 4 characters per token


def dry_run(wanted, rerankers, reasoning_tokens):
    ctx = Context()
    total = {s: [0, 0.0, 0.0] for s in rerankers}                # calls, input tokens, output tokens
    for pick in load_picks(wanted):
        signature = RerankFolders if pick["documents"] else RerankFoldersByLabel
        calls = {s: 0 for s in rerankers}
        samples = []
        root, sub = root_of(pick)
        for qt in QTS:                                           # the information need grows from T to TDN
            stages = first_stage(pick["runs"][qt], root)
            key, ranking = next(iter(stages.items()))
            sample = float(np.mean([prompt_tokens(signature, x) for x in
                                    ctx.inputs(ranking, list(ranking)[:5], qt, pick["documents"], seed_of(key))]))
            samples.append(sample)
            for s in rerankers:
                out = cache_key(pick["runs"][qt], s, sub)
                todo = sum(t not in load_json(os.path.join(CACHE_DIR, out, f"{k}.json"), {})
                           for k, r in stages.items() for t in r)
                calls[s] += todo
                total[s][0] += todo
                total[s][1] += todo * sample
                total[s][2] += todo * (60 + (reasoning_tokens if RERANKERS[s] else 0))
        print(f"pick {pick['pick']} {pick['label']:<44} {'documents' if pick['documents'] else 'labels'}  "
              f"about {np.mean(samples):,.0f} input tokens per call  "
              + "  ".join(f"{s} {calls[s]:,} calls" for s in rerankers))
    grand = 0.0
    for s, (calls, tin, tout) in total.items():
        cost = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6
        grand += cost
        print(f"{s}: {calls:,} calls still to make, about ${cost:.2f}")
    assumed = f", assuming {reasoning_tokens} reasoning tokens per .RRM call" if "RRM" in rerankers else ""
    print(f"total: about ${grand:.2f} at standard prices{assumed}; --status shows the measured tokens once the "
          f"first runs finish")


def status(rerankers):
    picks = load_picks()
    spent_in = spent_out = 0
    for pick in picks:
        print(f"pick {pick['pick']}: {pick['label']}  ({pick['score']}, "
              f"{'labels + documents' if pick['documents'] else 'labels only'})")
        sub = root_of(pick)[1]
        for s in rerankers:
            for qt in QTS:
                out = cache_key(pick["runs"][qt], s, sub)
                summary = load_json(os.path.join(out_folder(pick["runs"][qt], s, sub), "rerank_summary.json"), None)
                answers = cached_answers(out)
                spent_in += sum(a.get("in") or 0 for a in answers)
                spent_out += sum(a.get("out") or 0 for a in answers)
                line = (f"{summary['first_stage_ndcg5']} -> {summary['reranked_ndcg5']}, "
                        f"{summary['repaired']} repaired, "
                        f"{summary['output_tokens'] / max(summary['rankings'], 1):,.0f} output tokens per call"
                        if summary else f"{len(answers)} rankings cached")
                print(f"  {'OK' if summary else '--'}  {s} {qt:<4} {line}")
    print(f"tokens so far: {spent_in:,} in, {spent_out:,} out: about "
          f"${(spent_in * PRICE_IN + spent_out * PRICE_OUT) / 1e6:.2f} at standard prices (cache hits excluded)")


# ---------------------------------------------------------------- report
def compare(after_dir, before_dir, metric):
    """Reranked against first stage on the seeds the reranked run has: None before its first seed, else
    {after, before (cells), seeds done, seeds in all, paired test (mean Δ, W, T, L, p)}."""
    keys = [key_of(p) for p in metric_files(after_dir)]
    if not keys:
        return None
    seeds = [seed_of(k) for k in keys if seed_of(k) is not None]
    after, _ = topic_means(after_dir, metric)
    before, _ = topic_means(before_dir, metric, seeds)
    return {"after": float(np.mean(list(after.values()))), "before": float(np.mean(list(before.values()))),
            "done": len(keys), "of": len(run_keys(before_dir)), "keys": set(keys), "test": paired(after, before)}


def compare_rerankers(row, metric):
    """.RRM against .RRN on the seeds both have, or None."""
    if not (row["RRN"] and row["RRM"]):
        return None
    dirs = {s: out_folder(row["first"], s, row["sub"]) for s in ("RRN", "RRM")}
    common = row["RRN"]["keys"] & row["RRM"]["keys"]
    seeds = [seed_of(k) for k in common if seed_of(k) is not None]
    rrn, _ = topic_means(dirs["RRN"], metric, seeds)
    rrm, _ = topic_means(dirs["RRM"], metric, seeds)
    return paired(rrm, rrn) if rrn and rrm else None


def cell(x, signed=False):
    return "—" if x is None else f"{x:+.4f}" if signed else f"{x:.4f}"


def test_cells(test, p):
    """Δ, W/T/L and p (Holm-corrected) of a paired test."""
    if not test:
        return ["—", "—", "—"]
    d, w, t, l, _ = test
    return [cell(d, True), f"{w}/{t}/{l}", f"{p:.3f}{' *' if p < ALPHA else ''}"]


def md_table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def report(metric):
    """Before and after for every reranked run -> runs_not_covered/all_runs_luna_rerank/rerank_results[_<metric>].md."""
    decision = load_json(PICKS_PATH, None)
    if decision is None:
        raise SystemExit("Run --select first")
    qrels = read_qrels()
    picks = load_picks()
    rows = []
    for pick in picks:
        root, sub = root_of(pick)
        for qt in QTS:
            first = pick["runs"][qt]
            before_dir = os.path.join(root, first)
            row = {"pick": pick, "qt": qt, "first": first, "sub": sub,
                   "recall": recall_at(first_stage(first, root), qrels), "before": run_score(before_dir, metric)}
            for s in RERANKERS:
                after_dir = out_folder(first, s, sub)
                row[s] = compare(after_dir, before_dir, metric) if after_dir else None
                answers = cached_answers(cache_key(first, s, sub), row[s]["keys"]) if row[s] else []
                row[s + "_answers"] = answers
            row["RRM_vs_RRN"] = compare_rerankers(row, metric)
            rows.append(row)
    for key in (*RERANKERS, "RRM_vs_RRN"):          # Holm over the runs of each reranker, and over the pairs
        tested = [r for r in rows if r[key]]
        tests = [r[key]["test"] if key in RERANKERS else r[key] for r in tested]
        for r, p in zip(tested, holm([t[4] for t in tests])):
            r[key + "_holm"] = p

    shown = [s for s in RERANKERS if any(r[s] for r in rows)] or ["RRN"]   # .RRM only once it has run

    def after_cell(r, s):
        c = r[s]
        if not c:
            return "—"
        return cell(c["after"]) + ("" if c["done"] == c["of"] else f" ({c['done']}/{c['of']} seeds)")

    lines = [f"# LLM reranking of the top {DEPTH} (Step 10): before and after, {metric}", "",
             f"Seven first stages picked by the rule of {decision['decided_at']}: {decision['rule']}. "
             + "".join(f"Plan stage {p['pick']} (dissertation_plan.md §4): {p['label']}. " for p in picks
                       if p["pick"] in PLAN_STAGES)
             + f"Each seed's top {DEPTH} is reordered by the model with one hand-written prompt: "
             + ", ".join(f"**.{s}** {RERANKER_TEXT[s]}" for s in shown) + ".", "",
             f"**Before** = the first-stage run, **after** = the reranked run. Per topic: mean over seeds (45 "
             f"pairs); a cell is the mean of the 45, as in build_luna_tables. Before is over every seed of the "
             f"first stage; Δ, W/T/L and p compare after with before on the seeds the reranked run has (a "
             f"partial run says how many). Δ = after − before; W/T/L = topics where after is higher / equal / "
             f"lower; p = Wilcoxon signed-rank, Holm over the runs of each reranker; * = p < {ALPHA}. "
             f"R@{DEPTH} = recall of the first stage's top {DEPTH} (mean over seeds and topics): reranking "
             f"only reorders it.", ""]

    lines += ["## Summary", ""]
    summary_rows = []
    for s in shown:
        done = [r for r in rows if r[s]]
        answers = [a for r in done for a in r[s + "_answers"]]
        if not done:
            summary_rows.append([f".{s} ({RERANKER_TEXT[s]})", f"0/{len(rows)}"] + ["—"] * 7)
            continue
        tests = [r[s]["test"] for r in done]
        out_tokens = sum(a.get("out") or 0 for a in answers)
        summary_rows.append([
            f".{s} ({RERANKER_TEXT[s]})", f"{len(done)}/{len(rows)}",
            cell(float(np.mean([r[s]["before"] for r in done]))), cell(float(np.mean([r[s]["after"] for r in done]))),
            cell(float(np.mean([t[0] for t in tests])), True), sum(t[0] > 0 for t in tests),
            sum(r[s + "_holm"] < ALPHA and r[s]["test"][0] > 0 for r in done),
            sum(r[s + "_holm"] < ALPHA and r[s]["test"][0] < 0 for r in done),
            f"{sum(a['repaired'] for a in answers)}/{len(answers)} "
            f"({100 * sum(a['repaired'] for a in answers) / max(len(answers), 1):.1f}%)"
            + f"; {out_tokens / max(len(answers), 1):,.0f}"])
    lines += md_table(["reranker", "runs", "before", "after", "mean Δ", "up", "sig. wins", "sig. losses",
                       "repaired; output tokens / ranking"], summary_rows)

    lines += ["## Per pick (mean over T, TD and TDN)", "",
              "Before: every seed of the first stage. After: the reranked runs' cells, once all three are in "
              "(partial runs included).", ""]
    pick_rows = []
    for pick in picks:
        mine = [r for r in rows if r["pick"] is pick]
        cells = [pick_name(pick), f"`{pick['config']}` {pick['column']}" + (f" ({pick['query_set']})"
                                                                            if pick["query_set"] else ""),
                 "labels + documents" if pick["documents"] else "labels",
                 cell(float(np.mean([r["before"] for r in mine])))]
        for s in shown:
            if all(r[s] for r in mine):
                after = float(np.mean([r[s]["after"] for r in mine]))
                cells += [cell(after), cell(float(np.mean([r[s]["test"][0] for r in mine])), True)]
            else:
                cells += ["—", "—"]
        pick_rows.append(cells)
    lines += md_table(["pick", "first stage", "candidates", "before"] + [h for s in shown for h in (f".{s}", "Δ")],
                      pick_rows)

    lines += ["## Before and after, per run", ""]
    run_rows = []
    for r in rows:
        run_rows.append([pick_name(r["pick"]), r["qt"], f"`{r['first']}`", f"{r['recall']:.3f}", cell(r["before"])]
                        + [c for s in shown for c in (after_cell(r, s),
                                                      *test_cells(r[s] and r[s]["test"], r.get(s + "_holm")))])
    lines += md_table(["pick", "Q", "first stage run", f"R@{DEPTH}", "before"]
                      + [h for s in shown for h in (f".{s}", "Δ", "W/T/L", "p")], run_rows)

    if len(shown) == len(RERANKERS):
        lines += ["## Reasoning: .RRM against .RRN", "",
                  f"Δ = .RRM − .RRN on the seeds both have; W/T/L = topics where .RRM is higher / equal / lower; "
                  f"p = Wilcoxon, Holm over these runs; * = p < {ALPHA}.", ""]
        lines += md_table(["pick", "Q", ".RRN", ".RRM", "Δ", "W/T/L", "p"],
                          [[pick_name(r["pick"]), r["qt"], after_cell(r, "RRN"), after_cell(r, "RRM"),
                            *test_cells(r["RRM_vs_RRN"], r.get("RRM_vs_RRN_holm"))] for r in rows if r["RRM_vs_RRN"]]
                          or [["—"] * 7])

    lines += ["## Rankings and tokens", "",
              "Repaired: the answer was not a permutation of the candidates after Refine's 3 attempts, and was "
              "completed in first-stage order (signatures.repair_permutation); the target is under 1%. Output "
              "tokens include any reasoning: with reasoning off (.RRN) they are about the length of the ranking "
              "itself, well under 100.", ""]
    token_rows, spent_in, spent_out = [], 0, 0
    for r in rows:
        for s in shown:
            answers = r[s + "_answers"]
            if not answers:
                continue
            tin, tout = (sum(a.get(k) or 0 for a in answers) for k in ("in", "out"))
            spent_in, spent_out = spent_in + tin, spent_out + tout
            token_rows.append([f"`{os.path.join(r['sub'], r['first'])}.{s}`", f"{r[s]['done']}/{r[s]['of']}", len(answers),
                               sum(a["repaired"] for a in answers), f"{tin:,}", f"{tout:,}",
                               f"{tout / len(answers):,.0f}"])
    lines += md_table(["reranked run", "seeds", "rankings", "repaired", "input tokens", "output tokens",
                       "output / ranking"], token_rows or [["—"] * 7])
    lines += [f"Tokens: {spent_in:,} in, {spent_out:,} out: about "
              f"${(spent_in * PRICE_IN + spent_out * PRICE_OUT) / 1e6:.2f} at standard prices "
              f"(${PRICE_IN:.2f} / ${PRICE_OUT:.2f} per million; DSPy cache hits not counted).", ""]

    path = os.path.join(OUT_ROOT, "rerank_results" + ("" if metric == "ndcg_cut_5" else f"_{metric}") + ".md")
    os.makedirs(OUT_ROOT, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(md_table(["reranker", "runs", "before", "after", "mean Δ", "up", "sig. wins", "sig. losses",
                           "repaired; output tokens / ranking"], summary_rows)))
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--allow-incomplete", action="store_true", help="select although some families are missing")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--metric", default="ndcg_cut_5", choices=REPORT_METRICS, help="for --report")
    ap.add_argument("--picks", nargs="+", type=int, default=None, choices=[*range(1, 8), *PLAN_STAGES],
                    help="only these pick numbers (1-7: the rule's; 8: the plan's stage 3)")
    ap.add_argument("--rerankers", nargs="+", default=["RRN"], choices=list(RERANKERS),
                    help="RRN = reasoning off (the default); RRM = reasoning medium, only when named")
    ap.add_argument("--reasoning-tokens", type=int, default=800, help="assumed per .RRM call, for --dry-run")
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()
    unnamed = [s for s in args.rerankers if s not in RERANK_CODE]
    if unnamed and (args.dry_run or args.run or args.status):
        ap.error(f"{' '.join(unnamed)} has no run-name code (src/run_names.py RERANK_CODE): add one first")
    if not any((args.list, args.select, args.dry_run, args.run, args.status, args.report)):
        ap.print_help()
    if args.list:
        list_families()
    if args.select:
        select(args.allow_incomplete)
    if args.dry_run:
        dry_run(args.picks, args.rerankers, args.reasoning_tokens)
    if args.run:
        run(args.picks, args.rerankers, args.threads)
    if args.status:
        status(args.rerankers)
    if args.report:
        report(args.metric)


if __name__ == "__main__":
    main()
