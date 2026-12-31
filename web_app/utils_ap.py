"""
AP@20 and AP^u per topic: the per-topic values of MAP@20 and MAP^u.

Shared by the web app (through the seed_ap20.json summaries that build_seed_summaries.py writes) and by
paper_analysis/umap_metric.py, so the viewer and the paper compute the same numbers. No Streamlit here.

  AP@20  average precision of the 20 folders saved per topic (runs/*.tsv), binary relevance (qrel grade > 0),
         denominator = all relevant folders of the topic. Reproduces pytrec_eval `map` on the saved files.
  AP^u   AP over the topic's *unseen* relevant folders: relevant folders with no document in the run's sample
         (U5 -> ECF_UNIFORM seed s, K5 -> ECF_UNEVEN seed s). The seen relevant folders are deleted from the
         ranking; every other folder keeps its place (a seen non-relevant folder is a miss). Undefined (None)
         when the sample holds a document of every relevant folder of the topic.

Which runs have AP^u: all of them, except the legacy A- runs (every document sampled: nothing is unseen). A folder
label search with a sample-free text (f, g, w) has one ranking, scored against each seed's seen/unseen split. has_umap and
parse_name are for the runs of all_runs_luna_untuned/ (paper_analysis/umap_metric.py), with their former names.

The legacy runs (all_runs/) saved no rankings: src/legacy_ap20.py writes their seed_ap20.json.
"""

import collections
import glob
import json
import os
import sys
from typing import Dict, List, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if os.path.join(PROJECT_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
import run_names as rn  # noqa: E402

QRELS = os.path.join(PROJECT_ROOT, "qrels", "formal-folder-qrel.txt")
ECF_DIR = os.path.join(PROJECT_ROOT, "ecf", "random_generated")
SAMPLE_FILE = {"U5": "ECF_UNIFORM_Random_Seed_{}.json", "K5": "ECF_UNEVEN_Random_Seed_{}.json"}
SAMPLE_TEXTS = {"gv", "go", "iv"}                 # ALLFL folder texts written from each seed's sample
QRELS_TOPICS = [f"T18Eval-{i:05d}" for i in range(1, 46)]
TOPIC_KEYS = [f"T{i}" for i in range(1, 46)]      # utils_runs.TOPIC_KEYS (same order as QRELS_TOPICS)

AP_SUMMARY = "seed_ap20.json"
SINGLE = "AllFolderLabel"                          # seed key of a run with one ranking for every sample


# ── metric ───────────────────────────────────────────────────────────────────
def ap(ranking: List[str], rel: set) -> Optional[float]:
    """Average precision of an ordered folder list against a set of relevant folders (pytrec_eval's `map`)."""
    if not rel:
        return None
    hits, total = 0, 0.0
    for i, f in enumerate(ranking, 1):
        if f in rel:
            hits += 1
            total += hits / i
    return total / len(rel)


def uap(ranking: List[str], rel: set, seen: set) -> Optional[float]:
    """AP over the unseen relevant folders, with the seen relevant ones deleted from the ranking.
    None when the topic has no unseen relevant folder in this sample."""
    unseen = rel - seen
    if not unseen:
        return None
    drop = rel & seen
    return ap([f for f in ranking if f not in drop], unseen)


def has_umap(cfg: str, folder: str) -> bool:
    """Whether the run's rankings depend on the sample.
    cfg = the config of parse_name (e.g. "W.TOFS.s---2.c", "-.----.-.e"), folder = its folder text."""
    return not cfg.startswith("-.") or folder in SAMPLE_TEXTS


def parse_name(name: str):
    """(sampling, query type, config, folder text, query text) of a run of all_runs_luna_untuned/, else None: the parts of
    its nine-segment key (run_names.nine_part)."""
    p = (rn.nine_part(name) or "").split(".")
    if p[0] not in SAMPLE_FILE:
        return None
    return p[0], p[1], ".".join(p[2:6]), p[6], p[7]


def sampling_of(name: str) -> Optional[str]:
    """'U5' or 'K5': the sampling of an LLM run, with a current or a former name; None for any other run."""
    current = rn.parse_run(name)
    sampling = current["sample"] if current else (parse_name(name) or [None])[0]
    return sampling if sampling in SAMPLE_FILE else None


# ── inputs ───────────────────────────────────────────────────────────────────
def load_qrels(path: str = QRELS) -> Dict[str, set]:
    """{qrels topic id: set of relevant folders (grade > 0)}."""
    rel = collections.defaultdict(set)
    with open(path) as fh:
        for line in fh:
            t, _, f, r = line.split()
            if int(r) > 0:
                rel[t].add(f)
    return rel


def load_seen(sampling: str, seed: int) -> set:
    """Folders holding at least one document of the seed's sample."""
    with open(os.path.join(ECF_DIR, SAMPLE_FILE[sampling].format(seed))) as fh:
        return {d.split("/")[1] for d in json.load(fh)["ExperimentSets"][0]["TrainingDocuments"]}


def read_run(tsv: str) -> Dict[str, List[str]]:
    """{topic: folders ordered as trec_eval orders them: score descending, then docno descending}."""
    rows = collections.defaultdict(list)
    with open(tsv) as fh:
        for line in fh:
            t, f, _, s, *_ = line.rstrip("\n").split("\t")
            rows[t].append((float(s), f))
    return {t: [f for _, f in sorted(r, reverse=True)] for t, r in rows.items()}


def run_seeds(path: str) -> List[int]:
    """Seeds of the run's per-seed rankings (runs/Random<seed>.tsv), sorted."""
    return sorted(int(os.path.basename(f)[6:-4]) for f in glob.glob(os.path.join(path, "runs", "Random*.tsv")))


def sample_seeds(sampling: str) -> List[int]:
    """Every seed with a sample file for this sampling (the 30 experiment seeds)."""
    pre, _ = SAMPLE_FILE[sampling].split("{}")
    return sorted(int(os.path.basename(f)[len(pre):-5]) for f in glob.glob(os.path.join(ECF_DIR, pre + "*.json")))


# ── per-run summary ──────────────────────────────────────────────────────────
class SeenCache(dict):
    def get_seen(self, sampling: str, seed: int) -> set:
        if (sampling, seed) not in self:
            self[(sampling, seed)] = load_seen(sampling, seed)
        return self[(sampling, seed)]


def run_summary(path: str, name: str, rel: Dict[str, set], seen: SeenCache) -> Optional[Dict]:
    """The seed_ap20.json content of one run, or None when the run has no saved rankings or is not an LLM run.

    {"metric": "ap@20, ap^u@20", "topics": ["T1", ..., "T45"], "has_uap": bool,
     "seeds": {"Random42": {"ap": [45 values], "uap": [45 values or null]}, ...}}

    A run with one ranking for every sample (runs/AllFolderLabel.tsv) has its AP once, under the seed key
    "AllFolderLabel" ({"ap": ...}), and its AP^u once per sample seed ({"uap": ...}), since the split depends on it.
    """
    sampling = sampling_of(name)
    if sampling is None:
        return None
    seeds = run_seeds(path)
    single = os.path.join(path, "runs", f"{SINGLE}.tsv")
    if seeds:
        rankings = {f"Random{s}": (s, read_run(os.path.join(path, "runs", f"Random{s}.tsv"))) for s in seeds}
    elif os.path.exists(single):
        run = read_run(single)
        rankings = {f"Random{s}": (s, run) for s in sample_seeds(sampling)}
    else:
        return None
    out = {}
    for key, (s, run) in rankings.items():
        aps = {"ap": [ap(run.get(t, []), rel[t]) for t in QRELS_TOPICS]}
        if not seeds:
            out.setdefault(SINGLE, aps)
            aps = {}
        sn = seen.get_seen(sampling, s)
        out[key] = {**aps, "uap": [uap(run.get(t, []), rel[t], sn) for t in QRELS_TOPICS]}
    return {"metric": "ap@20, ap^u@20", "topics": TOPIC_KEYS, "has_uap": True, "seeds": out}


def read_summary(path: str) -> Optional[Dict]:
    try:
        with open(os.path.join(path, AP_SUMMARY), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
