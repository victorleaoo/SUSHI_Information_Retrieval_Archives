"""Per-topic run values and the paired test over topics, shared by the comparison scripts and rerank.py.

A run's value for a topic is its mean over the run's seed files; a topic missing from a seed's file (an empty
ranking) scores 0 there. Two runs are compared over the topics both have with a Wilcoxon signed-rank test, and
a family of tests is Holm-corrected.
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np
import scipy.stats as st

from src.dspy_experiments.common import load_topics

TOPIC_IDS = [t["ID"] for t in load_topics()]
ALPHA = 0.05
EPS = 1e-12


def topic_means(run_dir, metric, seeds=None):
    """({topic: mean over the run's seeds}, number of seed files), or (None, 0) if no metrics yet.
    seeds: only these seeds' files (a seed-independent run is always its one file)."""
    paths = (glob.glob(os.path.join(run_dir, "Random*_TopicsFolderMetrics.json"))
             + glob.glob(os.path.join(run_dir, "AllFolderLabel_TopicsFolderMetrics.json")))
    if seeds is not None:
        keep = {f"Random{s}_TopicsFolderMetrics.json" for s in seeds} | {"AllFolderLabel_TopicsFolderMetrics.json"}
        paths = [p for p in paths if os.path.basename(p) in keep]
    if not paths:
        return None, 0
    values = defaultdict(list)
    for path in paths:
        with open(path, encoding="utf-8") as f:
            topics = json.load(f)
        for tid in TOPIC_IDS:  # a topic with an empty ranking is not in the file: it scores 0
            values[tid].append(topics.get(tid, {}).get(metric, 0.0))
    return {t: float(np.mean(v)) for t, v in values.items()}, len(paths)


def paired(x, y):
    """x - y over the topics both have: (mean difference, wins, ties, losses, Wilcoxon p)."""
    d = np.array([x[t] - y[t] for t in sorted(set(x) & set(y))])
    wins, losses = int((d > EPS).sum()), int((d < -EPS).sum())
    p = float(st.wilcoxon(d).pvalue) if wins + losses else 1.0
    return float(d.mean()), wins, len(d) - wins - losses, losses, p


def holm(pvalues):
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(sorted(range(len(pvalues)), key=lambda i: pvalues[i])):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted
