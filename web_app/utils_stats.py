"""
Significance test between two runs: a paired, two-sided randomization (permutation) test over topics.

Why this test (Smucker, Allan & Carterette, CIKM 2007; Urbano, SIGIR 2026): it tests the statistic we report
(the difference in mean nDCG@5), it assumes neither normal scores nor that the topics are a random sample from a
population, and on IR data it agrees with the paired t-test. Wilcoxon is not used.

How it is computed:
  1. One value per topic and run (45 topics). A run that varies by seed gives each topic's nDCG@5 averaged over
     the seeds both runs share; a seed-independent run gives its single value. A topic missing from the
     evaluation output (nothing relevant retrieved) counts as 0, as in the official means.
  2. d_t = A_t - B_t for every topic; the statistic is the mean of d_t.
  3. Under the null hypothesis A and B are the same system, so the A/B labels of each topic are arbitrary.
     Flip the sign of each d_t at random, recompute the mean, 100,000 times (fixed random seed).
  4. Two-sided p = (flips with |mean| >= |observed mean| + 1) / (100,000 + 1). Significant when p < 0.05.

The seeds are reported only as a description ("A better in k of n seeds"), never as the unit of the test:
every seed holds the same 45 topics, so pairing by seed would ignore topic-to-topic variation.

No Streamlit calls here, so analysis scripts can import it too.
"""

from typing import Dict, List, Optional

import json
import os

import numpy as np

import utils_runs as ur

N_SHUFFLES = 100_000
RANDOM_SEED = 2026
ALPHA = 0.05
EQUAL_TOL = 0.0005          # |difference| below this counts as "equal" (topics and seeds)

TEST_NAME = "Randomization test (paired by topic, two-sided)"


# ──────────────────────────────────────────────────────────────────────────────
# Per-topic scores
# ──────────────────────────────────────────────────────────────────────────────
def _per_seed_scores(path: str) -> Dict[str, np.ndarray]:
    """{seed name: nDCG@5 for T1..T45, missing topics = 0} for a run that varies by seed; {} when the run is
    seed-independent."""
    vecs = {seed: np.nan_to_num(np.asarray(v, dtype=float), nan=0.0)
            for seed, v in ur.seed_topic_values(path).items()}
    first = next(iter(vecs.values()), None)
    if len(vecs) < 2 or all(np.array_equal(first, v) for v in vecs.values()):
        return {}                                   # seed-independent (same rule as utils_runs, from the same data)
    return vecs


def _single_scores(path: str) -> Optional[np.ndarray]:
    """nDCG@5 for T1..T45 of a seed-independent run, missing topics = 0."""
    vecs = ur.seed_topic_values(path)
    if vecs:
        return np.nan_to_num(np.asarray(next(iter(vecs.values())), dtype=float), nan=0.0)
    try:
        with open(os.path.join(path, "topics_values.json"), encoding="utf-8") as f:
            tv = json.load(f)
    except (OSError, ValueError):
        return None
    return np.array([float(np.mean(tv[t])) if tv.get(t) else 0.0 for t in ur.TOPIC_KEYS])


def _seed_order(name: str):
    digits = "".join(ch for ch in name if ch.isdigit())
    return (int(digits) if digits else 0, name)


def paired_scores(path_a: str, path_b: str) -> Dict:
    """Aligned per-seed score matrices (seeds x 45 topics) for runs A and B.

    Both runs vary by seed: the seeds they share. One run varies by seed: its seeds, with the other run's single
    value repeated. Neither varies: one row each, and seeds = [].
    """
    seeds_a, seeds_b = _per_seed_scores(path_a), _per_seed_scores(path_b)
    warning = None
    if seeds_a and seeds_b:
        shared = sorted(set(seeds_a) & set(seeds_b), key=_seed_order)
        if not shared:
            return {"error": "The two runs share no seed, so their topic averages are not over the same samples."}
        if len(shared) < max(len(seeds_a), len(seeds_b)):
            warning = (f"Averaged over the {len(shared)} seeds both runs share "
                       f"(A has {len(seeds_a)}, B has {len(seeds_b)}).")
        A = np.vstack([seeds_a[s] for s in shared])
        B = np.vstack([seeds_b[s] for s in shared])
    elif seeds_a or seeds_b:
        varying, fixed_path = (seeds_a, path_b) if seeds_a else (seeds_b, path_a)
        fixed = _single_scores(fixed_path)
        if fixed is None:
            return {"error": "topics_values.json of the seed-independent run is missing."}
        shared = sorted(varying, key=_seed_order)
        M = np.vstack([varying[s] for s in shared])
        F = np.tile(fixed, (len(shared), 1))
        A, B = (M, F) if seeds_a else (F, M)
    else:
        a, b = _single_scores(path_a), _single_scores(path_b)
        if a is None or b is None:
            return {"error": "topics_values.json is missing for a seed-independent run."}
        shared, A, B = [], a[None, :], b[None, :]
    return {"A": A, "B": B, "seeds": shared, "warning": warning,
            "seed_dependent_a": bool(seeds_a), "seed_dependent_b": bool(seeds_b)}


# ──────────────────────────────────────────────────────────────────────────────
# The test
# ──────────────────────────────────────────────────────────────────────────────
def randomization_p_value(diffs: np.ndarray, n_shuffles: int = N_SHUFFLES,
                          seed: int = RANDOM_SEED) -> Dict:
    """Two-sided paired randomization test of mean(diffs) = 0 by random sign flips."""
    d = np.asarray(diffs, dtype=float)
    observed = abs(d.mean())
    if np.all(np.abs(d) < 1e-12):
        return {"p_value": 1.0, "n_extreme": n_shuffles, "n_shuffles": n_shuffles}
    rng = np.random.default_rng(seed)
    n_extreme, done, batch = 0, 0, 10_000
    while done < n_shuffles:
        k = min(batch, n_shuffles - done)
        signs = rng.choice((-1.0, 1.0), size=(k, d.size))
        n_extreme += int((np.abs(signs @ d) / d.size >= observed - 1e-12).sum())
        done += k
    return {"p_value": (n_extreme + 1) / (n_shuffles + 1), "n_extreme": n_extreme, "n_shuffles": n_shuffles}


def format_p(p: float, n_extreme: int, n_shuffles: int = N_SHUFFLES) -> str:
    if n_extreme == 0:
        return f"< {1 / n_shuffles:.5f}"
    return f"{p:.4f}" if p >= 0.0001 else f"{p:.1e}"


def compare_runs(path_a: str, path_b: str) -> Dict:
    """Everything the Two-Experiment Viewer shows for the test. Differences are A - B."""
    paired = paired_scores(path_a, path_b)
    if "error" in paired:
        return paired
    A, B, seeds = paired["A"], paired["B"], paired["seeds"]

    topic_a, topic_b = A.mean(axis=0), B.mean(axis=0)
    d = topic_a - topic_b
    test = randomization_p_value(d)
    mean_a, mean_b = float(topic_a.mean()), float(topic_b.mean())
    diff = mean_a - mean_b
    significant = test["p_value"] < ALPHA
    if significant:
        verdict = "A is significantly better than B" if diff > 0 else "B is significantly better than A"
    else:
        verdict = "No significant difference"

    out = {
        "test": TEST_NAME,
        "verdict": verdict,
        "significant": significant,
        "p_value": test["p_value"],
        "p_text": format_p(test["p_value"], test["n_extreme"], test["n_shuffles"]),
        "n_shuffles": test["n_shuffles"],
        "n_topics": int(d.size),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff": diff,
        "rel_diff": (diff / mean_b) if mean_b > 0 else None,
        "topics_a_better": int((d > EQUAL_TOL).sum()),
        "topics_equal": int((np.abs(d) <= EQUAL_TOL).sum()),
        "topics_b_better": int((d < -EQUAL_TOL).sum()),
        "topic_diffs": d,
        "warning": paired["warning"],
        "n_seeds": len(seeds),
        "seeds_a_better": None,
        "seeds_b_better": None,
    }
    if seeds:
        s = A.mean(axis=1) - B.mean(axis=1)
        out["seeds_a_better"] = int((s > EQUAL_TOL).sum())
        out["seeds_b_better"] = int((s < -EQUAL_TOL).sum())
    return out
