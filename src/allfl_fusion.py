"""
allfl_fusion.py
---------------
Equal-weight fusion of ALLFL rankers (reports/allfl_fusion_runs.md).

An ALLFL ranker orders every folder by its label text alone. The codes below name a fusion of several of them in the
runner's configs (`-.----.-.x1`, `W.TOFS.s---2.x1`); the run folders drop the `1` (`….fx`, src/run_names.py).
The n1 runs were left out (runs_not_covered/), worse than Embeddings alone:

    x1  BM25 + ColBERT        y1  BM25 + Embeddings
    z1  BM25 + ColBERT + Embeddings        n1  ColBERT + Embeddings (the two neural rankers)

The `1` says that every list weighs 1.0. The legacy x / y / z (all_runs/) weigh BM25 1.0, the other two 0.65.

Score of a folder: the sum of 1 / rank over the rankers that return it (reciprocal rank fusion with k = 0, as
everywhere else in this project). Equal weights make ties common: ranks (1, 2) and (2, 1) score the same. A tie goes
to the folder that Embeddings ranks higher, then BM25, then ColBERT, skipping rankers outside the fusion; a folder
that a ranker does not return is last for that ranker.
"""

ALLFL_FUSIONS = {"x1": "bc", "y1": "be", "z1": "bce", "n1": "ce"}  # code -> its ALLFL rankers
TIE_ORDER = "ebc"


def allfl_components(key):
    """The single rankers behind an ALLFL code: 'x1' -> 'bc', 'b' -> 'b'."""
    return ALLFL_FUSIONS.get(key, key)


def fuse_allfl(lists):
    """lists: {'b' | 'c' | 'e': folders, best first} -> the fused folder list."""
    ranks = {key: {folder: r for r, folder in enumerate(ranked, 1)} for key, ranked in lists.items()}
    scores = {}
    for by_folder in ranks.values():
        for folder, r in by_folder.items():
            scores[folder] = scores.get(folder, 0.0) + 1.0 / r
    order = [ranks[key] for key in TIE_ORDER if key in ranks]
    last = float("inf")
    # rounding: equal sums of three reciprocals can differ in the last bit, depending on the order of addition
    return sorted(scores, key=lambda f: (-round(scores[f], 12), *(by_folder.get(f, last) for by_folder in order)))
