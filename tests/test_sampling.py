"""The per-seed document sample every experiment depends on (reports/analysis/day2_findings.md §0).

DataLoader.create_random_ecf(seed, 'uniform', docs_per_box=5) is the "digitized documents" of a seed: the W runs
search it, the reranker shows it, and the evidence descriptions (FL-ev, FL-ev+web) are written from it. These tests
pin that draw and the files grounded in it:

  - the draw equals the frozen ecf/random_generated/ECF_RANDOM_<seed>.json (made 2026-01-26), for every seed, and
    the pinned ECF_UNIFORM_Random_Seed_<seed>.json (pin_samples.py) holds it in the same document order;
  - no experiment code draws a sample: everything reads the pinned files through common.load_sample;
  - known weaknesses, as strict xfails (a fix turns them into failures, so the marker gets removed):
      * the draw depends on the order os.listdir returns: a copy of data/raw made elsewhere (scp -r to the
        server) lists in another order and gives another, equally valid draw for the same seed. That is how
        24 of the 30 hw FL-ev seed files came to be grounded in a different sample;
      * the draw uses the process-wide `random`: anything else that draws from it during sampling changes it;
  - every evidence seed file's own-evidence documents lie inside the sample of its seed (the U5 files against
    pinned ECF_UNIFORM files, the K5 files against ECF_UNEVEN). The 24 hw seed files generated 5-6 Oct are kept in
    data/llm_calls_luna/hw_otherdraw/ as a second draw and are expected to fail (E2b regenerated them in hw/).

Usage (project root): python3 -m pytest tests/test_sampling.py -q
"""
import ast
import glob
import json
import os
import random
import re
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
ECF_DIR = os.path.join(ROOT, "ecf", "random_generated")
LUNA = os.path.join(ROOT, "data", "llm_calls_luna")
SEEDS = sorted(int(re.search(r"ECF_RANDOM_(\d+)\.json$", p).group(1))
               for p in glob.glob(os.path.join(ECF_DIR, "ECF_RANDOM_*.json")))
# hw FL-ev seed files generated 5-6 Oct 2026 from another copy of data/raw (day2_findings.md §0), archived
KNOWN_OTHER_DRAW = {("hw_otherdraw", s) for s in (1, 42, 100, 300, 333, 777, 999, 2025, 6159, 12345, 19865, 53819, 56782,
                                        62537, 72738, 75259, 81236, 91823, 98665, 98765, 99009, 999777333, 120302,
                                        123865)}

sys.path.insert(0, SRC)


@pytest.fixture(scope="module")
def data_loader_module():
    cwd = os.getcwd()
    os.chdir(SRC)  # DataLoader reads a cwd-relative RGdistribution.xlsx
    try:
        import data_loader
        yield data_loader
    finally:
        os.chdir(cwd)


@pytest.fixture(scope="module")
def loader(data_loader_module):
    cwd = os.getcwd()
    os.chdir(SRC)
    try:
        return data_loader_module.DataLoader(ROOT)
    finally:
        os.chdir(cwd)


def frozen(name):
    with open(os.path.join(ECF_DIR, name), encoding="utf-8") as f:
        return sorted(json.load(f)["ExperimentSets"][0]["TrainingDocuments"])


def draw(loader, seed):
    return sorted(loader.create_random_ecf(seed, "uniform", docs_per_box=5)["ExperimentSets"][0]["TrainingDocuments"])


@pytest.mark.parametrize("seed", SEEDS)
def test_uniform_draw_matches_frozen_ecf(loader, seed):
    assert draw(loader, seed) == frozen(f"ECF_RANDOM_{seed}.json")


@pytest.mark.parametrize("seed", SEEDS)
def test_pinned_sample_is_the_draw_in_its_order(loader, seed):
    sys.path.insert(0, ROOT)
    from src.dspy_experiments.common import load_sample
    drawn = loader.create_random_ecf(seed, "uniform", docs_per_box=5)["ExperimentSets"][0]["TrainingDocuments"]
    assert load_sample(seed)["ExperimentSets"][0]["TrainingDocuments"] == drawn


def test_no_experiment_code_draws_a_sample():
    def calls(path):
        tree = ast.parse(open(path, encoding="utf-8").read())
        return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "create_random_ecf"
                   for n in ast.walk(tree))
    drawers = [os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(SRC, "dspy_experiments", "**", "*.py"), recursive=True)
               if not p.endswith("pin_samples.py") and calls(p)]
    assert not drawers, f"draws a sample instead of common.load_sample: {drawers}"


@pytest.mark.xfail(strict=True, reason="known: the draw follows os.listdir order, so copies of data/raw differ")
def test_draw_does_not_depend_on_listing_order(data_loader_module, monkeypatch):
    real = os.listdir
    rng = random.Random("another copy of data/raw")
    monkeypatch.setattr(data_loader_module.os, "listdir", lambda p: rng.sample(real(p), len(real(p))))
    cwd = os.getcwd()
    os.chdir(SRC)
    try:
        copy = data_loader_module.DataLoader(ROOT)
    finally:
        os.chdir(cwd)
    assert draw(copy, 1) == frozen("ECF_RANDOM_1.json")


@pytest.mark.xfail(strict=True, reason="known: the draw shares the process-wide random module")
def test_draw_does_not_share_global_random(loader, monkeypatch):
    real = loader.get_topics
    monkeypatch.setattr(loader, "get_topics", lambda: (random.random(), real())[1])  # another consumer
    assert draw(loader, 1) == frozen("ECF_RANDOM_1.json")


def evidence_files():
    out = []
    for path in sorted(glob.glob(os.path.join(LUNA, "*", "folder_label_augmentation_with_evidence", "*",
                                              "seed_*.json"))):
        set_name = os.path.relpath(path, LUNA).split(os.sep)[0]
        context = os.path.basename(os.path.dirname(path))
        seed = int(re.search(r"seed_(\d+)", os.path.basename(path)).group(1))
        uneven = context.endswith("_uneven")
        marks = [pytest.mark.xfail(strict=True, reason="grounded in another copy's draw (E2b)")] \
            if not uneven and (set_name, seed) in KNOWN_OTHER_DRAW else []
        out.append(pytest.param(path, seed, uneven, id=f"{set_name}/{context}/seed_{seed}", marks=marks))
    return out


@pytest.mark.parametrize("path,seed,uneven", evidence_files())
def test_evidence_grounded_in_its_seeds_sample(path, seed, uneven):
    sample = {d[-10:-4] for d in frozen(f"ECF_UNEVEN_Random_Seed_{seed}.json" if uneven else
                                         f"ECF_UNIFORM_Random_Seed_{seed}.json")}
    with open(path, encoding="utf-8") as f:
        records = json.load(f)["folders"]
    own = {d for r in records.values() if r.get("evidence_source") == "own" for d in r.get("evidence_docnos") or []}
    if not own:
        pytest.skip("no own evidence written yet")
    outside = own - sample
    assert not outside, f"{len(outside)} of {len(own)} own-evidence documents are not in the seed's sample"
