"""Shared paths, collection context, topic/folder loading and output helpers for the DSPy experiments."""
import hashlib
import json
import os
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOPICS_PATH = os.path.join(PROJECT_ROOT, "src", "data_creation", "topics_output.txt")
FOLDERS_PATH = os.path.join(PROJECT_ROOT, "data", "folders_metadata", "FoldersV1.3.json")
LUNA_ROOT = os.path.join(PROJECT_ROOT, "data", "llm_calls_luna")
ECF_DIR = os.path.join(PROJECT_ROOT, "ecf", "random_generated")
MODEL_NAME = "gpt-6-luna"
# How a seed's training documents are sampled -> the run-name prefix (run_new_experiments' tags):
# uniform = 5 per box, pinned in the ECF_UNIFORM files (pin_samples.py); uneven = the frozen ECF_UNEVEN files (630 docs,
# a Zipf-like count per box from RGdistribution.xlsx).
SAMPLINGS = {"uniform": "U5", "uneven": "K5"}
# The documents a grounded description sees (generate_folder_grounded.select_evidence), recorded in every new
# seed file. Until 2026-10-12 own documents were capped at 5 as well; no folder of a 5-per-box sample has more
# than 5, so the U5 files are what this rule gives.
MAX_BORROWED_DOCS = 5
EVIDENCE_RULE = (f"all of the folder's own sampled documents, else at most {MAX_BORROWED_DOCS} from the first "
                 "non-empty of same SNC, similar SNC, same box")

from src.dspy_experiments.collection_context import COLLECTION_CONTEXT as CTX

QUERY_TYPE_FIELDS = {
    "T": ["TITLE"],
    "TD": ["TITLE", "DESCRIPTION"],
    "TDN": ["TITLE", "DESCRIPTION", "NARRATIVE"],
}


def log(message):
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def load_topics():
    with open(TOPICS_PATH, encoding="utf-8") as f:
        return list(json.load(f).values())


def build_query_text(topic, fields):
    """Same input text the Llama runs received: one topic field per line."""
    return "\n".join(topic[f] for f in fields if topic.get(f))


def load_folders():
    with open(FOLDERS_PATH, encoding="utf-8") as f:
        return json.load(f)


def normalize_field(value):
    """Missing, blank or pandas-'nan' values all become None."""
    if value is None:
        return None
    text = str(value).strip()
    return None if text == "" or text.lower() == "nan" else text


def build_folder_fields(folder):
    scope = normalize_field(folder.get("raw_scope")) or normalize_field(folder.get("scope_truncated"))
    return {
        "folder_label": normalize_field(folder.get("label")),
        "snc": normalize_field(folder.get("snc")),
        "parent_expanded_snc": normalize_field(folder.get("label_parent_expanded")),
        "scope_note": scope,
        "start_date": normalize_field(folder.get("date")),
        "end_date": normalize_field(folder.get("endDate")),
    }


def folder_inputs(fields):
    """Signature inputs for DescribeFolder; None is rendered as the text 'None', as before."""
    show = lambda v: v if v is not None else "None"
    return {
        "collection_context": CTX,
        "folder_label": show(fields["folder_label"]),
        "snc": show(fields["snc"]),
        "meaning": show(fields["parent_expanded_snc"]),
        "scope_note": show(fields["scope_note"]),
        "date_range": f"{show(fields['start_date'])} to {show(fields['end_date'])}",
    }


def usage_of(pred):
    """(input_tokens, output_tokens) summed over every LM the prediction used."""
    try:
        usage = pred.get_lm_usage() or {}
    except Exception:
        return None, None
    tin = sum(u.get("prompt_tokens", 0) or 0 for u in usage.values())
    tout = sum(u.get("completion_tokens", 0) or 0 for u in usage.values())
    return tin, tout


def folder_desc_path(set_root, split=None):
    """A set's folder descriptions without evidence: folders.json, or folders_<split>.json for each
    fold program of a cross-validated set (opt_cv: A, B)."""
    return os.path.join(set_root, "folder_label_augmentation", "2_folder_context",
                        f"folders{'_' + split if split else ''}.json")


def evidence_path(set_root, seed, split=None, sampling="uniform"):
    """A set's descriptions grounded in one seed's sampled documents: seed_<s>.json, or
    seed_<s>_<split>.json for each fold program of a cross-validated set; under 2_folder_context_uneven/
    for the uneven sample."""
    context = "2_folder_context" + ("" if sampling == "uniform" else f"_{sampling}")
    return os.path.join(set_root, "folder_label_augmentation_with_evidence", context,
                        f"seed_{seed}{'_' + split if split else ''}.json")


def uneven_ecf_path(seed):
    return os.path.join(ECF_DIR, f"ECF_UNEVEN_Random_Seed_{seed}.json")


def uniform_ecf_path(seed):
    """The pinned U5 sample (pin_samples.py): DataLoader.create_random_ecf(seed, 'uniform', docs_per_box=5) as the
    laptop's copy of data/raw draws it, document order included."""
    return os.path.join(ECF_DIR, f"ECF_UNIFORM_Random_Seed_{seed}.json")


def load_sample(seed, sampling="uniform"):
    """The seed's training documents, read from its pinned file and never drawn again: create_random_ecf follows
    the order os.listdir returns, so another copy of data/raw draws another sample for the same seed
    (reports/analysis/day2_findings.md §0, tests/test_sampling.py)."""
    path = uniform_ecf_path(seed) if sampling == "uniform" else uneven_ecf_path(seed)
    ecf = load_json(path, None)
    if ecf is None:
        raise SystemExit(f"no pinned {sampling} sample for seed {seed}: {path} (python3 -m "
                         "src.dspy_experiments.pin_samples writes the uniform ones)")
    return ecf


def training_docs_sha256(ecf):
    """Fingerprint of an ECF's sample: sha256 of its sorted training documents, one per line."""
    docs = sorted(ecf["ExperimentSets"][0]["TrainingDocuments"])
    return hashlib.sha256("\n".join(docs).encode("utf-8")).hexdigest()


def load_json(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, data):
    """Atomic write: a kill mid-save never corrupts the file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)