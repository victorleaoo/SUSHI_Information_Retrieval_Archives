"""Step 5: the folder-side scorer.

A folder instruction cannot be scored one folder at a time: a topic's ranking exists only after
every folder is described and indexed. So one candidate instruction is scored by
  1. describing all folders with it (plain dspy.Predict, no Refine; cached on disk per instruction),
  2. indexing label + description for every folder, exactly as run_generator.py does for
     -.----.-.b with all_folders_folder_label_augmented=True,
  3. ranking each topic's plain query (T, TD and TDN) and averaging nDCG@10 over the three.

Descriptions are cached in programs/folder_desc/<instruction id>.json. A folder whose output could
not be parsed is indexed with its label only (counted in the file's `failed`). A pass is not cached
while more than MAX_API_FAILURES calls still fail for API reasons (rate limit, timeout, outage)
after API_RETRY_ROUNDS retries: it raises instead, and rerunning the same command resumes.

Parity with the reported runs (no LLM calls): with the hand-written descriptions of hw/, the scores
must equal the U5.*.-.----.-.b.g-.-----.- runs (FLAUG, BASE):
  python -m src.dspy_experiments.optimization.folder_scorer --parity-check
"""
import argparse
import collections
import copy
import hashlib
import json
import os
import re
import statistics

import dspy
import pytrec_eval
from dspy.utils.exceptions import AdapterParseError

from src.dspy_experiments.common import (LUNA_ROOT, PROJECT_ROOT, build_folder_fields, folder_inputs,
                                         load_folders, load_json, load_topics, log, save_json)
from src.dspy_experiments.optimization.scorer import load_folder_qrels  # also puts src/ on sys.path
from src.dspy_experiments.signatures import DescribeFolder, ok_folder
from models import BM25Model  # noqa: E402
from run_generator import RunGenerator  # noqa: E402
from run_new_experiments import ALLFL_FIELDS  # noqa: E402
from run_names import run_name  # noqa: E402

QFS = ("T", "TD", "TDN")
DESC_DIR = os.path.join(LUNA_ROOT, "programs", "folder_desc")
API_RETRY_ROUNDS = 2      # extra passes over folders whose call failed (a parse failure is cached, so it stays)
MAX_API_FAILURES = 10     # more than this after the retries: an outage, not the instruction; nothing is cached
STOPWORDS = set("""a an and are as at be by for from has have in into is it its of on or that the their
these this those to was were which with within without about documents document find relevant
records related any all other such who what when where how brazil brazilian
information want looking mention mentioning mentions describe describing tell containing locate need
know interested learning like would more specific""".split())   # 2nd and 3rd lines: how topics phrase a request


def instruction_id(text):
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:16]


def content_words(text):
    return {w for w in re.findall(r"[a-z]{4,}", (text or "").lower()) if w not in STOPWORDS}


def first_words(text, n=60):
    words = (text or "").split()
    return " ".join(words[:n]) + (" ..." if len(words) > n else "")


def description_checks(instruction):
    """For an instruction's cached description pass: folders indexed with the label only (output not
    parsed), and descriptions outside Step 2's format check (ok_folder), which Step 6's Refine enforces."""
    cached = load_json(os.path.join(DESC_DIR, f"{instruction_id(instruction)}.json"), None)
    if cached is None:
        return {}
    outside = sum(not ok_folder(None, dspy.Prediction(**d)) for d in cached["folders"].values())
    return {"failed_outputs": cached["failed"], "outside_step2": outside}


class FolderSide:
    def __init__(self, threads=24, keep_indexes=6, can_describe=True):
        self.folders = load_folders()
        self.fields = {fid: build_folder_fields(f) for fid, f in self.folders.items()}
        self.topics = {t["ID"]: t for t in load_topics()}
        self.qrels = load_folder_qrels()
        self._evaluators = {t: pytrec_eval.RelevanceEvaluator({t: q}, {"ndcg_cut_10"})
                            for t, q in self.qrels.items()}
        self.threads, self.keep = threads, keep_indexes
        self.can_describe = can_describe              # False: cached descriptions only, no LLM calls
        self._base = None                             # RunGenerator with the catalogue loaded, copied per index
        self._indexes = collections.OrderedDict()      # instruction id -> (RunGenerator, descriptions)
        self._scores = {}                              # (instruction id, topic) -> result

    # ------------------------------------------------------------------ descriptions
    def describe_all(self, instruction):
        """{folder_id: {"core_themes", "related_concepts"}} for every folder, cached per instruction."""
        path = os.path.join(DESC_DIR, f"{instruction_id(instruction)}.json")
        cached = load_json(path, None)
        if cached is not None:
            return cached["folders"]
        if not self.can_describe:
            raise RuntimeError(f"no cached descriptions for instruction {instruction_id(instruction)} "
                               f"in {DESC_DIR}; only optimize_folder describes folders")
        log(f"Describing {len(self.folders)} folders with instruction {instruction_id(instruction)}")
        # Fresh connections: the pooled ones sat idle through a reflection, and an idle HTTPS connection can
        # be dropped silently (WSL2); reusing it hangs until the 600 s read timeout (see optimize_folder.reflect).
        dspy.settings.lm.close()
        predict = dspy.Predict(DescribeFolder.with_instructions(instruction))
        preds, todo = {}, list(self.folders)
        for round_ in range(1 + API_RETRY_ROUNDS):
            examples = [dspy.Example(**x).with_inputs(*x.keys())
                        for x in (folder_inputs(self.fields[fid]) for fid in todo)]
            # max_errors above the batch size: dspy cancels the whole batch once errors reach max_errors
            results, _, errors = predict.batch(examples, num_threads=self.threads, max_errors=len(examples) + 1,
                                               return_failed_examples=True, disable_progress_bar=False)
            preds.update({fid: p for fid, p in zip(todo, results) if p is not None})
            todo = [fid for fid in todo if fid not in preds]
            api_errors = [e for e in errors if not isinstance(e, AdapterParseError)]
            if not api_errors:
                break
            log(f"  {len(api_errors)} calls failed for API reasons (first: {api_errors[0]!r})"
                + (f"; retrying {len(todo)} folders" if round_ < API_RETRY_ROUNDS else ""))
        if len(api_errors) > MAX_API_FAILURES:
            raise RuntimeError(f"{len(api_errors)} folders still fail for API reasons; nothing cached for "
                               f"instruction {instruction_id(instruction)}. Rerun the same command to resume.")
        out = {}
        for fid in self.folders:
            p = preds.get(fid)
            out[fid] = {"core_themes": (getattr(p, "core_themes", "") if p is not None else "") or "",
                        "related_concepts": list((getattr(p, "related_concepts", None) if p is not None else None) or [])}
        save_json(path, {"instruction": instruction, "failed": len(todo), "api_failed": len(api_errors),
                         "folders": out})
        log(f"  done ({len(todo)} failed outputs, indexed with the label only)")
        return out

    # ------------------------------------------------------------------ index and score
    def index(self, instruction):
        key = instruction_id(instruction)
        if key not in self._indexes:
            descriptions = self.describe_all(instruction)
            if self._base is None:
                self._base = RunGenerator(searching_fields=[ALLFL_FIELDS], query_fields=["TD"], models=["bm25"],
                                          bm25_tuned=False, expansion=[], all_folders_folder_label=True,
                                          all_folders_folder_label_augmented=True)
                self._base.current_searching_field, self._base.random_seed = ALLFL_FIELDS, 0
            g = copy.copy(self._base)                    # shares the loaded catalogue
            g._folder_label_augmentation_cache = {fid: {"parsed": d} for fid, d in descriptions.items()}
            bm25 = BM25Model(ALLFL_FIELDS, tuned_weights=False)
            bm25.train(g.prepare_training_data())        # label + ". " + description, as in the runs
            g.active_models = {"bm25": bm25}
            self._indexes[key] = (g, descriptions)
            while len(self._indexes) > self.keep:
                self._indexes.popitem(last=False)
        return self._indexes[key]

    def ndcg10(self, topic_id, ranking):
        if topic_id not in self._evaluators:
            return 0.0
        run = {topic_id: {f: float(len(ranking) - i) for i, f in enumerate(ranking)}}
        return self._evaluators[topic_id].evaluate(run)[topic_id]["ndcg_cut_10"]

    def score(self, instruction, topic_id):
        """Mean nDCG@10 over T, TD, TDN for one topic, plus the rankings."""
        key = (instruction_id(instruction), topic_id)
        if key not in self._scores:
            g, _ = self.index(instruction)
            rankings = {qf: g.rank_query(RunGenerator.base_query(self.topics[topic_id], qf)) for qf in QFS}
            per_qf = {qf: self.ndcg10(topic_id, r) for qf, r in rankings.items()}
            self._scores[key] = {"score": statistics.mean(per_qf.values()), "per_qf": per_qf,
                                 "rankings": rankings}
        return self._scores[key]

    def relevant(self, topic_id):
        return sorted(f for f, g in self.qrels.get(topic_id, {}).items() if g > 0)

    # ------------------------------------------------------------------ feedback
    def folder_name(self, fid):
        info = self.folders.get(fid, {})
        return f"{info.get('label') or fid} ({info.get('label_parent_expanded') or 'no meaning'})"

    def reflective_record(self, instruction, topic_id, seed_instruction, guard_note):
        """What the reflection model reads for one topic: why relevant folders were missed."""
        r = self.score(instruction, topic_id)
        seed = self.score(seed_instruction, topic_id)["score"]
        _, descriptions = self.index(instruction)
        topic = self.topics[topic_id]
        ranking = r["rankings"]["TD"]
        pos = {f: i + 1 for i, f in enumerate(ranking)}
        far = len(ranking) + 1
        relevant = self.relevant(topic_id)
        found = sum(pos.get(f, far) <= 10 for f in relevant)
        missed = sorted((f for f in relevant if pos.get(f, far) > 10), key=lambda f: pos.get(f, far))[:3]
        first_hit = min((pos.get(f, far) for f in relevant), default=far)
        wrong = [f for f in ranking[:min(first_hit - 1, 10)] if f not in relevant][:2]
        need = content_words(f"{topic.get('TITLE', '')} {topic.get('DESCRIPTION', '')}")

        def described(fid):
            d = descriptions.get(fid, {})
            return first_words(d.get("core_themes")) + " | concepts: " + ", ".join(d.get("related_concepts", [])[:10])

        outputs, notes = [], []
        for f in missed:
            rank = pos.get(f, far)
            outputs.append(f"RELEVANT folder {self.folder_name(f)}, ranked "
                           f"{rank if rank < far else 'below 1000'}: {described(f)}")
            text = " ".join([descriptions.get(f, {}).get("core_themes", "")] +
                            descriptions.get(f, {}).get("related_concepts", []))
            absent = sorted(need - content_words(text))[:8]
            if absent:
                notes.append(f"the description of {self.folder_name(f)} lacks the topic words {', '.join(absent)}")
        for f in wrong:
            outputs.append(f"NON-RELEVANT folder {self.folder_name(f)}, ranked {pos[f]}: {described(f)}")
        verdict = ("improved" if r["score"] > seed + 0.005 else "hurt" if r["score"] < seed - 0.005 else "did not change")
        notes = "; ".join(notes)
        feedback = (f"nDCG@10 {r['score']:.3f} against {seed:.3f} with the hand-written instruction "
                    f"(the new descriptions {verdict} retrieval for this topic). "
                    + (f"Relevant folders found in the top 10: {found} of {len(relevant)}. "
                       if relevant else "")
                    + (notes[:1].upper() + notes[1:] + ". " if notes else "")
                    + guard_note)
        return {"Inputs": {"research topic (never shown to the folder-describing model)":
                           f"{topic.get('TITLE', '')}. {topic.get('DESCRIPTION', '')}"},
                "Generated Outputs": "\n".join(outputs) or "All relevant folders were in the top 10.",
                "Feedback": feedback}


# ---------------------------------------------------------------------- parity check
def parity_check(llm_root=os.path.join(LUNA_ROOT, "hw")):
    """Index the hw/ descriptions and compare every topic's nDCG@10 with the reported FLAUG.BASE runs."""
    path = os.path.join(llm_root, "folder_label_augmentation", "2_folder_context", "folders.json")
    hw = {fid: e["parsed"] for fid, e in load_json(path, None)["folders"].items() if e.get("valid")}
    side = FolderSide(can_describe=False)
    side.describe_all = lambda instruction: {fid: hw.get(fid, {"core_themes": "", "related_concepts": []})
                                             for fid in side.folders}
    worst = 0.0
    for qf, run_qf in (("T", "T--"), ("TD", "TD-"), ("TDN", "TDN")):
        metrics_path = os.path.join(PROJECT_ROOT, "all_runs_luna_untuned", run_name("U5", run_qf, "-.----.-.b", "FLAUG", "BASE"),
                                    "AllFolderLabel_TopicsFolderMetrics.json")
        with open(metrics_path, encoding="utf-8") as f:
            reported = {t: m["ndcg_cut_10"] for t, m in json.load(f).items() if t in side.qrels}
        ours = {t: side.score("hw", t)["per_qf"][qf] for t in reported}
        diff = max(abs(ours[t] - reported[t]) for t in reported)
        worst = max(worst, diff)
        log(f"{qf}: {len(reported)} topics, mean nDCG@10 {statistics.mean(ours.values()):.4f} here, "
            f"{statistics.mean(reported.values()):.4f} reported, largest per-topic difference {diff:.2e}")
    log("PARITY OK" if worst < 1e-9 else "PARITY FAILED: the scorer does not index what the runs index")
    return worst < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity-check", action="store_true")
    if ap.parse_args().parity_check:
        raise SystemExit(0 if parity_check() else 1)
    ap.print_help()
