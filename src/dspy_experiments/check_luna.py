"""What is generated and run for the luna experiments, and whether it holds together. Reads files only.

Sections (all by default, --sections to pick; gen always runs, since the runs are checked against it):
  gen     folds.json; the optimized programs; Step 9's web notes (searched, dropped, in error); every
          query set (hw, opt_cv, opt_all; web for Core Themes only): one entry per topic, formulation and
          arm, built from the right query text, written by the program folds.json assigns (web: web_hw, or
          hw where the notes were dropped), and newer than that program; every folder description set (hw,
          opt_cv A/B, opt_all, d2q*, web; plain and per-seed evidence): every folder, its program, newer
          than its instruction file
  runs    every run running_experiments.py makes for --tables: one metrics file per seed (or the one
          seed-independent file) with all 45 topics, the aggregate written and equal to those files,
          info.json naming the same run, and every metrics file newer than the generated text it
          searched (stale = the text changed after the run)
  sanity  wiring bugs the counts cannot see: two different runs with the same metrics on every topic
          and seed (an expansion or a description set that never reached the ranker), and a seeded
          run whose seeds all score alike (the seed never changed the sample)
  tables  the .tex tables and the comparison reports, newer than the runs they read

FLEV is also checked under the uneven sample (K5 runs, running_experiments --sampling uneven): gen
checks each 2_folder_context_uneven/seed_<s>.json against the ECF_UNEVEN file it names (the sha256 of
its training documents) and against today's evidence rule (common.EVIDENCE_RULE), runs expects the K5
FLEV runs for the seeds that have one, and sanity flags a K5 run identical to its U5 counterpart (the
uneven descriptions never reached the index).

--reproduce reruns a few (run, seed) pairs with today's code into a scratch directory and compares
them with the stored files, metric by metric and ranking by ranking. The runs are from different
days and code versions (PLAIN/FLAUG hw on Oct 7, the opt sets on Oct 9, FLEV's last 6 seeds on Oct 10),
and FLOPT will be compared with them, so today's code must still produce them. Uses the GPU, a few
minutes; run it while no other running_experiments process is going.

Exit status 1 if anything is wrong (lines marked !!); "--" only means not done yet.

Usage (project root):
  python3 -m src.dspy_experiments.check_luna
  python3 -m src.dspy_experiments.check_luna --sections runs sanity --tables FLOPTCV FLOPTALL --missing
  python3 -m src.dspy_experiments.check_luna --reproduce
  python3 -m src.dspy_experiments.check_luna --reproduce --repro-tables FLOPTCV --repro-configs=W.TOFS.s---2.c,-.----.-.b
"""
import argparse
import ast
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from src.dspy_experiments.build_luna_tables import (ALLFL_ROWS, BLOCKS, FULL_SETS, PER_SEED_TABLES, QT_TAGS,
                                                    QUERY_FREE, QUERY_SETS, SET_SCOPE, TABLES, in_scope)
from src.dspy_experiments.common import (EVIDENCE_RULE, LUNA_ROOT, PROJECT_ROOT, QUERY_TYPE_FIELDS, SAMPLINGS,
                                         build_query_text, evidence_path, folder_desc_path, load_folders,
                                         load_json, load_topics, training_docs_sha256, uneven_ecf_path,
                                         uniform_ecf_path)

RUNS = os.path.join(PROJECT_ROOT, "all_runs_luna_untuned")
PROGRAMS = os.path.join(LUNA_ROOT, "programs")
SECTIONS = ["gen", "runs", "sanity", "tables"]
DEFAULT_TABLES = ["PLAIN", "FLAUG", "FLEV", "FLOPTCV", "FLOPTALL"]  # the evidence-free tables, plus FLEV (done)

# Mirrors running_experiments.py (as build_luna_tables does, so checking never loads the models).
CONFIGS = [c for block in BLOCKS for c in block]
COLUMNS = {t: [ref[1] for _, ref in cols if ref[0] == t] for t, cols in TABLES.items()}  # table -> its own columns
FOLDER_SIDES = {"FLAUG": ("hw", False), "FLEV": ("hw", True), "FLOPTCV": ("opt_cv", False),
                "FLEVOPTCV": ("opt_cv", True), "FLOPTALL": ("opt_all", False), "FLEVOPTALL": ("opt_all", True),
                "FDQ": ("d2q", False), "FDQK": ("d2q_k", False), "FDQF": ("d2q_f", False),
                "FDQKF": ("d2q_kf", False), "FW": ("web", False)}
# folder sets with no per-seed evidence files (Step 8, generate_d2q; Step 9, generate_web)
NO_EVIDENCE = {"d2q", "d2q_k", "d2q_f", "d2q_kf", "web"}
SET_SPLITS = {"hw": [None], "opt_cv": ["A", "B"], "opt_all": [None], **{s: [None] for s in sorted(NO_EVIDENCE)}}
FOLDER_PROGRAMS = {"hw": {None: "hw"}, "opt_cv": {"A": "folder_A", "B": "folder_B"}, "opt_all": {None: "folder_ALL"},
                   **{s: {None: f"{s}_hw"} for s in sorted(NO_EVIDENCE)}}
# query arm -> (file it is in, its key in a topic entry); column -> the arms it appends
ARMS = {"docs": ("1_doc_folder_hip", "documents"), "filing": ("1_doc_folder_hip", "folder_label"),
        "core_themes": ("2_core_themes_and_related_concepts", "core_themes")}
COLUMN_ARMS = {"BASE": [], "DOC": ["docs"], "FL": ["filing"], "DOCFL": ["docs", "filing"],
               "CT": ["core_themes"]}
WEB_NOTES = os.path.join(LUNA_ROOT, "web", "notes")  # Step 9a (generation/web_notes.py): topics.json, folders.json
FINGERPRINT_METRICS = ("ndcg_cut_5", "ndcg_cut_100", "map")
# pytrec_eval leaves a topic with an empty ranking out of the metrics file (a T title that shares no word
# with any folder label ranks nothing on BM25 F / ALLFL BM25): it scores 0, as in the evaluator's aggregate.
EMPTY = {k: 0.0 for k in FINGERPRINT_METRICS}
# ColBERT reads 32 query tokens, and the plain TDN query alone is 61-174: every TDN expansion is cut off,
# and DOC+FL (DOC text first) is cut to the same prefix as DOC in T and TD. Runs on these rows can be equal.
COLBERT_ONLY = {"C.TOFS.-.-", "-.----.-.c"}
REPRO_DEFAULTS = {"tables": ["PLAIN", "FLAUG", "FLEV"], "sets": ["hw", "opt_cv"], "query_types": ["TD"],
                  "configs": ["B.--F-.-.-", "W.TOFS.s---2.c", "-.----.-.b", "-.----.-.c"]}

problems = []


def say(status, text):
    """status: ok, todo (not done yet), bad (wrong: counted for the exit status), info."""
    print({"ok": "OK  ", "todo": "--  ", "bad": "!!  ", "info": "    "}[status] + text)
    if status == "bad":
        problems.append(text)


def heading(text):
    print(f"\n== {text}")


def random_seed_list():
    """run_generator.RANDOM_SEED_LIST, read from its source: importing it loads the retrieval stack."""
    with open(os.path.join(PROJECT_ROOT, "src", "run_generator.py"), encoding="utf-8") as f:
        for node in ast.parse(f.read()).body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "RANDOM_SEED_LIST" for t in node.targets):
                return ast.literal_eval(node.value)
    raise SystemExit("RANDOM_SEED_LIST not found in src/run_generator.py")


def mtime(path):
    return datetime.fromtimestamp(os.path.getmtime(path))


def stamp(t):
    return t.strftime("%m-%d %H:%M") if t else "-"


def created(records):
    """Latest created_at of generation records: when their content last changed (a resumed generator
    rewrites the file, so the file's own mtime says nothing)."""
    times = [datetime.fromisoformat(r["created_at"]) for r in records if r.get("created_at")]
    return max(times) if times else None


# ---------------------------------------------------------------------------
# gen
# ---------------------------------------------------------------------------

def check_folds(topic_ids):
    folds = load_json(os.path.join(LUNA_ROOT, "folds.json"), None)
    if folds is None:
        say("bad", "folds.json missing")
        return None
    s = folds["splits"]
    fold = {k: set(s[k]["train"]) | set(s[k]["val"]) for k in ("A", "B")}
    wrong = []
    if fold["A"] & fold["B"]:
        wrong.append("folds A and B share topics")
    if fold["A"] | fold["B"] != set(topic_ids):
        wrong.append("folds A and B do not cover the 45 topics")
    if set(s["A"]["apply_to"]) != fold["B"] or set(s["B"]["apply_to"]) != fold["A"]:
        wrong.append("a program's apply_to is not the other fold")
    if set(s["ALL"]["train"]) | set(s["ALL"]["val"]) != set(topic_ids):
        wrong.append("ALL does not train on the 45 topics")
    say("bad" if wrong else "ok", "folds.json: " + ("; ".join(wrong) if wrong else
        f"fold A {len(fold['A'])} topics (program A writes for fold B, {len(s['A']['apply_to'])}), "
        f"fold B {len(fold['B'])} (program B writes for fold A, {len(s['B']['apply_to'])})"))
    return s


def program_file(arm, split):
    return os.path.join(PROGRAMS, f"{arm}_{split}.json" if arm != "folder" else f"folder_{split}.txt")


def check_programs():
    for arm in list(ARMS) + ["folder"]:
        have = [s for s in ("A", "B", "ALL") if os.path.isfile(program_file(arm, s))]
        say("ok" if len(have) == 3 else "todo", f"programs {arm:<12} {', '.join(have) or 'none'}"
            + "".join(f" | {s} {stamp(mtime(program_file(arm, s)))}" for s in have))


def expected_split(query_set, topic, splits):
    """The program split that must have written a topic's text in a query set (None: hand-written)."""
    if query_set in ("hw", "web"):
        return None
    if query_set == "opt_all":
        return "ALL"
    return "A" if topic in splits["A"]["apply_to"] else "B"


def expected_program(query_set, arm, split, rec):
    """web: web_hw, or hw where the notes were dropped (web_fallback); else the fold's program, or hw."""
    if query_set == "web":
        return "hw" if rec.get("web_fallback") else "web_hw"
    return f"{arm}_{split}" if split else "hw"


def set_arms(query_set):
    """The arms a query set has text for (SET_SCOPE: web has Core Themes only)."""
    return [arm for arm in ARMS if any(in_scope(query_set, t, c) for t in TABLES for c, arms in COLUMN_ARMS.items()
                                       if arm in arms)]


def check_web_notes():
    """One line per kind of Step 9a's notes: searched, ok, dropped (and why), in an API error."""
    for kind in ("topics", "folders"):
        cache = load_json(os.path.join(WEB_NOTES, f"{kind}.json"), None)
        if cache is None:
            say("todo", f"web notes {kind:<8}not searched")
            continue
        status = defaultdict(int)
        for r in cache.values():
            status[r.get("status")] += 1
        reasons = defaultdict(int)
        for r in cache.values():
            if r.get("status") == "dropped":
                reasons[r.get("drop_reason")] += 1
        leaked = sum(any(a.get("status") == "leak" for a in r.get("attempts", [])) for r in cache.values())
        say("todo" if status.get("error") else "ok",
            f"web notes {kind:<8}{len(cache)} items: {dict(status)}" + (f" | dropped for {dict(reasons)}" if reasons else "")
            + f" | {leaked} with a blocked source or SUSHI/NTCIR at least once"
            + (" | rerun web_notes for the errors" if status.get("error") else ""))


def check_query_sets(topics, splits):
    """One line per (set, formulation); returns {(set, qt, arm): content time} for the runs' staleness test."""
    content = {}
    for query_set in QUERY_SETS:
        arms = set_arms(query_set)
        for qt, fields in QUERY_TYPE_FIELDS.items():
            files = {sub: os.path.join(LUNA_ROOT, query_set, "query_expansion", sub, f"{qt}.json")
                     for sub in {ARMS[arm][0] for arm in arms}}
            if not all(os.path.isfile(p) for p in files.values()):
                say("todo", f"query {query_set:<8}{qt:<4}not generated")
                continue
            data = {sub: load_json(p, None) for sub, p in files.items()}
            counts, wrong = [], []
            for arm in arms:
                sub, key = ARMS[arm]
                entries = data[sub]["topics"]
                records, valid = [], 0
                for t in topics:
                    entry = entries.get(t["ID"], {})
                    if entry.get("query_text") != build_query_text(t, fields):
                        wrong.append(f"{t['ID']} {arm}: query_text is not the {qt} text")
                    rec = entry.get(key)
                    if rec is None:
                        wrong.append(f"{t['ID']} {arm}: missing")
                        continue
                    records.append(rec)
                    valid += bool(rec.get("valid"))
                    split = expected_split(query_set, t["ID"], splits)
                    want = expected_program(query_set, arm, split, rec)
                    if rec.get("program") != want:
                        wrong.append(f"{t['ID']} {arm}: written by {rec.get('program')}, expected {want}")
                    elif split and rec.get("created_at") and \
                            datetime.fromisoformat(rec["created_at"]) < mtime(program_file(arm, split)):
                        wrong.append(f"{t['ID']} {arm}: older than programs/{want}.json")
                content[(query_set, qt, arm)] = created(records)
                counts.append(f"{arm} {valid}/{len(topics)}")
            checks = data[ARMS[arms[0]][0]].get("checks", "step2")
            fallback = sum(bool(data[ARMS[a][0]]["topics"].get(t["ID"], {}).get(ARMS[a][1], {}).get("web_fallback"))
                           for a in arms for t in topics)
            status = "bad" if wrong else "ok"
            say(status, f"query {query_set:<8}{qt:<4}{', '.join(counts)} valid"
                        + (f" ({fallback} hand-written: notes dropped)" if fallback else "") + f" | checks {checks} | "
                        f"{'programs and query text OK' if not wrong else f'{len(wrong)} problems: {wrong[:3]}'}")
    return content


def folder_set_files(folder_set, seeds):
    """[(split, seed or None, path)] of a folder set's description files: plain, then per-seed evidence."""
    root = os.path.join(LUNA_ROOT, folder_set)
    file_split = lambda s: s if len(SET_SPLITS[folder_set]) > 1 else None  # noqa: E731
    out = [(s, None, folder_desc_path(root, file_split(s))) for s in SET_SPLITS[folder_set]]
    if folder_set not in NO_EVIDENCE:
        out += [(s, seed, evidence_path(root, seed, file_split(s))) for s in SET_SPLITS[folder_set] for seed in seeds]
    return out


_PINNED = {}


def pinned_docnos(seed):
    """The docnos of the seed's pinned U5 sample (ECF_UNIFORM), or None if it is not pinned."""
    if seed not in _PINNED:
        ecf = load_json(uniform_ecf_path(seed), None)
        _PINNED[seed] = None if ecf is None else {d[-10:-4] for d in ecf["ExperimentSets"][0]["TrainingDocuments"]}
    return _PINNED[seed]


def check_folder_sets(n_folders, seeds):
    """One line per plain description file and one per (set, split) of evidence files; returns
    {path: content time} for the runs' staleness test, and {table: seeds with evidence}."""
    folder_ids = set(load_folders())
    content, evidence = {}, {}
    for folder_set in SET_SPLITS:
        per_split_seeds = {}
        for split, seed, path in folder_set_files(folder_set, seeds):
            program = FOLDER_PROGRAMS[folder_set][split]
            name = f"{folder_set}/{os.path.basename(path)}"
            if not os.path.isfile(path):
                if seed is None:
                    say("todo", f"folders  {name:<22}not generated")
                continue
            stored = load_json(path, None)
            data = stored["folders"]
            content[path] = created(data.values())
            wrong = []
            missing = folder_ids - set(data)
            if missing:
                wrong.append(f"{len(missing)} folders missing")
            # web: a label whose notes were dropped keeps its hand-written text (generate_web, web_fallback)
            others = sorted({e.get("program") for e in data.values() if not e.get("web_fallback")} - {program})
            if others:
                wrong.append(f"descriptions by {others}, expected {program}")
            # an evidence file must be grounded in the sample the runs search (day2_findings.md §0)
            sample = pinned_docnos(seed) if seed is not None else None
            own = {d for e in data.values() if e.get("evidence_source") == "own" for d in e.get("evidence_docnos") or []}
            if sample is not None and own - sample:
                wrong.append(f"grounded in another sample: {len(own - sample)}/{len(own)} own-evidence docs outside "
                             f"{os.path.basename(uniform_ecf_path(seed))}")
            fallback = sum(bool(e.get("web_fallback")) for e in data.values())
            instr = os.path.join(PROGRAMS, f"{program}{'_evidence' if seed is not None else ''}.txt")
            if program != "hw" and os.path.isfile(instr) and content[path] and content[path] < mtime(instr):
                wrong.append(f"older than programs/{os.path.basename(instr)} ({stamp(mtime(instr))})")
            valid = sum(bool(e.get("valid")) for e in data.values())
            if seed is None:
                say("bad" if wrong else "ok", f"folders  {name:<22}{valid}/{n_folders} valid"
                    + (f" ({fallback} hand-written: notes dropped)" if fallback else "") + f" | program {program} | "
                    f"checks {stored.get('checks', 'step2')} | written {stamp(content[path])}"
                    + (f" | {'; '.join(wrong)}" if wrong else ""))
            else:
                per_split_seeds.setdefault(split, {})[seed] = (valid == n_folders and not missing, wrong)
        for split in [] if folder_set in NO_EVIDENCE else SET_SPLITS[folder_set]:
            by_seed = per_split_seeds.get(split, {})
            complete = [s for s, (ok, _) in by_seed.items() if ok]
            wrong = {s: w for s, (_, w) in by_seed.items() if w}
            label = f"{folder_set}{'/' + split if split else ''}"
            status = "bad" if wrong else "ok" if len(complete) == len(seeds) else "todo"
            say(status, f"evidence {label:<22}{len(by_seed)}/{len(seeds)} seed files, {len(complete)} complete"
                + (f" | problems: {dict(list(wrong.items())[:3])}" if wrong else ""))
    for table, (folder_set, seeded) in FOLDER_SIDES.items():
        if seeded:  # running_experiments.evidence_seeds: the seeds with every split's file
            evidence[table] = {s for s in seeds if all(os.path.isfile(p) for sp, sd, p in folder_set_files(folder_set, [s])
                                                       if sd is not None)}
    return content, evidence


def uneven_evidence_file(seed):
    return evidence_path(os.path.join(LUNA_ROOT, "hw"), seed, sampling="uneven")


def check_uneven_evidence(n_folders, seeds):
    """One line for the hw evidence grounded in the uneven sample; returns ({path: content time},
    seeds with a file) like check_folder_sets."""
    folder_ids = set(load_folders())
    content, have, complete, wrong = {}, set(), [], {}
    for seed in seeds:
        path = uneven_evidence_file(seed)
        if not os.path.isfile(path):
            continue
        have.add(seed)
        stored = load_json(path, None)
        data = stored["folders"]
        content[path] = created(data.values())
        issues = []
        if folder_ids - set(data):
            issues.append(f"{len(folder_ids - set(data))} folders missing")
        if {e.get("program") for e in data.values()} - {"hw"}:
            issues.append("descriptions not by hw")
        ecf = load_json(uneven_ecf_path(seed), None)
        if stored.get("sampling") != "uneven" or ecf is None:
            issues.append("no uneven sample recorded" if ecf else f"{os.path.basename(uneven_ecf_path(seed))} missing")
        elif stored.get("training_docs_sha256") != training_docs_sha256(ecf):
            issues.append("grounded in another sample than its ECF_UNEVEN file")
        elif stored.get("evidence_rule") != EVIDENCE_RULE:
            issues.append("grounded under another evidence rule")
        if issues:
            wrong[seed] = issues
        elif sum(bool(e.get("valid")) for e in data.values()) == n_folders:
            complete.append(seed)
    status = "bad" if wrong else "ok" if len(complete) == len(seeds) else "todo"
    say(status, f"evidence {'hw K5 (uneven)':<22}{len(have)}/{len(seeds)} seed files, {len(complete)} complete"
        + (" | samples match their ECF_UNEVEN files" if have and not wrong else "")
        + (f" | problems: {dict(list(wrong.items())[:3])}" if wrong else ""))
    return content, have


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

@dataclass
class Run:
    qt: str
    table: str
    config: str
    column: str
    query_set: str
    seeds: list  # None = one seed-independent run
    prefix: str = "U5"  # the sampling (common.SAMPLINGS)

    @property
    def name(self):
        return f"{self.prefix}.{QT_TAGS[self.qt]}.{self.config}.{self.table}.{self.column}{QUERY_SETS[self.query_set][0]}"

    @property
    def sampling(self):
        return next(s for s, p in SAMPLINGS.items() if p == self.prefix)

    @property
    def label(self):
        """How the report names the run's table: FLEV, or K5 FLEV for the uneven sample."""
        return self.table if self.prefix == "U5" else f"{self.prefix} {self.table}"

    @property
    def files(self):
        if self.seeds is None:
            return {None: "AllFolderLabel_TopicsFolderMetrics.json"}
        return {s: f"Random{s}_TopicsFolderMetrics.json" for s in self.seeds}


def expected_runs(tables, seeds, evidence, prefix="U5"):
    """The runs running_experiments.build_experiments makes for these tables, every query set (a set with
    SET_SCOPE, web, only where it has text, and on the uniform sample only)."""
    runs = []
    for query_set in QUERY_SETS if prefix == "U5" else FULL_SETS:
        for qt in QT_TAGS:
            for table in tables:
                seeded = table in PER_SEED_TABLES
                for config in CONFIGS:
                    allfl = config in ALLFL_ROWS
                    if seeded and not allfl:
                        continue  # evidence descriptions only exist for the ALLFL rows
                    if seeded:
                        run_seeds = [s for s in seeds if s in evidence.get(table, ())]
                        if not run_seeds:
                            continue
                    else:
                        run_seeds = None if allfl else list(seeds)
                    for column in COLUMNS[table]:
                        if (query_set != "hw" and column in QUERY_FREE) or not in_scope(query_set, table, column):
                            continue
                        runs.append(Run(qt, table, config, column, query_set, run_seeds, prefix))
    return runs


def inputs_of(run, seed, query_content, folder_content):
    """[(what, content time)] of the generated text this (run, seed) searched."""
    out = [(f"{run.query_set}/{run.qt} {arm}", query_content.get((run.query_set, run.qt, arm)))
           for arm in COLUMN_ARMS[run.column]]
    if run.prefix != "U5":  # K5 FLEV: hw evidence grounded in the uneven sample
        path = uneven_evidence_file(seed)
        out.append((os.path.relpath(path, LUNA_ROOT), folder_content.get(path)))
    elif run.table in FOLDER_SIDES:
        folder_set, seeded = FOLDER_SIDES[run.table]
        for split, sd, path in folder_set_files(folder_set, [seed] if seeded else []):
            if (sd is not None) == seeded:
                out.append((os.path.relpath(path, LUNA_ROOT), folder_content.get(path)))
    return out


def ranked_topics(run_file):
    """Topics with at least one ranked folder in a runs/<seed>.tsv, or None if there is no such file."""
    if not os.path.isfile(run_file):
        return None
    with open(run_file, encoding="utf-8") as f:
        return {line.split("\t", 1)[0] for line in f}


def check_run(run, topic_ids, query_content, folder_content):
    """(state, issues, per-seed metrics with empty rankings as 0, topics with an empty ranking summed over
    seeds) with state in done / partial / missing / bad."""
    d = os.path.join(RUNS, run.name)
    if not os.path.isdir(d):
        return "missing", [], {}, 0
    issues, metrics, empty = [], {}, 0
    stray = set(glob.glob(os.path.join(d, "*_TopicsFolderMetrics.json"))) - {os.path.join(d, f) for f in run.files.values()}
    if stray:
        issues.append(f"metrics files for seeds outside the run: {sorted(os.path.basename(p) for p in stray)[:3]}")
    for seed, fname in run.files.items():
        path = os.path.join(d, fname)
        if not os.path.isfile(path):
            continue
        data = load_json(path, {})
        run_file = os.path.join(d, "runs", fname.replace("_TopicsFolderMetrics.json", ".tsv"))
        ranked = ranked_topics(run_file)
        if ranked is None:
            issues.append(f"runs/{os.path.basename(run_file)} missing")
        absent = set(topic_ids) - set(data)
        unexplained = absent if ranked is None else absent & ranked  # ranked, yet not scored
        if set(data) - set(topic_ids) or unexplained or any("ndcg_cut_5" not in m for m in data.values()):
            issues.append(f"{fname}: {len(data)} topics ({len(unexplained)} missing with a ranking), "
                          f"or no ndcg_cut_5")
            continue
        empty += len(absent)
        metrics[seed] = {t: data.get(t, EMPTY) for t in topic_ids}
        for what, when in inputs_of(run, seed, query_content, folder_content):
            if when and mtime(path) < when:
                issues.append(f"stale: {fname} ({stamp(mtime(path))}) is older than {what} ({stamp(when)})")
    if len(metrics) < len(run.files):  # still running, or stopped: the aggregate is not due yet
        return ("bad" if issues else "partial"), issues + [f"{len(metrics)}/{len(run.files)} seeds"], metrics, empty

    aggregate = os.path.join(d, "model_overall_stats.json" if run.seeds else "all_documents_model_overall_stats.json")
    if not os.path.isfile(aggregate):
        issues.append("aggregate not written")
    else:
        per_topic = [np.mean([m[t]["ndcg_cut_5"] for m in metrics.values()]) for t in topic_ids]
        stored = load_json(aggregate, {})["model_global_ndcg"]["mean"]
        if abs(stored - float(np.mean(per_topic))) > 1e-9:
            issues.append(f"aggregate {stored:.4f} != seed files {np.mean(per_topic):.4f} (stale aggregate)")

    info = load_json(os.path.join(d, "info.json"), None)
    if info is None:
        issues.append("info.json missing")
    else:
        want = {"query_type": run.qt, "table": run.table, "config": run.config, "column": run.column}
        bad = [k for k, v in want.items() if info.get(k) != v]
        if info.get("query_set", run.query_set) != run.query_set:
            bad.append("query_set")
        if info.get("query_root") and os.path.basename(info["query_root"]) != run.query_set:
            bad.append("query_root")
        if run.seeds and info.get("seeds") and sorted(info["seeds"]) != sorted(run.seeds):
            bad.append("seeds")
        if info.get("sampling", "uniform") != run.sampling:
            bad.append("sampling")
        if bad:
            issues.append(f"info.json disagrees on {bad}")
    return ("bad" if issues else "done"), issues, metrics, empty


def table_of(name):
    """The table in a run folder's name (U5.<QT>.<config>.<TABLE>.<COL>[.QCV|.QALL|.QWEB]), or None."""
    suffixes = "|".join(re.escape(s) for s, _ in QUERY_SETS.values() if s)
    m = re.search(r"\.(" + "|".join(TABLES) + r")\.[A-Z]+(" + suffixes + r")?$", name)
    return m.group(1) if m else None


def check_runs(runs, topic_ids, query_content, folder_content, show_missing):
    """One line per (table, query set); returns {run name: per-seed metrics} for the sanity section."""
    groups = defaultdict(list)
    for run in runs:
        groups[(run.label, run.query_set)].append(run)
    results, empty = {}, {}
    old_info = 0
    for (table, query_set), group in groups.items():
        states = defaultdict(list)
        for run in group:
            state, issues, metrics, n_empty = check_run(run, topic_ids, query_content, folder_content)
            states[state].append((run, issues))
            if metrics:
                results[run.name] = metrics
            if n_empty:
                empty[run.name] = n_empty
            info = load_json(os.path.join(RUNS, run.name, "info.json"), {}) if state != "missing" else {}
            old_info += bool(info) and "query_set" not in info
        n_done = len(states["done"])
        parts = [f"{n_done:>3}/{len(group)} done"]
        parts += [f"{len(states[s])} {s}" for s in ("partial", "missing", "bad") if states[s]]
        status = "bad" if states["bad"] else "ok" if n_done == len(group) else "todo"
        seeds = sorted({len(r.seeds) if r.seeds else 1 for r in group})
        say(status, f"{table:<11}{query_set:<8}{', '.join(parts)} | seeds per run {seeds}")
        for run, issues in states["bad"][:5]:
            say("info", f"  {run.name}: {'; '.join(issues[:3])}{' ...' if len(issues) > 3 else ''}")
        if len(states["bad"]) > 5:
            say("info", f"  ... and {len(states['bad']) - 5} more")
        if show_missing:
            for run, issues in states["partial"] + states["missing"]:
                say("info", f"  missing: {run.name}" + (f" ({issues[0]})" if issues else ""))
    expected = {r.name for r in runs}
    # K5 has FLEV only: with FLEV checked, a K5 folder no expected run explains is a leftover too.
    checked = {"U5": {r.table for r in runs if r.prefix == "U5"}, "K5": {"FLEV"} & {r.table for r in runs}}
    unknown = sorted(d for prefix, tables in checked.items() for d in os.listdir(RUNS)
                     if d.startswith(prefix + ".") and d not in expected and table_of(d) in tables | {None})
    if unknown:
        say("bad", f"{len(unknown)} run folders that no checked table makes (renamed or leftover runs): {unknown[:4]}")
    if empty:
        say("info", f"{len(empty)} runs rank nothing for some topics (scored 0; topic x seed counts): "
                    + ", ".join(f"{n} {k}" for n, k in sorted(((v, k) for k, v in empty.items()), reverse=True)[:4])
                    + (" ..." if len(empty) > 4 else ""))
    if old_info:
        say("info", f"{old_info} info.json written by an older runner (no query_set field; names and metrics checked)")
    return results


# ---------------------------------------------------------------------------
# sanity
# ---------------------------------------------------------------------------

def fingerprint(per_seed, topic_ids):
    return tuple(round(m[t][k], 10) for s in sorted(per_seed, key=str) for m in [per_seed[s]]
                 for t in topic_ids for k in FINGERPRINT_METRICS)


def check_sanity(results, runs, topic_ids):
    config = {r.name: r.config for r in runs}
    by_print = defaultdict(list)
    for name, per_seed in results.items():
        by_print[fingerprint(per_seed, topic_ids)].append(name)
    twins = [names for names in by_print.values() if len(names) > 1]
    # Known: the expansion cut off on a ColBERT-only row, within one sampling (descriptions grounded in two
    # different samples must still differ there).
    known = [names for names in twins if {config[n] for n in names} <= COLBERT_ONLY
             and len({n.split(".", 1)[0] for n in names}) == 1]
    unknown = [names for names in twins if names not in known]
    say("bad" if unknown else "ok", f"identical runs: {len(unknown)} groups of different runs with the same "
        f"{'/'.join(FINGERPRINT_METRICS)} on every topic and seed"
        + (f" (plus {len(known)} on the ColBERT-only rows, where the expansion is cut off at 32 query tokens)"
           if known else ""))
    for names in unknown[:8]:
        say("info", f"  {' == '.join(names)}")
    k5 = [r for r in runs if r.prefix != "U5" and r.name in results]
    if k5:
        prints = {name: fingerprint(per_seed, topic_ids) for name, per_seed in results.items()}
        same = [r.name for r in k5 if prints.get("U5" + r.name[2:]) == prints[r.name]]
        say("bad" if same else "ok", f"K5 vs U5: {len(same)} of {len(k5)} K5 runs identical to their U5 counterpart"
            + (f" (the uneven descriptions never reached the index?) {same[:4]}" if same else ""))
    seeded = {r.name for r in runs if r.seeds and len(r.seeds) > 1}
    flat = [n for n, per_seed in results.items() if n in seeded and len(per_seed) > 1
            and len({fingerprint({s: m}, topic_ids) for s, m in per_seed.items()}) == 1]
    say("bad" if flat else "ok", f"seeded runs whose seeds all score alike: {len(flat)}" + (f" {flat[:4]}" if flat else ""))


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

# report -> (the command that writes it, the scripts whose code it depends on)
REPORTS = {
    **{f"tables_luna_{qt}.tex": ("python3 -m src.dspy_experiments.build_luna_tables --preview", ["build_luna_tables"])
       for qt in QT_TAGS},
    "tables_luna_flevk5.tex": ("python3 -m src.dspy_experiments.build_luna_tables --preview", ["build_luna_tables"]),
    "query_sets_opt_cv_vs_hw.md": ("python3 -m src.dspy_experiments.compare_query_sets",
                                   ["build_luna_tables", "compare_query_sets"]),
    "query_sets_opt_all_vs_hw.md": ("python3 -m src.dspy_experiments.compare_query_sets --a opt_all",
                                    ["build_luna_tables", "compare_query_sets"]),
    "folder_sides_decision.md": ("python3 -m src.dspy_experiments.compare_folder_sides",
                                 ["build_luna_tables", "compare_query_sets", "compare_folder_sides"]),
    "flev_uneven_vs_uniform.md": ("python3 -m src.dspy_experiments.compare_flev_sampling",
                                  ["build_luna_tables", "compare_query_sets", "compare_folder_sides",
                                   "compare_flev_sampling"]),
    "query_sets_web_vs_hw.md": ("python3 -m src.dspy_experiments.compare_query_sets --a web",
                                ["build_luna_tables", "compare_query_sets"]),
    "web_decision.md": ("python3 -m src.dspy_experiments.compare_web",
                        ["build_luna_tables", "compare_query_sets", "compare_folder_sides", "compare_web"]),
}
UNEVEN_REPORTS = {"flev_uneven_vs_uniform.md", "tables_luna_flevk5.tex"}  # expected only once K5 runs exist
WEB_REPORTS = {"query_sets_web_vs_hw.md", "web_decision.md"}  # once Step 9 runs exist


def check_tables(results):
    def newest_metrics(names):
        paths = [os.path.join(RUNS, n, f) for n in names for f in os.listdir(os.path.join(RUNS, n))
                 if f.endswith("_TopicsFolderMetrics.json")]
        return max((mtime(p) for p in paths), default=None)

    newest_all = newest_metrics(results)
    newest_u5 = newest_metrics([n for n in results if n.startswith("U5.")])  # what the U5-only reports read
    say("info", f"newest metrics file: {stamp(newest_all)}")
    k5_runs = any(not n.startswith("U5.") for n in results)
    web_runs = any(n.endswith(QUERY_SETS["web"][0]) or table_of(n) == "FW" for n in results)
    for name, (command, scripts) in REPORTS.items():
        if (name in UNEVEN_REPORTS and not k5_runs) or (name in WEB_REPORTS and not web_runs):
            continue
        newest = newest_all if name.endswith(".tex") or name in UNEVEN_REPORTS else newest_u5
        path = os.path.join(RUNS, name)
        code = max(mtime(os.path.join(PROJECT_ROOT, "src", "dspy_experiments", f"{m}.py")) for m in scripts)
        if not os.path.isfile(path):
            say("todo", f"{name:<30}not written | {command}")
        elif newest and mtime(path) < newest:
            say("todo", f"{name:<30}{stamp(mtime(path))}, older than the runs | {command}")
        elif mtime(path) < code:
            say("todo", f"{name:<30}{stamp(mtime(path))}, older than its code ({stamp(code)}) | {command}")
        else:
            say("ok", f"{name:<30}{stamp(mtime(path))}")


# ---------------------------------------------------------------------------
# reproduce
# ---------------------------------------------------------------------------

def read_ranking(path):
    lists = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            topic, folder = line.split("\t")[:2]
            lists[topic].append(folder)
    return lists


def reproduce(args, topic_ids):
    out = os.path.abspath(args.scratch or tempfile.mkdtemp(prefix="luna_reproduce_"))
    cmd = [sys.executable, "-m", "src.dspy_experiments.running_experiments",
           "--query-types", *args.repro_query_types, "--tables", *args.repro_tables,
           f"--configs={','.join(args.repro_configs)}", "--seeds", *map(str, args.repro_seeds),
           "--query-set", *args.repro_sets, "--out", out]
    log_path = os.path.join(out, "reproduce.log")
    print(f"$ {' '.join(cmd)}\n  log: {log_path}", flush=True)
    os.makedirs(out, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        code = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    if code:
        with open(log_path, encoding="utf-8") as f:
            tail = f.read()[-2000:]
        say("bad", f"running_experiments exited with {code}; end of the log:\n{tail}")
        return
    pairs = same = 0
    for path in sorted(glob.glob(os.path.join(out, "U5.*", "*_TopicsFolderMetrics.json"))):
        name, fname = path.split(os.sep)[-2:]
        stored_path = os.path.join(RUNS, name, fname)
        if not os.path.isfile(stored_path):
            say("info", f"{name}/{fname}: no stored run to compare with")
            continue
        pairs += 1
        new, old = load_json(path, {}), load_json(stored_path, {})
        diff = max(abs(new.get(t, EMPTY).get(k, 0.0) - old.get(t, EMPTY).get(k, 0.0))
                   for t in topic_ids for k in set(new.get(t, EMPTY)) | set(old.get(t, EMPTY)))
        rank_new = read_ranking(os.path.join(out, name, "runs", fname.replace("_TopicsFolderMetrics.json", ".tsv")))
        rank_old = read_ranking(os.path.join(RUNS, name, "runs", fname.replace("_TopicsFolderMetrics.json", ".tsv")))
        moved = sum(rank_new.get(t) != rank_old.get(t) for t in topic_ids)
        if diff < 1e-9 and not moved:
            same += 1
        else:
            say("bad", f"{name}/{fname}: max metric difference {diff:.2e}, {moved}/45 topics ranked differently (top 20)")
    say("bad" if same < pairs or not pairs else "ok",
        f"reproduced {same}/{pairs} (run, seed) pairs exactly with today's code (scratch: {out})")


# ---------------------------------------------------------------------------

def config_list(value):
    configs = [c.strip() for c in value.split(",") if c.strip()]
    unknown = [c for c in configs if c not in CONFIGS]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown configs {unknown}; choices: {','.join(CONFIGS)}")
    return configs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections", nargs="+", default=SECTIONS, choices=SECTIONS)
    ap.add_argument("--tables", nargs="+", default=DEFAULT_TABLES, type=str.upper, choices=list(TABLES))
    ap.add_argument("--missing", action="store_true", help="list every run still to make")
    ap.add_argument("--reproduce", action="store_true", help="rerun a few (run, seed) pairs and compare (GPU, minutes)")
    ap.add_argument("--repro-tables", nargs="+", default=REPRO_DEFAULTS["tables"], type=str.upper, choices=list(TABLES))
    ap.add_argument("--repro-sets", nargs="+", default=REPRO_DEFAULTS["sets"], choices=list(QUERY_SETS))
    ap.add_argument("--repro-query-types", nargs="+", default=REPRO_DEFAULTS["query_types"], choices=list(QT_TAGS))
    ap.add_argument("--repro-configs", type=config_list, default=REPRO_DEFAULTS["configs"],
                    help="comma-separated, written as --repro-configs=... since the ALLFL names start with '-'")
    ap.add_argument("--repro-seeds", nargs="+", type=int, default=None,
                    help="default: the first seed and the last (the hw evidence seeds added last)")
    ap.add_argument("--scratch", default=None, help="where --reproduce writes (default: a new temp directory)")
    args = ap.parse_args()

    seeds = random_seed_list()
    topics = load_topics()
    topic_ids = [t["ID"] for t in topics]
    if args.reproduce:
        args.repro_seeds = args.repro_seeds or [seeds[0], seeds[-1]]
        heading("reproduce")
        reproduce(args, topic_ids)
        raise SystemExit(1 if problems else 0)

    heading("gen: inputs and generated text")
    splits = check_folds(topic_ids)
    check_programs()
    check_web_notes()
    query_content = check_query_sets(topics, splits) if splits else {}
    folder_content, evidence = check_folder_sets(len(load_folders()), seeds)
    uneven_content, uneven_seeds = check_uneven_evidence(len(load_folders()), seeds)
    folder_content.update(uneven_content)

    results, runs = {}, []
    if {"runs", "sanity", "tables"} & set(args.sections):
        runs = expected_runs(args.tables, seeds, evidence)
        if "FLEV" in args.tables:
            runs += expected_runs(["FLEV"], seeds, {"FLEV": uneven_seeds}, SAMPLINGS["uneven"])
        heading(f"runs: {' '.join(args.tables)} x query sets {' '.join(QUERY_SETS)} ({len(seeds)} seeds)"
                + (", and FLEV under the uneven sample (K5)" if "FLEV" in args.tables else ""))
        for table in args.tables:
            if table in PER_SEED_TABLES and not evidence.get(table):
                say("todo", f"{table}: no evidence descriptions yet, so no runs expected")
        if "FLEV" in args.tables and not uneven_seeds:
            say("todo", "K5 FLEV: no evidence descriptions on the uneven sample yet, so no runs expected")
        results = check_runs(runs, topic_ids, query_content, folder_content, args.missing)
    if "sanity" in args.sections:
        heading("sanity")
        check_sanity(results, runs, topic_ids)
    if "tables" in args.sections:
        heading("tables and reports")
        check_tables(results)
    print(f"\n{len(problems)} problems" if problems else "\nno problems")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
