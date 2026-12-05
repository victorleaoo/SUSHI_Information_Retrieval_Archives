"""Step 6: read the query side of each query set (hw, opt_cv, opt_all): prompts, outputs, queries.

Nothing here calls an LLM or builds an index. Writes to data/llm_calls_luna/review/:
  prompts/<arm>_<prompt>.md  the instruction, then the full messages the task model receives (as the
                             DSPy adapter renders them) for one example topic, for the hand-written
                             prompt (hw) and the optimized ones (A, B, ALL)
  <QT>.md                    per topic: the information need, then each arm's output in every query
                             set side by side, with the program that wrote it and, for Filing, the
                             codes added and dropped against hw
  summary.md                 per set, formulation and arm: valid outputs, how many of them break the
                             Step 2 format/length checks, the programs that wrote them, expansion
                             length, SNC codes shared with hw

--topic prints one topic instead: its outputs and the exact query string each retrieval column
(DOC, FL, DOCFL, CT) searches, built with run_generator's own functions (slower: it imports the
retrieval stack).

Usage (project root):
  python -m src.dspy_experiments.optimization.review_query_sets
  python -m src.dspy_experiments.optimization.review_query_sets --topic T18Eval-00012 --qt TD
"""
import argparse
import json
import os
import statistics
import sys
from collections import Counter

import dspy

from src.dspy_experiments import lm as _lm  # noqa: F401  (configures the adapter that renders prompts)
from src.dspy_experiments.common import (LUNA_ROOT, PROJECT_ROOT, QUERY_TYPE_FIELDS, build_query_text,
                                         load_json, load_topics, log)
from src.dspy_experiments.optimization.query_programs import (ARMS, instruction_of, load_program,
                                                              program_inputs, program_path, the_predictor)
from src.dspy_experiments.signatures import MEANING, ok_core_themes, ok_docs, ok_filing

SETS = ("hw", "opt_cv", "opt_all")
STEP2 = {"docs": ok_docs, "filing": ok_filing, "core_themes": ok_core_themes}
PROMPTS = ("hw", "A", "B", "ALL")
REVIEW_DIR = os.path.join(LUNA_ROOT, "review")
SUBDIRS = ("1_doc_folder_hip", "2_core_themes_and_related_concepts")
TITLES = {"docs": "HyDE docs (DOC)", "filing": "Filing (FL)", "core_themes": "Core themes (CT)"}
COLUMNS = {"DOC": "DOC", "FL": "FL", "DOCFL": "AUG"}  # retrieval column -> build_augmentation_text variant


def load_set(name):
    """{qt: {topic: merged entry of both files}}, or None if the set has not been generated."""
    root = os.path.join(LUNA_ROOT, name, "query_expansion")
    if not os.path.isdir(root):
        return None
    out = {}
    for qt in QUERY_TYPE_FIELDS:
        merged = {}
        for sub in SUBDIRS:
            for t, entry in load_json(os.path.join(root, sub, f"{qt}.json"), {"topics": {}})["topics"].items():
                merged.setdefault(t, {}).update(entry)
        out[qt] = merged
    return out


def words(text):
    return len((text or "").split())


def fence(text):
    return ["````text", text.strip(), "````", ""]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def used_for(prompt, splits):
    if prompt == "hw":
        return "query set hw, all 45 topics (Step 2)"
    if prompt == "ALL":
        return "query set opt_all, all 45 topics (it was optimized on all of them: in-sample)"
    other = "B" if prompt == "A" else "A"
    return (f"query set opt_cv, the {len(splits[prompt]['apply_to'])} fold-{other} topics "
            f"(it was optimized on the {len(splits[prompt]['train'] + splits[prompt]['val'])} fold-{prompt} topics)")


def gepa_line(arm, prompt):
    report = load_json(program_path(arm, prompt).replace(".json", "_report.json"), None)
    if report is None:
        return "Hand-written: the signature's docstring in src/dspy_experiments/signatures.py."
    c = report["chosen"]
    return (f"GEPA: budget {report['budget']} metric calls, objective `{report['objective']}`, validation "
            f"{report['seed_val_score']:.4f} (hand-written) -> {c['val_score']:.4f} (candidate {c['candidate']} "
            f"of {report['n_candidates']}, found at call {c['found_at_call']}).")


def write_prompts(splits, topics, qt):
    by_id = {t["ID"]: t for t in topics}
    example = {"hw": topics[0]["ID"], "A": splits["A"]["apply_to"][0], "B": splits["B"]["apply_to"][0],
               "ALL": topics[0]["ID"]}
    os.makedirs(os.path.join(REVIEW_DIR, "prompts"), exist_ok=True)
    for arm, (cls, _) in ARMS.items():
        for prompt in PROMPTS:
            program = cls() if prompt == "hw" else load_program(arm, prompt)
            tid = example[prompt]
            need = build_query_text(by_id[tid], QUERY_TYPE_FIELDS[qt])
            messages = dspy.settings.adapter.format(the_predictor(program).signature, demos=[],
                                                    inputs=program_inputs(arm, need))
            source = "src/dspy_experiments/signatures.py" if prompt == "hw" else \
                os.path.relpath(program_path(arm, prompt), PROJECT_ROOT)
            lines = [f"# {TITLES[arm]}: prompt {prompt}", "",
                     f"- Program: `{source}`", f"- Writes the text of: {used_for(prompt, splits)}",
                     f"- {gepa_line(arm, prompt)}",
                     "- Generation wraps the predictor in `refined()` (Refine, N=3, temperature 1.0): when an "
                     "output fails the format check, the LM is asked for advice and the retry gets it as an "
                     "extra `hint_` input. The messages below are the first attempt.", "",
                     "## Instruction", "", *fence(instruction_of(program)),
                     f"## Messages the task model receives (example topic {tid}, {qt})", ""]
            for m in messages:
                lines += [f"### {m['role']}", "", *fence(m["content"] if isinstance(m["content"], str)
                                                         else str(m["content"]))]
            path = os.path.join(REVIEW_DIR, "prompts", f"{arm}_{prompt}.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
    log(f"wrote {len(ARMS) * len(PROMPTS)} prompt files to {os.path.join(REVIEW_DIR, 'prompts')}")


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def codes_of(entry):
    return (entry or {}).get("parsed", {}).get("snc_codes", []) or []


def render_entry(arm, set_name, entry, hw_entry):
    if entry is None:
        return [f"**{set_name}**: not generated", ""]
    status = "valid" if entry.get("valid") else "**INVALID: retrieval uses the plain query**"
    lines = [f"**{set_name}** · `{entry.get('program')}` · {status}", ""]
    p = entry.get("parsed", {})
    if arm == "docs":
        lines += [f"{i}. {p.get(f'doc_{i}') or '(missing)'}" for i in (1, 2, 3)]
    elif arm == "filing":
        codes = codes_of(entry)
        lines.append("- codes: " + "; ".join(f"`{c}` {MEANING.get(c, '?')}" for c in codes))
        if set_name != "hw" and hw_entry is not None:
            hw_codes = codes_of(hw_entry)
            added = [c for c in codes if c not in hw_codes]
            dropped = [c for c in hw_codes if c not in codes]
            lines.append(f"- vs hw: added {added or '-'}, dropped {dropped or '-'}")
        lines.append("- terms: " + "; ".join(p.get("subject_terms", [])))
    else:
        lines += [p.get("core_themes") or "(missing)", "",
                  "- concepts: " + "; ".join(p.get("related_concepts", []))]
    return lines + [""]


def topic_block(t, qt, sets, fold_of):
    tid = t["ID"]
    lines = [f"## {tid} (fold {fold_of[tid]})", ""]
    lines += [f"> {line}" for line in build_query_text(t, QUERY_TYPE_FIELDS[qt]).splitlines()] + [""]
    for arm, (_, key) in ARMS.items():
        hw_entry = sets.get("hw", {}).get(qt, {}).get(tid, {}).get(key) if sets.get("hw") else None
        lines += [f"### {TITLES[arm]}", ""]
        for name, data in sets.items():
            lines += render_entry(arm, name, data[qt].get(tid, {}).get(key), hw_entry)
    return lines


def write_topics(qt, sets, topics, fold_of):
    lines = [f"# {qt}: generated query text, {' vs '.join(sets)}", "",
             "opt_cv text of a fold-A topic comes from the B prompts, and the reverse. "
             "Prompts: review/prompts/. Counts: review/summary.md.", ""]
    for t in topics:
        lines += topic_block(t, qt, sets, fold_of)
    path = os.path.join(REVIEW_DIR, f"{qt}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"wrote {path}")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def expansion_words(arm, p):
    if arm == "docs":
        return sum(words(p.get(f"doc_{i}")) for i in (1, 2, 3))
    if arm == "filing":
        return sum(words(x) for x in p.get("label_text", []) + p.get("subject_terms", []))
    return words(p.get("core_themes")) + sum(words(x) for x in p.get("related_concepts", []))


def mean(values):
    return f"{statistics.mean(values):.1f}" if values else "-"


def breaks_step2(arm, entry):
    """Whether an output breaks the Step 2 format/length check (generate_query_opt accepts it
    under --checks structural)."""
    try:
        return not STEP2[arm](None, dspy.Prediction(**json.loads(entry["raw_response"])))
    except Exception:
        return True


def write_summary(sets, topic_ids):
    lines = ["# Query sets: what was generated", "",
             "valid = used by retrieval (an invalid output means the plain query); outside Step 2 = valid "
             "outputs that break the hand-written prompts' format/length checks (ok_* in signatures.py); "
             "words = length of the text appended to the query; Jaccard = SNC codes shared with hw "
             "(mean over topics).", "",
             "| set | QT | arm | valid | outside Step 2 | programs | words | details |",
             "|---|---|---|---|---|---|---|---|"]
    for name, data in sets.items():
        for qt in QUERY_TYPE_FIELDS:
            for arm, (_, key) in ARMS.items():
                entries = {t: data[qt].get(t, {}).get(key) for t in topic_ids}
                present = {t: e for t, e in entries.items() if e is not None}
                valid = {t: e for t, e in present.items() if e.get("valid")}
                programs = Counter(e.get("program") for e in present.values())
                parsed = [e.get("parsed", {}) for e in valid.values()]
                if arm == "docs":
                    details = f"words/passage {mean([words(p.get(f'doc_{i}')) for p in parsed for i in (1, 2, 3)])}"
                elif arm == "filing":
                    details = (f"codes {mean([len(p.get('snc_codes', [])) for p in parsed])}, "
                               f"terms {mean([len(p.get('subject_terms', [])) for p in parsed])}")
                    if name != "hw" and sets.get("hw"):
                        jac = []
                        for t, e in valid.items():
                            a, b = set(codes_of(e)), set(codes_of(sets["hw"][qt].get(t, {}).get(key)))
                            if a | b:
                                jac.append(len(a & b) / len(a | b))
                        details += f", Jaccard {statistics.mean(jac):.2f}" if jac else ", Jaccard -"
                else:
                    details = (f"theme words {mean([words(p.get('core_themes')) for p in parsed])}, "
                               f"concepts {mean([len(p.get('related_concepts', [])) for p in parsed])}")
                prog = ", ".join(f"{k} {v}" for k, v in sorted(programs.items(), key=str))
                outside = sum(breaks_step2(arm, e) for e in valid.values())
                lines.append(f"| {name} | {qt} | {arm} | {len(valid)}/{len(topic_ids)} | {outside} | {prog} | "
                             f"{mean([expansion_words(arm, p) for p in parsed])} | {details} |")
    path = os.path.join(REVIEW_DIR, "summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log(f"wrote {path}")


# ---------------------------------------------------------------------------
# One topic, with the query strings
# ---------------------------------------------------------------------------

def print_topic(t, qt, sets, fold_of):
    print("\n".join(topic_block(t, qt, sets, fold_of)))
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))  # run_generator uses bare imports
    from run_generator import RunGenerator, build_augmentation_text, build_core_themes_augmentation_text

    base = RunGenerator.base_query(t, qt)
    print(f"### Query strings searched ({qt})\n\nplain (BASE): {base}\n")
    for name, data in sets.items():
        entry = data[qt].get(t["ID"], {})
        # as running_experiments.Engine._valid_arms: an invalid output falls back to the plain query
        entry = {k: v for k, v in entry.items() if not isinstance(v, dict) or v.get("valid", True)}
        texts = {col: build_augmentation_text(entry, variant) for col, variant in COLUMNS.items()}
        texts["CT"] = build_core_themes_augmentation_text(entry)
        for col, aug in texts.items():
            query = f"{base}. {aug}".strip() if aug else f"{base}   (no valid text: the plain query)"
            print(f"[{name} {col}] {query}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qt", default="TD", choices=list(QUERY_TYPE_FIELDS),
                    help="formulation of the example prompt and of --topic (default TD)")
    ap.add_argument("--topic", help="print this topic with its query strings instead of writing files")
    ap.add_argument("--no-prompts", action="store_true", help="skip review/prompts/")
    args = ap.parse_args()

    splits = load_json(os.path.join(LUNA_ROOT, "folds.json"), None)["splits"]
    fold_of = {**{t: "A" for t in splits["A"]["train"] + splits["A"]["val"]},
               **{t: "B" for t in splits["B"]["train"] + splits["B"]["val"]}}
    topics = load_topics()
    sets = {name: data for name in SETS if (data := load_set(name)) is not None}
    log(f"query sets found: {', '.join(sets)}; not generated yet: {', '.join(s for s in SETS if s not in sets) or '-'}")

    if args.topic:
        t = next((t for t in topics if t["ID"] == args.topic), None)
        if t is None:
            raise SystemExit(f"unknown topic {args.topic}")
        print_topic(t, args.qt, sets, fold_of)
        return
    os.makedirs(REVIEW_DIR, exist_ok=True)
    if not args.no_prompts:
        write_prompts(splits, topics, args.qt)
    for qt in QUERY_TYPE_FIELDS:
        write_topics(qt, sets, topics, fold_of)
    write_summary(sets, [t["ID"] for t in topics])


if __name__ == "__main__":
    main()
