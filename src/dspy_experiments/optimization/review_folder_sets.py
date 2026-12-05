"""Step 6: read the folder side of each description set (hw, opt_cv A and B, opt_all) before any run.

Nothing here calls an LLM or builds an index. Writes data/llm_calls_luna/review/folders.md:
  summary       per description set: folders present and valid, the program that wrote them, the checks
                they passed, paragraph length (words), related concepts, how many open with "This folder
                contains", how many would pass Step 2's ok_folder, how many state a number the catalogue
                entry does not have (years aside; in hw, 200/1336, mostly context such as "AI-5", so compare
                each set's rate with hw's and read the flagged ones in the side by side), and how
                close the concepts are to hw's and, for opt_cv, between A and B (Jaccard, mean over folders)
  side by side  for the chosen folders: the catalogue entry, then every set's paragraph and concepts
The questions to ask while reading: is the optimized description more specific about the subject than
hw's? Does it avoid invented incidents, numbers and names? Do opt_cv's A and B read alike?

Default folders: every DEF 19 folder, plus --sample others drawn at random (fixed --sample-seed).

Usage (project root):
  python3 -m src.dspy_experiments.optimization.review_folder_sets
  python3 -m src.dspy_experiments.optimization.review_folder_sets --folders B99990106 M99990161 --sample 0
"""
import argparse
import os
import random
import re
import statistics
from types import SimpleNamespace

from src.dspy_experiments.common import LUNA_ROOT, folder_desc_path, load_folders, load_json, log
from src.dspy_experiments.signatures import ok_folder

REVIEW_DIR = os.path.join(LUNA_ROOT, "review")
# description set -> its file (opt_cv has one per fold program)
SETS = {"hw": folder_desc_path(os.path.join(LUNA_ROOT, "hw")),
        "opt_cv/A": folder_desc_path(os.path.join(LUNA_ROOT, "opt_cv"), "A"),
        "opt_cv/B": folder_desc_path(os.path.join(LUNA_ROOT, "opt_cv"), "B"),
        "opt_all": folder_desc_path(os.path.join(LUNA_ROOT, "opt_all"))}
USED_FOR = {"hw": "FLAUG, every topic", "opt_cv/A": "FLOPTCV, the fold B topics",
            "opt_cv/B": "FLOPTCV, the fold A topics", "opt_all": "FLOPTALL, every topic (in-sample)"}
YEAR = re.compile(r"^(18|19|20)\d\d$")


def words(text):
    return len((text or "").split())


def concepts(entry):
    return {c.strip().lower() for c in entry["parsed"].get("related_concepts") or [] if c.strip()}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def new_numbers(entry):
    """Numbers in the paragraph that the catalogue entry does not have, years aside."""
    known = set(re.findall(r"\d+", " ".join(str(v) for v in entry["fields"].values() if v)))
    return {n for n in re.findall(r"\d+", entry["parsed"].get("core_themes") or "") if n not in known and not YEAR.match(n)}


def passes_step2(entry):
    p = entry["parsed"]
    return bool(ok_folder(None, SimpleNamespace(core_themes=p.get("core_themes") or "",
                                                related_concepts=p.get("related_concepts") or [])))


def overlap(a, b):
    """Mean Jaccard of two sets' concept lists over the folders valid in both."""
    both = [fid for fid, e in a.items() if e.get("valid") and b.get(fid, {}).get("valid")]
    return f"{statistics.mean(jaccard(concepts(a[fid]), concepts(b[fid])) for fid in both):.2f}" if both else ""


def summary(sets, n_folders):
    rows = ["| set | used for | folders valid | program | checks | words (min / median / max) | concepts | "
            "\"This folder contains\" | passes Step 2 ok_folder | states a new number | concepts vs hw | A vs B |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, (meta, folders) in sets.items():
        valid = [e for e in folders.values() if e.get("valid")]
        if not valid:
            rows.append(f"| {name} | {USED_FOR[name]} | 0/{n_folders} | | | | | | | | | |")
            continue
        w = sorted(words(e["parsed"]["core_themes"]) for e in valid)
        share = lambda pred: f"{sum(map(pred, valid))}/{len(valid)}"  # noqa: E731
        vs = lambda other: "" if other not in sets or other == name else overlap(folders, sets[other][1])  # noqa: E731
        rows.append(f"| {name} | {USED_FOR[name]} | {len(valid)}/{n_folders} | "
                    f"{', '.join(sorted({e.get('program', '?') for e in folders.values()}))} | "
                    f"{meta.get('checks', 'step2')} | {w[0]} / {w[len(w) // 2]} / {w[-1]} | "
                    f"{statistics.mean(len(concepts(e)) for e in valid):.1f} | "
                    f"{share(lambda e: e['parsed']['core_themes'].startswith('This folder contains'))} | "
                    f"{share(passes_step2)} | {share(lambda e: bool(new_numbers(e)))} | {vs('hw')} | "
                    f"{vs('opt_cv/B') if name == 'opt_cv/A' else ''} |")
    return rows


def side_by_side(fid, sets, catalogue):
    f = catalogue[fid]
    out = [f"## {fid}: {f.get('label')}", "",
           f"SNC `{f.get('snc')}` ({f.get('label_parent_expanded')}), {f.get('date')} to {f.get('endDate')}, "
           f"box {f.get('box')}", ""]
    scope = f.get("raw_scope") or f.get("scope_truncated")
    if scope and str(scope).lower() != "nan":
        out += [f"Scope note: {scope}", ""]
    for name, (_, folders) in sets.items():
        e = folders.get(fid)
        if e is None:
            out += [f"**{name}**: not generated", ""]
            continue
        p = e["parsed"]
        flags = [f"{words(p.get('core_themes'))} words", f"{len(concepts(e))} concepts",
                 "valid" if e.get("valid") else "INVALID (plain label used)"]
        if new_numbers(e):
            flags.append(f"new numbers {sorted(new_numbers(e))}")
        out += [f"**{name}** ({e.get('program')}; {', '.join(flags)})", "", p.get("core_themes") or "", "",
                f"*concepts:* {', '.join(p.get('related_concepts') or [])}", ""]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folders", nargs="+", default=None, help="folder IDs to read (default: every DEF 19 folder)")
    ap.add_argument("--sample", type=int, default=5, help="random folders added to the reading list")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(REVIEW_DIR, "folders.md"))
    args = ap.parse_args()

    catalogue = load_folders()
    sets = {}
    for name, path in SETS.items():
        data = load_json(path, None)
        if data is None:
            log(f"{name}: {os.path.relpath(path, LUNA_ROOT)} not generated yet, left out")
            continue
        sets[name] = ({k: v for k, v in data.items() if k != "folders"}, data["folders"])

    chosen = args.folders or sorted(fid for fid, f in catalogue.items() if str(f.get("snc", "")).startswith("DEF 19"))
    rest = sorted(set(catalogue) - set(chosen))
    chosen += random.Random(args.sample_seed).sample(rest, min(args.sample, len(rest)))
    unknown = [fid for fid in chosen if fid not in catalogue]
    if unknown:
        raise SystemExit(f"unknown folder IDs: {unknown}")

    lines = ["# Folder description sets", "", *summary(sets, len(catalogue)), "",
             "Concepts vs hw / A vs B: Jaccard of the lower-cased concept lists, mean over folders valid in both. "
             "A new number is one the catalogue entry does not contain, years aside.", ""]
    for fid in chosen:
        lines += side_by_side(fid, sets, catalogue)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(summary(sets, len(catalogue))))
    log(f"wrote {args.out}: summary + {len(chosen)} folders side by side")


if __name__ == "__main__":
    main()
