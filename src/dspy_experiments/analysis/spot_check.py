"""The user's spot check of the folder-text audit's hand labels (reports/analysis/reanalysis_e2b.md §5, §7).

The hand labels in day2_audit_hand.json are Claude's. The spot check has you label 20 of the same 96 texts blind,
on the same three flags as the LLM judge (signatures.AuditFolderText). It covers 5 folders × their 4 versions:
- the three folders whose FL-ev label was borderline (B99990566, E99990997, F99990854);
- one folder drawn at random with its own evidence, and one with same-SNC evidence.
Each folder's reference (classification, dates, up to 10 of its documents) is the one the judge saw. Within a
folder the 4 texts come in a fixed random order as A-D, without their version, and Claude's and the judge's labels
are never shown while you label.

  --make     (Claude ran it) writes reports/analysis/spot_check_items.json: the 20 items with their references and
             texts, and spot_check_sheet.md, the same items to read in an editor
  --label    you: walks through the items not yet labelled, saving every answer to spot_check_user.json; stop
             with q at any prompt and run it again to continue; --redo S07 relabels one item
  --report   your labels against Claude's and the judge's -> reports/analysis/spot_check.md

--label and --report use the standard library only, so any python3 runs them.

Usage (project root):
  python3 -m src.dspy_experiments.analysis.spot_check --label
  python3 -m src.dspy_experiments.analysis.spot_check --report
"""
import argparse
import json
import os
import random
import shutil
import textwrap
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "reports", "analysis")
ITEMS = os.path.join(OUT, "spot_check_items.json")
USER = os.path.join(OUT, "spot_check_user.json")
SHEET = os.path.join(OUT, "spot_check_sheet.md")
REPORT = os.path.join(OUT, "spot_check.md")
HAND = os.path.join(OUT, "day2_audit_hand.json")
JUDGE = os.path.join(ROOT, "data", "llm_calls_luna", "review", "audit_seed1.json")
BORDERLINE = ["B99990566", "E99990997", "F99990854"]   # FL-ev labels Claude was least sure of (reanalysis_e2b §5)
EXTRA_SOURCES = ["own", "same_snc"]                     # one more folder of each, at random
VERSIONS = ["FL-aug", "FW", "FL-ev", "FL-ev+web"]
FLAGS = ["wrong_era_or_place", "unsupported_specifics", "generic_filler"]
KEYS = {"w": "wrong_era_or_place", "u": "unsupported_specifics", "g": "generic_filler"}
VERDICTS = {"wrong_era_or_place": "wrong era/place", "unsupported_specifics": "unsupported specifics",
            "generic_filler": "generic filler", None: "faithful"}
GUIDE = """\
How to label (the judge's own definitions, signatures.AuditFolderText). Judge what the text says the folder contains
or is about, against the folder's classification and its documents (a sample: up to 10). Set every flag that applies:

  w  wrong era or place: the text puts the folder's contents in a period outside the folder's dates and its
     documents' dates, or in a country or region that neither the classification nor the documents are about.
  u  unsupported specifics: the text presents specific events, people, organizations, programs, agreements, places
     or figures as the folder's contents, and neither the classification nor the documents make them likely. A
     specific is not unsupported merely because no shown document names it, but it is when it belongs to a different
     subject than the folder's documents. General background on the period, not presented as the folder's contents,
     is not a flag.
  g  generic filler: beyond restating the classification, the text says nothing that would tell this folder apart
     from any other folder with the same subject code.
  f  faithful: none of the three.

Type the letters of every flag that applies (e.g. ug), or f. The verdict is the first flag set in the order w, u, g.
A note is optional: the phrase behind each flag helps the comparison. Commands at any prompt: r reprints the folder,
s skips this text, q saves and quits."""


def load(path, default):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def verdict(flags):
    return VERDICTS[next((k for k in FLAGS if k in flags), None)]


# ---------------------------------------------------------------- --make (needs the project's environment)
def make():
    from src.dspy_experiments.analysis.audit import load_items, load_versions, reference, text_of
    from src.dspy_experiments.common import load_folders
    versions, folders = load_versions(), load_folders()
    items, by_folder = load_items()
    hand = load(HAND, {})
    rng = random.Random(0)
    chosen = list(BORDERLINE)
    for source in EXTRA_SOURCES:
        pool = sorted(f for f in hand if f not in chosen and versions["FL-ev+web"][f].get("evidence_source") == source)
        chosen.append(rng.choice(pool))
    out, n = [], 0
    for fid in chosen:
        ref = reference(fid, folders[fid], items, by_folder, versions)
        order = rng.sample(VERSIONS, len(VERSIONS))
        texts = []
        for letter, v in zip("ABCD", order):
            n += 1
            texts.append({"id": f"S{n:02d}", "letter": letter, "version": v, "text": text_of(versions[v][fid])})
        out.append({"folder": fid, "evidence_source": versions["FL-ev+web"][fid].get("evidence_source"),
                    "borderline": fid in BORDERLINE,
                    "reference": {k: ref[k] for k in ("folder_label", "meaning", "scope_note", "dates", "documents")},
                    "texts": texts})
    save(ITEMS, {"generated_at": datetime.now().isoformat(timespec="seconds"), "seed": 1,
                 "note": "version is kept here for --report; --label never shows it", "folders": out})
    lines = ["# Folder-text spot check: the 20 texts", "",
             "Generated by `src/dspy_experiments/analysis/spot_check.py --make`. For reading only: label with "
             "`python3 -m src.dspy_experiments.analysis.spot_check --label`. Versions are hidden.", "", "```",
             GUIDE, "```", ""]
    for i, f in enumerate(out, 1):
        r = f["reference"]
        lines += [f"## Folder {i}: {r['folder_label']}", "", f"- meaning: {r['meaning']}",
                  f"- scope note: {r['scope_note']}", f"- dates: {r['dates']}", "", "Documents:", ""]
        lines += [f"{k}. {d}" for k, d in enumerate(r["documents"], 1)] + [""]
        for t in f["texts"]:
            lines += [f"### {t['id']} (text {t['letter']})", "", t["text"].replace("\n", "\n\n"), ""]
    with open(SHEET, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {os.path.relpath(ITEMS, ROOT)} and {os.path.relpath(SHEET, ROOT)}: {n} texts, folders {chosen}")


# ---------------------------------------------------------------- --label (standard library only)
def wrap(text, indent="  "):
    width = min(shutil.get_terminal_size((110, 40)).columns, 120) - 2
    return "\n".join(textwrap.fill(p, width, initial_indent=indent, subsequent_indent=indent)
                     for p in str(text).split("\n") if p.strip())


def show_folder(i, n, f):
    r = f["reference"]
    print("\n" + "=" * 100)
    print(f"FOLDER {i}/{n}: {r['folder_label']}")
    print(wrap(f"meaning: {r['meaning']}"))
    print(wrap(f"scope note: {r['scope_note']}"))
    print(wrap(f"dates: {r['dates']}"))
    print("  documents (a sample of the folder's own):")
    for k, d in enumerate(r["documents"], 1):
        print(wrap(f"{k:>2}. {d}", "    "))
    print("=" * 100)


def ask(prompt):
    try:
        return input(prompt).strip()
    except EOFError:
        return "q"


def label(redo):
    data = load(ITEMS, None)
    if data is None:
        raise SystemExit(f"{ITEMS} is missing: run --make first")
    user = load(USER, {})
    if redo:
        user.pop(redo, None)
    folders = data["folders"]
    total = sum(len(f["texts"]) for f in folders)
    print(GUIDE)
    for i, f in enumerate(folders, 1):
        todo = [t for t in f["texts"] if t["id"] not in user]
        if not todo:
            continue
        show_folder(i, len(folders), f)
        for t in todo:
            while True:
                print(f"\n--- {t['id']} (folder {i}, text {t['letter']}; {len(user)}/{total} labelled) ---")
                print(wrap(t["text"]))
                answer = ask("\nflags [w u g, e.g. ug | f faithful | r reprint folder | s skip | q quit] > ").lower()
                if answer == "q":
                    save(USER, user)
                    print(f"saved {len(user)}/{total} to {os.path.relpath(USER, ROOT)}; run --label again to continue")
                    return
                if answer == "r":
                    show_folder(i, len(folders), f)
                    continue
                if answer == "s":
                    break
                letters = set(answer.replace(" ", "").replace(",", ""))
                if not letters or not (letters <= set(KEYS) or letters == {"f"}):
                    print("  type f, or any of w u g (e.g. ug)")
                    continue
                flags = [] if letters == {"f"} else [KEYS[k] for k in "wug" if k in letters]
                note = ask(f"  {verdict(flags)}. note (optional, Enter to skip) > ")
                if note.lower() == "q":
                    note = ""
                user[t["id"]] = {"flags": flags, "note": note, "at": datetime.now().isoformat(timespec="seconds")}
                save(USER, user)
                break
    left = total - len(user)
    print(f"\n{len(user)}/{total} labelled" + (f" ({left} skipped: run --label again)" if left else
                                               ". Done: run --report"))


# ---------------------------------------------------------------- --report (standard library only)
def kappa(a, b):
    cats = sorted(set(a) | set(b), key=str)
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def report():
    data, user = load(ITEMS, None), load(USER, {})
    if data is None or not user:
        raise SystemExit("nothing to report: run --label first")
    hand, judge = load(HAND, {}), load(JUDGE, {}).get("labels", {})
    rows = []
    for f in data["folders"]:
        for t in f["texts"]:
            if t["id"] in user:
                rows.append((f, t, user[t["id"]]["flags"], hand[f["folder"]][t["version"]]["flags"],
                             judge[f"{f['folder']}|{t['version']}"]["flags"]))
    n = len(rows)
    pairs = {"you vs Claude": (2, 3), "you vs judge": (2, 4), "Claude vs judge": (3, 4)}
    agree = []
    for k in FLAGS:
        line = [VERDICTS[k]] + [f"{sum(k in r[i] for r in rows)}/{n}" for i in (2, 3, 4)]
        for i, j in pairs.values():
            a, b = [k in r[i] for r in rows], [k in r[j] for r in rows]
            line.append(f"{sum(x == y for x, y in zip(a, b)) / n:.0%}, κ {kappa(a, b):+.2f}")
        agree.append(line)
    line = ["verdict", "", "", ""]
    for i, j in pairs.values():
        a, b = [verdict(r[i]) for r in rows], [verdict(r[j]) for r in rows]
        line.append(f"{sum(x == y for x, y in zip(a, b)) / n:.0%}, κ {kappa(a, b):+.2f}")
    agree.append(line)
    per_version = []
    for v in VERSIONS:
        mine = [r for r in rows if r[1]["version"] == v]
        if mine:
            per_version.append([v, len(mine), sum(verdict(r[2]) == verdict(r[3]) for r in mine),
                                sum(verdict(r[2]) == verdict(r[4]) for r in mine)])
    items = [[t["id"] + (" **borderline**" if f["borderline"] and t["version"] == "FL-ev" else ""), f["folder"],
              f["evidence_source"], t["version"], verdict(u), verdict(h), verdict(j),
              (user[t["id"]]["note"] or "").replace("|", "/"),
              hand[f["folder"]][t["version"]]["note"].replace("|", "/")] for f, t, u, h, j in rows]
    lines = ["# Folder-text spot check: your labels against Claude's and the judge's", "",
             f"Generated by `src/dspy_experiments/analysis/spot_check.py --report`. {n} of "
             f"{sum(len(f['texts']) for f in data['folders'])} texts labelled. Claude's labels: "
             "`day2_audit_hand.json`; the judge's: `data/llm_calls_luna/review/audit_seed1.json`. Agreement = share of "
             "texts where the two agree on the flag (or verdict); Cohen's κ. With 20 texts a κ is rough: read the "
             "disagreements.", "", "## Agreement", ""]
    lines += table(["flag", "you", "Claude", "judge", *pairs], agree)
    lines += ["", "Verdicts agreeing, per version:", ""]
    lines += table(["version", "texts", "you = Claude", "you = judge"], per_version)
    lines += ["", "## Every text", "", "Verdicts; notes are yours and Claude's.", ""]
    lines += table(["item", "folder", "evidence", "version", "you", "Claude", "judge", "your note", "Claude's note"],
                   items)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[:lines.index("## Every text")]))
    print(f"wrote {os.path.relpath(REPORT, ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--label", action="store_true")
    ap.add_argument("--redo", metavar="ITEM", help="with --label: relabel this item (e.g. S07)")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if not (args.make or args.label or args.report):
        ap.print_help()
    if args.make:
        make()
    if args.label:
        label(args.redo)
    if args.report:
        report()


if __name__ == "__main__":
    main()
