"""
handbook.py
-----------
Entries of the State Department's Records Classification Handbooks (1963 and 1965 editions, NARA's copies in
data/folders_metadata/snc_files/) for the collection's 378 SNC codes: the text the Filing-with-handbook arm (query
set QHB) puts next to each code (reports/handbook_fl_commands.md).

Which edition: the 1965 one when the code's folders have a `label1965`, else the 1963 one when they have a
`label1963` (each edition is for its own period; no code mixes them). The entry is found by that label (the
title in the handbook), within the pages of the code's category, not by the code: the OCR often drops the code's
number, and some codes were renumbered between editions. A category code (POL, SCI) gets the category's
"Instructions" paragraph.

The 58 codes with neither label (FL builds their meaning from folder labels) are looked up by code instead, in
1965 then 1963; those matches are used only once approved (`approved: true` in the entries file, set after
reading reports/handbook_code_entries_review.md).

    python3 -m src.dspy_experiments.handbook extract    # -> data/folders_metadata/snc_handbook_entries.json
                                                        #    + reports/handbook_code_entries_review.md
    python3 -m src.dspy_experiments.handbook approve CODE [CODE ...]   # code-matched entries to use
    python3 -m src.dspy_experiments.handbook reject CODE [CODE ...]    # entries to leave out
    python3 -m src.dspy_experiments.handbook show                      # the code_list the prompt gets
    python3 -m src.dspy_experiments.handbook report                    # -> reports/handbook_fl.md

ENTRIES holds {"codes": {code: record}, "categories": {category: record}}: the second for the categories that
have codes in the collection but no folder of their own (V, PS, PPT), whose instructions get a line each.
"""

import argparse
import collections
import difflib
import json
import os
import re
import sys

from src.dspy_experiments.signatures import MEANING

PDF = "data/folders_metadata/snc_files/records-classification-handbook-{}.pdf"
PAGES = "data/folders_metadata/snc_files/handbook_{}_pages.json"      # pypdf text per page (OCR layer)
FOLDERS = "data/folders_metadata/FoldersV1.3.json"
ENTRIES = "data/folders_metadata/snc_handbook_entries.json"
REVIEW = "reports/handbook_code_entries_review.md"
EDITIONS = ("1965", "1963")
MAX_WORDS = 120          # an entry is cut here (a few run long where the OCR merged two columns)
MIN_RATIO = 0.8          # title similarity for a label match

_HEADER = re.compile(r"RECORDS\s*CLASS|HANDBOOK|\(p\.?\s*\d|\(p\.\S{0,4}$|^\d{1,2}/\d{1,2}/\d{2}$|TL\s*:\s*RC|"
                     r"^[A-Z]{1,5}\s*[-–]\s*[A-Z&., ()]+$", re.I)
_CODE_LINE = re.compile(r"^(\d{1,2}(?:\s*-\s*\d{1,2})?)(?:\s+(.*))?$")
_INNER_CODE = re.compile(r"\s(?=\d{1,2}(?:-\d{1,2})?\s+[A-Z][A-Za-z]+\b)")   # a second column's code mid-line
_CONTD = re.compile(r"\(\s*c[ao]n?[t1l]?\s*'?\s*d\s*\)", re.I)          # (Cont'd), OCR'd (Cant' d), (cont1d)
_STOP_PAGES = re.compile(r"Index\s*\(p|Abbrev|ALPHABETICAL FILE|TABLE OF CONTENTS|SPECIAL INSTRUCTION", re.I)


def ok(v):
    return v not in (None, "", "None") and str(v).strip().lower() != "nan"


def norm(s):
    s = re.sub(r"[^a-z0-9& ]", " ", s.lower().replace("­", ""))
    return " ".join(s.split())


def pages(year):
    """OCR text of each page, extracted once with pypdf and kept next to the PDF."""
    path = PAGES.format(year)
    if not os.path.exists(path):
        import pypdf
        text = [(p.extract_text() or "") for p in pypdf.PdfReader(PDF.format(year)).pages]
        json.dump(text, open(path, "w"))
    return json.load(open(path))


def lines_of(page):
    """Non-empty lines; words split by an end-of-line (soft) hyphen joined again."""
    out = []
    for line in page.splitlines():
        line = " ".join(line.split())
        if not line:
            continue
        if out and re.search(r"[a-z][­-]$", out[-1]) and re.match(r"^[a-z]", line):
            out[-1] = out[-1].rstrip("­-") + line
        else:
            out.append(line)
    return out


def categories():
    """{category code: [its titles]} for every code's category (POL: POLITICAL AFFAIRS & RELATIONS), from the
    category's own folders' labels and from the 'TITLE: subtitle' of its codes' label_parent_expanded."""
    folders = json.load(open(FOLDERS)).values()
    titles = {c.split()[0]: set() for c in MEANING}
    for f in folders:
        cat = f["snc"].strip().split()[0]
        if cat not in titles:
            continue
        if " " not in f["snc"].strip():
            titles[cat] |= {f[f"label{y}"] for y in EDITIONS if ok(f.get(f"label{y}"))}
        if ok(f.get("label_parent_expanded")) and ":" in f["label_parent_expanded"]:
            titles[cat].add(f["label_parent_expanded"].split(":")[0])
    for cat in titles:                  # categories of the 58 label-less codes (OS, PET, PO): their meaning
        if not titles[cat] and cat in MEANING:
            titles[cat].add(MEANING[cat])
    return titles


def title_category(line, by_title):
    """The category whose title this line is (OCR-tolerant), or None."""
    n = norm(line)
    if len(n) < 4:
        return None
    best = max(by_title, key=lambda t: difflib.SequenceMatcher(None, n, t).ratio())
    return by_title[best] if difflib.SequenceMatcher(None, n, best).ratio() >= 0.85 else None


def page_categories(year, cats):
    """Category of each page (None for front matter, index, abbreviations): from the page's header
    ('POL (p. 6)', 'HANDBOOK POL', 'POL - POLITICAL ...', or the category's title over 'Instructions' or
    'Use for ...'), else the previous page's."""
    by_title = {norm(t): c for c, ts in cats.items() for t in ts}
    out, current = [], None
    for text in pages(year):
        head = lines_of(text)[:4]
        found = None
        if any(_STOP_PAGES.search(h) for h in head):
            current = None
            out.append(None)
            continue
        for h in head:
            m = (re.search(r"\b([A-Za-z]{1,5})\s*\(p\.?\s*\d", h) or re.match(r"^([A-Z]{1,5})\s*[-–]\s*[A-Z]", h)
                 or re.search(r"HANDBOOK\s+([A-Z]{1,5})\b", h) or re.match(r"^([A-Z]{1,5})\s+\d\)", h))
            if m and m.group(1).upper() in cats:
                found = m.group(1).upper()
                break
        if not found:
            for h in head[:3]:                 # an instructions page: the category's title near the top
                if title_category(h, by_title):
                    found = title_category(h, by_title)
                    break
        current = found or current
        out.append(current)
    return out


def body_after(flat, i):
    """Entry text after line i of the flattened category lines: until the next code line or MAX_WORDS."""
    words = []
    for line in flat[i + 1:]:
        if _HEADER.search(line):
            continue
        if _CONTD.search(line):
            continue
        m = _CODE_LINE.match(line)
        if m or (line.isupper() and len(line.split()) <= 6):
            break
        words += line.split()
        if len(words) >= MAX_WORDS:
            break
    return " ".join(words[:MAX_WORDS])


def category_lines(year, cat, cats_of_pages):
    """[(page, line, split off a merged two-column line)] of the category's pages, headers dropped."""
    out = []
    for p, (text, c) in enumerate(zip(pages(year), cats_of_pages)):
        if c == cat:
            for l in lines_of(text):
                if not _HEADER.search(l):
                    segs = _INNER_CODE.split(l)
                    out += [(p, seg, k > 0) for k, seg in enumerate(segs)]   # k > 0: a second column's code
    return out


def instructions(year, cat, cats_of_pages, by_title):
    """The category's instructions paragraph (before the arrangement rules 'A. Arrange by ...'): on a page whose
    top line is the category's title (over 'Instructions', or straight over the text); the first one reading
    'Use for ...' if any (an introduction page may also start with the title)."""
    found = []
    for p, (text, c) in enumerate(zip(pages(year), cats_of_pages)):
        if c != cat:
            continue
        ls = lines_of(text)
        for i, l in enumerate(ls[:4]):
            if title_category(l, by_title) == cat and not re.match(r"^[A-Z]{1,5}\s*[-–]", l):
                start = i + 2 if i + 1 < len(ls) and ls[i + 1].lower().startswith("instruction") else i + 1
                words = []
                for line in ls[start:]:
                    if _HEADER.search(line):
                        continue
                    if re.match(r"^[A-H]\.\s|^TABLE OF CONTENTS|^[A-Z]{1,5}\s*[-–]\s*[A-Z]", line):
                        break
                    if words and (_CODE_LINE.match(line) or (line.isupper() and len(line.split()) <= 6
                                                             and not line.startswith("SEE"))
                                  or re.match(r"^(?:\d|[a-h])\.\s|^GENERA[lL]\s+PO[lL]", line, re.I)):
                        break                    # the outline starts (a heading like 'GENERAL POLICY. PLANS.')
                    words += line.split()
                text = re.sub(r"^l?[Ii1]?nstruct\s*i?\s*ons?\s+", "", " ".join(words))
                text = re.split(r"\b(?:[A-Z]{1,5}\s+)?(?:Spec\s*ia\s*I?l?\s+)?Methods?\s+o[ft]\s+Arrangement", text)[0]
                words = re.split(r"\bGENERA[lL]\s+PO[lL]I?CY", text, flags=re.I)[0].split()
                if words:
                    found.append((p, " ".join(words[:MAX_WORDS])))
                break
    return next((f for f in found if f[1].lower().startswith("use for")), found[0] if found else (None, ""))


def find_by_title(flat, num, title):
    """Best line for `title` (numbered `num`) among the category's lines: (index, ratio, title as printed)."""
    want = norm(title)
    best = (None, 0.0, "", 0.0)
    for i, (_, line, _) in enumerate(flat):
        m = _CODE_LINE.match(line)
        n, rest = (re.sub(r"\s", "", m.group(1)), m.group(2) or "") if m else (None, line)
        cand = norm(rest)
        if not cand or len(cand) > 3 * len(want) + 10:
            continue
        sim = max(difflib.SequenceMatcher(None, want, cand[:len(want)]).ratio(),     # title, then its text
                  difflib.SequenceMatcher(None, want, cand).ratio())
        score = sim + (0.15 if n == num else (-0.15 if n else 0))   # the number, when the OCR kept it, breaks ties
        contd = _CONTD.search(line) or (i + 1 < len(flat) and _CONTD.fullmatch(flat[i + 1][1].strip()))
        if contd and cand.count(want) < 2:      # a page's "(Cont'd)" repeat, not the entry (unless both columns
            score -= 0.3                        # print the title, the left one being the entry)
        if score > best[1]:
            best = (i, score, rest, sim)
    return best


def find_by_code(flat, num):
    """A line printed with the code's number: (index, title as printed)."""
    for i, (_, line, _) in enumerate(flat):
        m = not _CONTD.search(line) and _CODE_LINE.match(line)
        if m and re.sub(r"\s", "", m.group(1)) == num and m.group(2):
            return i, m.group(2)
    return None, ""


def extract():
    folders = list(json.load(open(FOLDERS)).values())
    first = {}
    for f in folders:
        first.setdefault(f["snc"].strip(), f)
    cats = categories()
    by_title = {norm(t): c for c, ts in cats.items() for t in ts}
    page_cats = {y: page_categories(y, cats) for y in EDITIONS}
    flats = {}

    def flat(y, cat):
        if (y, cat) not in flats:
            flats[y, cat] = category_lines(y, cat, page_cats[y])
        return flats[y, cat]

    old = load()
    out = {}
    for code in MEANING:
        f = first.get(code, {})
        cat, _, num = code.partition(" ")
        num = num.replace(" ", "")
        year = next((y for y in EDITIONS if ok(f.get(f"label{y}"))), None)
        rec = {"code": code, "meaning": MEANING[code], "edition": year,
               "label": f.get(f"label{year}") if year else None,
               "match": None, "page": None, "printed": None, "ratio": None, "entry": ""}
        if year:
            if not num:
                p, text = instructions(year, cat, page_cats[year], by_title)
                rec.update(match="instructions" if text else None, page=p, entry=text)
            else:
                lines = flat(year, cat)
                i, score, printed, sim = find_by_title(lines, num, rec["label"])
                if i is not None and score >= MIN_RATIO:
                    rec.update(match="label", page=lines[i][0], printed=printed, ratio=round(sim, 2),
                               split=lines[i][2], entry=body_after([l for _, l, _ in lines], i))
        else:
            for y in EDITIONS:                       # the 58 without a label: by code, 1965 then 1963
                if not num:
                    p, text = instructions(y, cat, page_cats[y], by_title)
                    if text:
                        rec.update(edition=y, match="code", page=p, printed="(category instructions)", entry=text)
                        break
                    continue
                lines = flat(y, cat)
                i, printed = find_by_code(lines, num)
                if i is not None:
                    rec.update(edition=y, match="code", page=lines[i][0], printed=printed, split=lines[i][2],
                               entry=body_after([l for _, l, _ in lines], i))
                    break
            rec["approved"] = old["codes"].get(code, {}).get("approved", False) if rec["match"] else None
        rec["rejected"] = old["codes"].get(code, {}).get("rejected", False)
        out[code] = rec
    # categories with codes in the collection but no folder filed under the category itself (V, PS, PPT):
    # their instructions get a line of their own
    heads = {}
    for cat in sorted({c.split()[0] for c in MEANING} - set(MEANING)):
        for y in EDITIONS:
            p, text = instructions(y, cat, page_cats[y], by_title)
            if text:
                title = sorted(cats[cat], key=len)[0] if cats[cat] else cat
                heads[cat] = {"code": cat, "edition": y, "label": title, "match": "instructions", "page": p,
                              "entry": text, "rejected": old["categories"].get(cat, {}).get("rejected", False)}
                break
    data = {"codes": out, "categories": heads}
    save(data)
    return data


def load():
    if not os.path.exists(ENTRIES):
        return {"codes": {}, "categories": {}}
    return json.load(open(ENTRIES))


def save(data):
    json.dump(data, open(ENTRIES, "w"), indent=1, ensure_ascii=False)
    write_review(data)


def used(rec):
    """Whether a record's entry goes into the prompt."""
    return bool(rec["entry"]) and rec["match"] and not rec.get("rejected") and \
        (rec["match"] != "code" or rec.get("approved"))


def code_list():
    """FL's code_list with each code's handbook entry: 'CODE | MEANING [1965]: entry' (just 'CODE | MEANING'
    for a code with no usable entry), plus a line per category heading with no code of its own."""
    data = load()
    if not data["codes"]:
        sys.exit(f"{ENTRIES} is missing: run `python3 -m src.dspy_experiments.handbook extract` first")
    lines = []
    for code, meaning in sorted(MEANING.items()):
        rec = data["codes"][code]
        lines.append(f"{code} | {meaning} [{rec['edition']}]: {rec['entry']}" if used(rec) else f"{code} | {meaning}")
    for cat, rec in sorted(data["categories"].items()):
        if used(rec):
            lines.append(f"{cat} (category heading, file under its codes) | {rec['label']} [{rec['edition']}]: "
                         f"{rec['entry']}")
    return sorted(lines)


def md(s):
    return (s or "").replace("|", "\\|")


def write_review(data):
    out = data["codes"]
    c = collections.Counter((r["edition"] or "none", r["match"] or "not found") for r in out.values())
    n_used = sum(used(r) for r in out.values())
    lines = ["# Handbook entries for the 378 codes (Filing with handbook, query set QHB)", "",
             "Each code's entry from the Records Classification Handbook of its period: 1965 when its folders have "
             "a `label1965`, else 1963 (`label1963`). Found by that label in the pages of the code's category "
             "(`label` matches, with the similarity of the printed title), or, for a category code, the "
             "category's instructions. The 58 codes with no label are looked up by code (`code` matches): those "
             "go into the prompt only once approved.", "",
             "Entries are cut at " + str(MAX_WORDS) + " words. The OCR is two-column: some entries carry a "
             "line of the next column. An entry that is wrong can be left out (the code keeps its code-list "
             "meaning); approvals and rejections survive a new `extract`:", "",
             "```bash",
             "python3 -m src.dspy_experiments.handbook approve CODE [CODE ...]   # a code match goes in",
             "python3 -m src.dspy_experiments.handbook reject CODE [CODE ...]    # an entry stays out",
             "```", "",
             f"**{n_used} of {len(out)} codes have an entry in the prompt** (an empty entry: the handbook prints "
             "the title only).", "",
             "| edition | match | codes |", "|---|---|---|"]
    lines += [f"| {e} | {m} | {n} |" for (e, m), n in sorted(c.items())]
    sections = [("Codes looked up by code (need approval)", lambda r: r["match"] == "code"),
                ("Label matches to check: title similarity below 0.95, or the title shared its line with "
                 "another column's code (the text below it may be the other code's)",
                 lambda r: r["match"] == "label" and (r["ratio"] < 0.95 or r.get("split"))),
                ("Codes with no entry (the prompt keeps the code-list meaning only)", lambda r: not r["match"]),
                ("All other entries", lambda r: r["match"] == "instructions" or
                 (r["match"] == "label" and r["ratio"] >= 0.95 and not r.get("split")))]
    head = ["| code | edition | label / meaning | printed (page) | sim. | in prompt | entry |",
            "|---|---|---|---|---|---|---|"]

    def row(r):
        label = r["label"] or MEANING.get(r["code"], "")
        page = f" (p. {r['page'] + 1})" if r["page"] is not None else ""
        state = "rejected" if r.get("rejected") else ("yes" if used(r) else
                ("needs approval" if r["match"] == "code" and r["entry"] else "no"))
        return (f"| `{r['code']}` | {r['edition'] or ''} | {md(label)} | {md(r.get('printed'))}{page} | "
                f"{r.get('ratio') or ''} | {state} | {md(r['entry'])} |")
    for title, keep in sections:
        rows = [r for r in out.values() if keep(r)]
        lines += ["", f"## {title} ({len(rows)})", ""] + head + [row(r) for r in rows]
    cats = list(data["categories"].values())
    lines += ["", f"## Category headings with no code of their own ({len(cats)}): one line each", ""] + head
    lines += [row(r) for r in cats]
    open(REVIEW, "w").write("\n".join(lines) + "\n")


def mark(codes, field):
    data = load()
    for code in codes:
        rec = data["codes"].get(code) or data["categories"].get(code)
        if rec is None:
            sys.exit(f"{code}: not in {ENTRIES}")
        if field == "approved" and rec["match"] != "code":
            sys.exit(f"{code}: not a code match (only those need approval)")
        rec[field] = True
    save(data)
    recs = list(data["codes"].values()) + list(data["categories"].values())
    print(f"{field} {len(codes)}; {sum(bool(r.get(field)) for r in recs)} in all; "
          f"{sum(used(r) for r in data['codes'].values())} codes with an entry in the prompt")


# ---------------------------------------------------------------------------
# Report: reports/handbook_fl.md
# ---------------------------------------------------------------------------

SET_ROOT = "data/llm_calls_luna/handbook"
HW_ROOT = "data/llm_calls_luna/hw"
RUNS_ROOT = "all_runs_luna_untuned"
REPORT = "reports/handbook_fl.md"
QT_FILES = {"T--": "T", "TD-": "TD"}
PAIRS = {"-F-M-": "-F---", "HF-M-": "HF---"}          # QHB column -> its hw counterpart (FL, DOCFL)
EXAMPLE_RUN = "U5.T--.-.----.-.b.--.-F-M-.-"          # PLAIN, ALLFL BM25, FL: where the examples are picked


def filings(root, qt):
    path = os.path.join(root, "query_expansion", "1_doc_folder_hip", f"{qt}.json")
    if not os.path.exists(path):
        return {}
    return {tid: t for tid, t in json.load(open(path))["topics"].items()
            if t.get("folder_label", {}).get("valid")}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def run_pairs():
    """[(QHB run, hw run, {topic: nDCG@5} QHB, {topic: nDCG@5} hw)] for every QHB run with metrics."""
    from src.dspy_experiments.leak_fix import ndcg5
    from src.run_names import NOT_COVERED_ROOT, run_dir
    out = []
    names = set(os.listdir(RUNS_ROOT))
    if os.path.isdir(os.path.join(NOT_COVERED_ROOT, "handbook")):      # set aside: no code in the paper's notation
        names |= set(os.listdir(os.path.join(NOT_COVERED_ROOT, "handbook")))
    for name in sorted(names):
        parts = name.split(".")
        if len(parts) != 9 or parts[7] not in PAIRS:
            continue
        other = ".".join(parts[:7] + [PAIRS[parts[7]]] + parts[8:])
        new, old = ndcg5(run_dir(RUNS_ROOT, name)), ndcg5(run_dir(RUNS_ROOT, other))
        if new and old:
            out.append((name, other, new[0], old[0]))
    return out


def report():
    from src.run_names import decode_llm
    data = load()
    codes = data["codes"]
    lines_now = code_list()
    hb_line = {l.split(" | ")[0]: l for l in lines_now}
    L = ["# Filing with the Records Classification Handbook (query set QHB)", "",
         "Generated by `python3 -m src.dspy_experiments.handbook report`; commands in "
         "`reports/handbook_fl_commands.md`, entries in `reports/handbook_code_entries_review.md`, other places "
         "the entries could help in `reports/handbook_followups.md`. T and TD, uniform sample (U5) only.", "",
         "FL (Filing, `PredictFiling`) gets every code as `CODE | MEANING` (the catalogue's meaning, ~5k tokens). "
         "QHB (`PredictFilingHandbook`) is the same task, outputs and hand-written prompt, plus one sentence on the "
         "handbook, and each code line carries the code's entry in the State Department's Records Classification "
         "Handbook of its period (NARA's copies of the 1963 and 1965 editions): the 1965 edition when the code's "
         "folders have a `label1965`, the 1963 edition when they only have a `label1963`. The entry is found by "
         "that label (the printed title) in the code's category, not by the code. The retrieval query text is "
         "built the same way for both (the chosen codes' catalogue meanings + subject terms), so any difference "
         "comes from which codes and terms the model picks. Zero-shot, no GEPA.", "",
         "## 1. Entries", ""]
    c = collections.Counter((r["edition"] or "none", r["match"] or "not found") for r in codes.values())
    L += ["| edition | how found | codes |", "|---|---|---|"]
    L += [f"| {e} | {m} | {n} |" for (e, m), n in sorted(c.items())]
    n_used = sum(used(r) for r in codes.values())
    L += ["", f"{n_used} of {len(codes)} codes carry an entry in the prompt "
          f"({sum(1 for r in codes.values() if used(r) and r['edition'] == '1963')} from 1963); "
          f"{sum(1 for r in codes.values() if r.get('approved'))} of the 58 label-less codes were approved from a "
          f"code lookup; {sum(1 for r in codes.values() if r.get('rejected'))} entries were rejected on review; "
          f"{sum(used(r) for r in data['categories'].values())} category headings with no code of their own "
          f"({', '.join(sorted(k for k, r in data['categories'].items() if used(r)))}) have a line. "
          f"The code list is {sum(len(l.split()) for l in lines_now):,} words.", ""]

    L += ["## 2. Spend", ""]
    usage = load_json_or(os.path.join(SET_ROOT, "usage", "query_side_folder_label.json"))
    if usage:
        L += ["| query type | input tokens | output tokens |", "|---|---|---|"]
        L += [f"| {qt} | {u['input_tokens']:,} | {u['output_tokens']:,} |"
              for qt, u in usage.get("per_query_type", {}).items()]
        L += ["", f"Total billed (last run; resumed runs add up): {usage['input_tokens']:,} input and "
              f"{usage['output_tokens']:,} output tokens = **${usage['usd_standard']:.2f}** at standard prices "
              "($0.10 / $0.50 per 1M).", ""]
    else:
        L += ["No usage file yet.", ""]

    L += ["## 3. How often the filing changed", "",
          "Per topic, FL's and QHB's code sets: Jaccard overlap, the same first code, the same set.", "",
          "| query type | topics | mean Jaccard | same first code | same set | codes per topic FL / QHB |",
          "|---|---|---|---|---|---|"]
    for qtag, qt in QT_FILES.items():
        hw, hb = filings(HW_ROOT, qt), filings(SET_ROOT, qt)
        both = sorted(set(hw) & set(hb))
        if not both:
            continue
        a = {t: hw[t]["folder_label"]["parsed"]["snc_codes"] for t in both}
        b = {t: hb[t]["folder_label"]["parsed"]["snc_codes"] for t in both}
        jac = mean(len(set(a[t]) & set(b[t])) / len(set(a[t]) | set(b[t])) for t in both)
        L.append(f"| {qt} | {len(both)} | {jac:.2f} | {sum(a[t][:1] == b[t][:1] for t in both)} | "
                 f"{sum(set(a[t]) == set(b[t]) for t in both)} | {mean(len(a[t]) for t in both):.1f} / "
                 f"{mean(len(b[t]) for t in both):.1f} |")
    L.append("")

    pairs = run_pairs()
    L += ["## 4. nDCG@5: QHB against FL", "",
          "Mean over topics of each topic's mean over seeds; Δ = QHB − FL; + / − = topics whose nDCG@5 rose / fell. "
          "Each QHB run against the same run with hw's filing (`-F-M-` vs `-F---`, `HF-M-` vs `HF---`).", ""]
    if pairs:
        groups = collections.defaultdict(list)
        for new, old, a, b in pairs:
            parts = new.split(".")
            table, column, _, _ = decode_llm(*parts[6:])
            groups[(parts[1], table, column)].append(mean(a.values()) - mean(b[t] for t in a))
        L += ["| query type | table | column | runs | mean Δ | runs up | runs down |", "|---|---|---|---|---|---|---|"]
        for (qt, table, column), ds in sorted(groups.items()):
            L.append(f"| {qt} | {table} | {column} | {len(ds)} | {mean(ds):+.4f} | {sum(d > 0 for d in ds)} | "
                     f"{sum(d < 0 for d in ds)} |")
        L += ["", "| QHB run | FL | QHB | Δ | + | − |", "|---|---|---|---|---|---|"]
        for new, old, a, b in pairs:
            ts = sorted(a)
            mb, ma = mean(b[t] for t in ts), mean(a[t] for t in ts)
            L.append(f"| `{new}` | {mb:.4f} | {ma:.4f} | {ma - mb:+.4f} | {sum(a[t] > b[t] for t in ts)} | "
                     f"{sum(a[t] < b[t] for t in ts)} |")
    else:
        L += ["No QHB runs with metrics yet."]
    L.append("")

    L += ["## 5. Two examples (T)", ""]
    hw, hb = filings(HW_ROOT, "T"), filings(SET_ROOT, "T")
    ex = [p for p in pairs if p[0] == EXAMPLE_RUN]
    if ex:
        _, _, a, b = ex[0]
        d = sorted(a, key=lambda t: a[t] - b.get(t, 0))
        picks = [(d[-1], f"largest gain on `{EXAMPLE_RUN}`"), (d[0], f"largest loss on `{EXAMPLE_RUN}`")]
        picks = [(t, why + f" ({b.get(t, 0):.3f} → {a[t]:.3f})") for t, why in picks]
    else:
        diff = [t for t in sorted(set(hw) & set(hb)) if set(hw[t]["folder_label"]["parsed"]["snc_codes"])
                != set(hb[t]["folder_label"]["parsed"]["snc_codes"])]
        picks = [(t, "codes differ") for t in diff[:2]]
    for tid, why in picks:
        if tid not in hw or tid not in hb:
            continue
        fa, fb = hw[tid]["folder_label"]["parsed"], hb[tid]["folder_label"]["parsed"]
        L += [f"### {tid}: {why}", "", f"Query: {hw[tid]['query_text']}", "",
              "| | FL | QHB |", "|---|---|---|",
              f"| codes | {', '.join(f'`{x}`' for x in fa['snc_codes'])} | {', '.join(f'`{x}`' for x in fb['snc_codes'])} |",
              f"| subject terms | {md('; '.join(fa['subject_terms']))} | {md('; '.join(fb['subject_terms']))} |", "",
              "QHB's code lines (what the model read for the codes it chose):", ""]
        L += [f"- {md(hb_line.get(x, x))}" for x in fb["snc_codes"]]
        L.append("")
    open(REPORT, "w").write("\n".join(L) + "\n")
    print(f"-> {REPORT} ({len(pairs)} run pairs)")


def load_json_or(path):
    return json.load(open(path)) if os.path.exists(path) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("extract")
    for name in ("approve", "reject"):
        sub.add_parser(name).add_argument("codes", nargs="+")
    sub.add_parser("show", help="print the code_list the prompt gets")
    sub.add_parser("report", help="-> reports/handbook_fl.md")
    args = ap.parse_args()
    if args.cmd == "extract":
        data = extract()
        print(collections.Counter((r["edition"], r["match"]) for r in data["codes"].values()))
        print(f"categories: {sorted(data['categories'])}")
        print(f"-> {ENTRIES}, {REVIEW}")
    elif args.cmd == "report":
        report()
    elif args.cmd == "show":
        lines = code_list()
        print("\n".join(lines))
        print(f"# {len(lines)} lines, {sum(len(l.split()) for l in lines)} words", file=sys.stderr)
    else:
        mark(args.codes, "approved" if args.cmd == "approve" else "rejected")


if __name__ == "__main__":
    main()
