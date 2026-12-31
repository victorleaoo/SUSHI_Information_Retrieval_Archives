"""Reviewer fixes of 2026-12-04 (reports/leak_fix_commands.md): the web leak (NARA, Brown and UEM were not
blocked) and the code list (320 of the collection's 378 codes). T and TD only; TDN and K5 FL-ev+web are left for
later (reports/rerun_after_leak_fix.md).

Subcommands (project root; none calls an LLM):
  backup         copies the generations the fixes rewrite to data/llm_calls_luna/_pre_leak_fix/ (refuses to
                 overwrite an existing backup: it must hold the text from before the fixes)
  runs [--apply] the run folders the fixes change (T and TD), moved to all_runs_luna_pre_leak_fix/ so
                 running_experiments computes them again; dry run by default
  audit          the web notes, before (backup) and after: sources per blocked site, and word 8-grams,
                 12-grams and 16-grams shared with the collection's titles, OCR, summaries and folder labels
                 -> reports/leak_fix_audit.json
  cost           spend so far and the projected total with the FL-ev+web descriptions still to write
  report         reports/leak_fix.md: blocklist, re-searched items, audit, spend, and nDCG@5 before and after
                 for every moved run

Usage:
  python3 -m src.dspy_experiments.leak_fix backup
  python3 -m src.dspy_experiments.leak_fix runs            (dry run)
  python3 -m src.dspy_experiments.leak_fix runs --apply
  python3 -m src.dspy_experiments.leak_fix cost
  python3 -m src.dspy_experiments.leak_fix audit
  python3 -m src.dspy_experiments.leak_fix report
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import re
import shutil
import sys
from urllib.parse import urlparse

from src.dspy_experiments.common import LUNA_ROOT, PROJECT_ROOT, load_folders, load_json, log, save_json

sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from run_names import decode_llm, nine_part  # noqa: E402

BACKUP_ROOT = os.path.join(LUNA_ROOT, "_pre_leak_fix")
RUNS_ROOT = os.path.join(PROJECT_ROOT, "all_runs_luna_untuned")
OLD_RUNS_ROOT = os.path.join(PROJECT_ROOT, "all_runs_luna_pre_leak_fix")
AUDIT_PATH = os.path.join(PROJECT_ROOT, "reports", "leak_fix_audit.json")
REPORT_PATH = os.path.join(PROJECT_ROOT, "reports", "leak_fix.md")
ITEMS_PATH = os.path.join(PROJECT_ROOT, "data", "items_metadata", "itemsV1.2.json")
QTS = ("T--", "TD-")                     # TDN left out (reports/rerun_after_leak_fix.md)
PRICE_IN, PRICE_OUT, PRICE_SEARCH = 0.10, 0.50, 0.01

# The generations the fixes rewrite, relative to data/llm_calls_luna/.
BACKUP_GLOBS = [
    "web/notes/*.json",
    "web/folder_label_augmentation/2_folder_context/folders.json",
    "web/query_expansion/2_core_themes_and_related_concepts/*.json",
    "web/folder_label_augmentation_with_evidence/2_folder_context/seed_*.json",
    "web/usage/*.json",
    "hw/query_expansion/1_doc_folder_hip/*.json",
    "hw/usage/*.json",
]


# ---------------------------------------------------------------- which runs change
def fix_of(name):
    """'FL', 'web', 'FL+web' or None: what of the fixes changes this run (T and TD only)."""
    if not nine_part(name):
        return None
    parts = nine_part(name).split(".")
    sample, qt = parts[0], parts[1]
    table, column, query_set, reranker = decode_llm(*parts[6:])
    if qt not in QTS or reranker:
        return None
    if sample == "K5" and table == "FWEV":
        return None                      # K5 FL-ev+web not regenerated (rerun_after_leak_fix.md)
    fl = column in ("FL", "DOCFL") and query_set == "hw"
    web = sample == "U5" and (table in ("FW", "FWEV") or query_set == "QWEB")
    return "+".join(k for k, v in (("FL", fl), ("web", web)) if v) or None


def metrics_files(folder):
    return sorted(glob.glob(os.path.join(folder, "*_TopicsFolderMetrics.json")))


def cmd_runs(apply):
    names = sorted(n for n in os.listdir(RUNS_ROOT) if os.path.isdir(os.path.join(RUNS_ROOT, n)) and fix_of(n))
    by = collections.Counter((n.split(".")[0], n.split(".")[1][:3], fix_of(n)) for n in names)
    pairs = sum(len(metrics_files(os.path.join(RUNS_ROOT, n))) for n in names)
    for key, n in sorted(by.items()):
        print(f"  {' '.join(key):<20} {n:>4} runs")
    unmerged = [n for n in names if not metrics_files(os.path.join(RUNS_ROOT, n))]
    if unmerged:
        raise SystemExit(f"{len(unmerged)} of these folders have no per-seed metrics (e.g. {unmerged[0]}): run "
                         f"scripts/merge_renamed_runs.py --apply first")
    clash = [n for n in names if os.path.exists(os.path.join(OLD_RUNS_ROOT, n))]
    if clash:
        raise SystemExit(f"{len(clash)} already in {OLD_RUNS_ROOT} (e.g. {clash[0]}): the backup keeps the runs "
                         f"from before the fixes; move or delete it by hand if you mean to redo this")
    print(f"{len(names)} run folders, {pairs} (experiment, seed) pairs: running_experiments --dry-run should "
          f"report this many pairs pending over its two commands (reports/leak_fix_commands.md)")
    if not apply:
        print("dry run: nothing moved (rerun with --apply)")
        return
    os.makedirs(OLD_RUNS_ROOT, exist_ok=True)
    for n in names:
        shutil.move(os.path.join(RUNS_ROOT, n), os.path.join(OLD_RUNS_ROOT, n))
    log(f"moved {len(names)} run folders to {OLD_RUNS_ROOT}")


# ---------------------------------------------------------------- backup
def cmd_backup():
    if os.path.exists(BACKUP_ROOT):
        raise SystemExit(f"{BACKUP_ROOT} exists: it must hold the text from before the fixes, so it is not "
                         f"overwritten")
    n = 0
    for pattern in BACKUP_GLOBS:
        for src in sorted(glob.glob(os.path.join(LUNA_ROOT, pattern))):
            dst = os.path.join(BACKUP_ROOT, os.path.relpath(src, LUNA_ROOT))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            n += 1
    log(f"copied {n} files to {BACKUP_ROOT}")


# ---------------------------------------------------------------- audit
SITES = {"NARA": lambda h, u: h == "archives.gov" or h.endswith(".archives.gov") or "naraprodstorage" in u.lower()
         or h == "nara.getarchive.net",
         "Brown": lambda h, u: h == "brown.edu" or h.endswith(".brown.edu"),
         "UEM (Opening the Archives)": lambda h, u: h == "cdo.comcap.uem.br" or h.endswith(".cdo.comcap.uem.br")}
_WORD = re.compile(r"[a-z0-9]+")
NGRAMS = (8, 12, 16)   # 8 words catch shared names ("the u s embassy in rio de janeiro"); 16 catch copied text


def site_of(url):
    host = (urlparse(url).hostname or "").lower()
    return next((s for s, test in SITES.items() if test(host, url)), None)


def kept_sites(rec):
    """Blocked sites among the sources and citations the kept notes were written from."""
    if rec.get("status") != "ok":
        return set()
    return {s for u in rec.get("sources", []) + rec.get("cited", []) for s in [site_of(u)] if s}


def shingles(text, n):
    words = _WORD.findall((text or "").lower())
    return {hashlib.blake2b(" ".join(words[i:i + n]).encode(), digest_size=8).digest(): i
            for i in range(len(words) - n + 1)}, words


def collection_texts():
    """(id, text) for every document's title, OCR and summary, and every folder label."""
    items = json.load(open(ITEMS_PATH, encoding="utf-8"))
    for file, it in items.items():
        ocr = it.get("ocr")
        ocr = " ".join(map(str, ocr)) if isinstance(ocr, list) else ocr
        for field in ("title", "summary"):
            yield f"{file}:{field}", str(it.get(field) or "")
        yield f"{file}:ocr", str(ocr or "")
    for fid, f in load_folders().items():
        for field in ("label", "label_parent_expanded", "scope_truncated", "raw_scope"):
            if f.get(field):
                yield f"{fid}:{field}", str(f[field])


def overlap(notes_sets, ns=NGRAMS):
    """notes_sets: {version: {item: notes}} -> {version: {n: {item: [(collection id, phrase), ...]}}}."""
    index = {}                                          # (n, hash) -> [(version, item, start)]
    words_of = {}
    for version, notes in notes_sets.items():
        for item, text in notes.items():
            for n in ns:
                sh, words = shingles(text, n)
                words_of[(version, item)] = words
                for h, i in sh.items():
                    index.setdefault((n, h), []).append((version, item, i))
    found = {v: {n: collections.defaultdict(list) for n in ns} for v in notes_sets}
    for cid, text in collection_texts():
        for n in ns:
            sh, _ = shingles(text, n)
            for h in sh:
                for version, item, i in index.get((n, h), []):
                    phrase = " ".join(words_of[(version, item)][i:i + n])
                    hits = found[version][n][item]
                    if len(hits) < 5 and (cid, phrase) not in hits:
                        hits.append((cid, phrase))
    return {v: {n: dict(d) for n, d in by_n.items()} for v, by_n in found.items()}


def notes_of(cache, items=None):
    return {k: r.get("notes", "") for k, r in cache.items() if r.get("status") == "ok" and (items is None or k in items)}


FWEV_PER_DESCRIPTION = 18.74 / 40080     # $ per FL-ev+web description, measured on the U5 run (day2_costs.md)


def cmd_cost():
    """Spend so far, and the projection with the FL-ev+web descriptions still to write."""
    from src.dspy_experiments.common import evidence_path
    from src.dspy_experiments.generation.generate_web import WEB_ROOT, notes
    from src.dspy_experiments.generation.web_notes import label_of
    from src.dspy_experiments.generation.generate_folder_grounded import RANDOM_SEED_LIST
    total = 0
    for name, tin, tout, s, d in spend():
        total += d
        print(f"  {name:<55} in {tin:>11,} out {tout:>9,} searches {s:>4}  ${d:6.2f}")
    folders = load_folders()
    label = {fid: label_of(fid, f) for fid, f in folders.items()}
    stale = 0
    cache = notes("folders")
    for seed in RANDOM_SEED_LIST:
        data = load_json(evidence_path(WEB_ROOT, seed), {"folders": {}})
        stale += sum(1 for fid in folders if cache[label[fid]]["status"] == "ok"
                     and (fid not in data["folders"] or data["folders"][fid].get("notes_created_at")
                          != cache[label[fid]]["created_at"] or data["folders"][fid].get("web_fallback")))
    todo = stale * FWEV_PER_DESCRIPTION
    print(f"spent so far: ${total:.2f}; FL-ev+web descriptions still to write: {stale} (~${todo:.2f}); "
          f"projected total ${total + todo:.2f} (cap $16)")


def cmd_audit():
    out = {}
    for kind in ("topics", "folders"):
        old, new, again = searched_again(kind)
        sites = {}
        for version, cache in (("before", old), ("after", new)):
            c = collections.Counter()
            for rec in cache.values():
                for s in kept_sites(rec):
                    c[s] += 1
                c["any blocked site"] += bool(kept_sites(rec))
            sites[version] = dict(c)
        log(f"{kind}: n-gram overlap with the collection ({len(old)} notes before, {len(new)} after)")
        ov = overlap({"before": notes_of(old), "after": notes_of(new)})
        out[kind] = {
            "items": len(new), "searched_again": len(again),
            "searched_again_by_qt": dict(collections.Counter(k.split("|")[1] for k in again if "|" in k)),
            "status_after": dict(collections.Counter(r.get("status") for r in new.values())),
            "dropped_after": sorted(k for k, r in new.items() if r.get("status") == "dropped"),
            "notes_using_blocked_sites": sites,
            "ngram_overlap": {v: {str(n): {"notes": len(d), "examples": dict(list(d.items())[:15])}
                                  for n, d in by_n.items()} for v, by_n in ov.items()},
            "searches_again": sum(new[k].get("searches", 0) for k in again),
            "tokens_again": dict(sum((collections.Counter({"input": (a.get("usage") or {}).get("input_tokens") or 0,
                                                           "output": (a.get("usage") or {}).get("output_tokens") or 0})
                                      for k in again for a in new[k].get("attempts", [])),
                                     collections.Counter())),
        }
    save_json(AUDIT_PATH, out)
    log(f"-> {AUDIT_PATH}")
    for kind, a in out.items():
        print(f"{kind}: {a['searched_again']} searched again {a['searched_again_by_qt'] or ''}; after: "
              f"{a['status_after']}; notes using blocked sites before {a['notes_using_blocked_sites']['before']}, "
              f"after {a['notes_using_blocked_sites']['after']}")
        for v in ("before", "after"):
            print(f"  {v}: notes sharing a word n-gram with the collection: "
                  + ", ".join(f"{n} words {a['ngram_overlap'][v][str(n)]['notes']}" for n in NGRAMS))


# ---------------------------------------------------------------- report
def ndcg5(folder):
    """{topic: mean nDCG@5 over the folder's seeds} or None."""
    files = metrics_files(folder)
    if not files:
        return None
    per = collections.defaultdict(list)
    for f in files:
        for topic, m in json.load(open(f)).items():
            if isinstance(m, dict) and "ndcg_cut_5" in m:
                per[topic].append(m["ndcg_cut_5"])
    return {t: sum(v) / len(v) for t, v in per.items()}, len(files)


def searched_again(kind):
    """(old cache, new cache, items whose notes were searched again since the backup)."""
    old = load_json(os.path.join(BACKUP_ROOT, "web", "notes", f"{kind}.json"), None)
    if old is None:
        raise SystemExit("no backup: run `leak_fix backup` before the new searches")
    new = load_json(os.path.join(LUNA_ROOT, "web", "notes", f"{kind}.json"), {})
    return old, new, sorted(k for k in new if new[k].get("created_at") != old.get(k, {}).get("created_at"))


def spend():
    """[(step, input tokens, output tokens, searches, $)] of the fixes' LLM calls so far, from the notes caches
    and the usage files the generators write."""
    rows = []
    for kind in ("topics", "folders"):
        _, new, again = searched_again(kind)
        attempts = [a for k in again for a in new[k].get("attempts", [])]
        rows.append((f"web notes, {kind} ({len(again)} items searched again)",
                     sum((a.get("usage") or {}).get("input_tokens") or 0 for a in attempts),
                     sum((a.get("usage") or {}).get("output_tokens") or 0 for a in attempts),
                     sum(new[k].get("searches", 0) for k in again)))
    fl = load_json(os.path.join(LUNA_ROOT, "hw", "usage", "query_side_folder_label.json"), {})
    for side in ("folders", "queries"):
        u = load_json(os.path.join(LUNA_ROOT, "web", "usage", f"{side}.json"), {})
        old = load_json(os.path.join(BACKUP_ROOT, "web", "usage", f"{side}.json"), {})
        if u != old:
            rows.append((f"Step 9b {'FW text' if side == 'folders' else 'web CT'}", *lm_tokens(u), 0))
    rows.append(("FL (Filing, 378 codes; T, TD)", *lm_tokens(fl), 0))
    before = {os.path.basename(p): (load_json(p, {}).get("usage") or {}) for p in glob.glob(os.path.join(
        BACKUP_ROOT, "web", "folder_label_augmentation_with_evidence", "2_folder_context", "seed_*.json"))}
    after = {os.path.basename(p): (load_json(p, {}).get("usage") or {}) for p in glob.glob(os.path.join(
        LUNA_ROOT, "web", "folder_label_augmentation_with_evidence", "2_folder_context", "seed_*.json"))}
    both = [k for k in after if k in before]                 # a seed file missing from the backup is not counted
    din = sum((after[k].get("input_tokens", 0) or 0) - (before[k].get("input_tokens", 0) or 0) for k in both)
    dout = sum((after[k].get("output_tokens", 0) or 0) - (before[k].get("output_tokens", 0) or 0) for k in both)
    rows.append(("FL-ev+web U5 (30 seeds, stale descriptions only)", max(din, 0), max(dout, 0), 0))
    return [(name, tin, tout, s, (tin * PRICE_IN + tout * PRICE_OUT) / 1e6 + s * PRICE_SEARCH)
            for name, tin, tout, s in rows]


def lm_tokens(usage):
    """(input, output) from dspy's get_total_tokens() ({model: {prompt_tokens, completion_tokens}})."""
    tin = sum((u or {}).get("prompt_tokens", 0) or 0 for u in (usage or {}).values() if isinstance(u, dict))
    tout = sum((u or {}).get("completion_tokens", 0) or 0 for u in (usage or {}).values() if isinstance(u, dict))
    return tin, tout


def cmd_report():
    from src.dspy_experiments.generation.web_notes import BLOCKED_DOMAINS, BLOCKED_URLS
    from src.dspy_experiments.signatures import MEANING
    audit = load_json(AUDIT_PATH, None)
    if audit is None:
        raise SystemExit("run `leak_fix audit` first")
    L = ["# Reviewer fixes of 2026-12-04: web leak and code list", "",
         "Generated by `python3 -m src.dspy_experiments.leak_fix report`. Commands: `reports/leak_fix_commands.md`; "
         "what is left: `reports/rerun_after_leak_fix.md`. T and TD only; old generations in "
         "`data/llm_calls_luna/_pre_leak_fix/`, old runs in `all_runs_luna_pre_leak_fix/`.", "",
         "## 1. Web leak", "",
         f"Blocked domains (search filter and check after each call): {', '.join(f'`{d}`' for d in BLOCKED_DOMAINS)}; "
         f"URLs matching `{BLOCKED_URLS.pattern}` (NARA's S3 store). Added on 2026-12-04: `archives.gov` (was "
         "`catalog.archives.gov` only), `brown.edu`, `cdo.comcap.uem.br` (the Opening the Archives copy at UEM), "
         "`nara.getarchive.net`, and the S3 pattern. An item whose kept notes used one of them was searched again "
         "(two attempts; dropped if both leak, and then its text falls back to the no-web text); every other item "
         "kept its notes.", ""]
    for kind, a in audit.items():
        s = a["notes_using_blocked_sites"]
        L += [f"**{kind}**: {a['items']} items, {a['searched_again']} searched again"
              + (f" ({', '.join(f'{k}: {v}' for k, v in a['searched_again_by_qt'].items())})" if a['searched_again_by_qt'] else "")
              + f"; status after: {a['status_after']}"
              + (f"; dropped: {', '.join(a['dropped_after'][:20])}" if a["dropped_after"] else "") + ".", "",
              "| Kept notes whose sources include | before | after |", "|---|---|---|"]
        for site in list(SITES) + ["any blocked site"]:
            L.append(f"| {site} | {s['before'].get(site, 0)} | {s['after'].get(site, 0)} |")
        L += ["", "| Notes sharing a word n-gram with the collection (titles, OCR, summaries, folder labels) | before | after |",
              "|---|---|---|"]
        for n in map(str, NGRAMS):
            L.append(f"| {n}-gram | {a['ngram_overlap']['before'][n]['notes']} | {a['ngram_overlap']['after'][n]['notes']} |")
        longest = next((str(n) for n in reversed(NGRAMS) if a["ngram_overlap"]["after"][str(n)]["notes"]), None)
        ex = a["ngram_overlap"]["after"][longest]["examples"] if longest else {}
        if ex:
            L += ["", f"Examples of the longest overlaps after the fix ({longest} words; collection id, shared words):", ""]
            for item, hits in list(ex.items())[:8]:
                L.append(f"- `{item}`: " + "; ".join(f"`{cid}` \"{phrase}\"" for cid, phrase in hits[:2]))
        L.append("")
    n_label = len(MEANING) - 320
    L += ["## 2. Code list", "",
          f"`code_list` now has {len(MEANING)} codes: the 320 with a `label_parent_expanded` and {n_label} whose meaning "
          "is taken from their folder labels (`reports/code_list_378_review.md`). FL (Filing) was generated again "
          "for T and TD with the new list.", "", "## 3. Spend", "", "| Step | input tokens | output tokens | searches | $ |",
          "|---|---|---|---|---|"]
    total = 0
    for name, tin, tout, s, d in spend():
        total += d
        L.append(f"| {name} | {tin:,} | {tout:,} | {s} | {d:.2f} |")
    L += [f"| **total** | | | | **{total:.2f}** |", "", "## 4. nDCG@5 before and after", "",
          "Mean over topics of each topic's mean over seeds; Δ = after − before; + / − = topics whose nDCG@5 rose / fell.",
          "", "| Run | fix | before | after | Δ | + | − |", "|---|---|---|---|---|---|---|"]
    names = sorted(os.listdir(OLD_RUNS_ROOT)) if os.path.isdir(OLD_RUNS_ROOT) else []
    missing = []
    for name in names:
        old, new = ndcg5(os.path.join(OLD_RUNS_ROOT, name)), ndcg5(os.path.join(RUNS_ROOT, name))
        if not old or not new or new[1] != old[1]:
            missing.append(name)
            continue
        topics = sorted(set(old[0]) & set(new[0]))
        b = sum(old[0][t] for t in topics) / len(topics)
        a = sum(new[0][t] for t in topics) / len(topics)
        up = sum(new[0][t] > old[0][t] + 1e-12 for t in topics)
        down = sum(new[0][t] < old[0][t] - 1e-12 for t in topics)
        L.append(f"| `{name}` | {fix_of(name)} | {b:.4f} | {a:.4f} | {a - b:+.4f} | {up} | {down} |")
    if missing:
        L += ["", f"{len(missing)} moved runs have no complete new run yet (e.g. `{missing[0]}`)."]
    open(REPORT_PATH, "w", encoding="utf-8").write("\n".join(L) + "\n")
    log(f"-> {REPORT_PATH} ({len(names) - len(missing)} runs compared, {len(missing)} missing)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["backup", "runs", "audit", "cost", "report"])
    ap.add_argument("--apply", action="store_true", help="runs: move the folders (default: dry run)")
    args = ap.parse_args()
    {"backup": cmd_backup, "runs": lambda: cmd_runs(args.apply), "audit": cmd_audit, "cost": cmd_cost,
     "report": cmd_report}[args.command]()


if __name__ == "__main__":
    main()
