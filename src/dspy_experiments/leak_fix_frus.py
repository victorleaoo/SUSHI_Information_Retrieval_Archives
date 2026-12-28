"""Second web-leak fix (2026-12-12, reports/frus_fix_commands.md): FRUS was blocked only as history.state.gov,
so its copies on the archived State Department sites and its mirrors stayed open, and FRUS 1964-68 vol. XXXI
docs 198 and 209 are collection documents S35830 and S40775. web_notes.BLOCKED_DOMAINS / BLOCKED_URLS now block
them (and the National Security Archive); this module backs up, moves the runs, checks spend, audits and reports.
T and TD, uniform sample (U5) only, as the 2026-12-04 fix (leak_fix.py); TDN and K5 FL-ev+web stay pending.

What the fix rewrites: the web notes of the items whose kept notes used a source blocked now, and everything
written from them: i- (FW folder text), iv (FL-ev+web, U5, 30 seeds) and the query web gist --GI- (web CT).
Nothing else reads the web notes.

Subcommands (project root; none calls an LLM):
  scope          items to search again, per newly blocked site, and the folders under those labels
  backup         copies the web generations to data/llm_calls_luna/_pre_frus_fix/ (refuses to overwrite)
  runs [--apply] [--no-iv]  the U5 T/TD run folders that read web text, moved to all_runs_luna_pre_frus_fix/
                 (dry run by default; --no-iv leaves the iv runs, when iv is not regenerated)
  cost           spend so far and the projection with the FL-ev+web descriptions still to write
  fallback [--apply]  every U5 iv description still invalid or missing after generate_web_grounded (2026-12-12:
                 the API ran out of credits with N23812865 of seed 99000011 left) gets hw/'s gv description of the
                 same seed, marked web_fallback with fallback_reason "generation_failed" (dry run by default).
                 A later generate_web_grounded run would treat it as stale and write it again.
  audit          notes before (backup) and after: kept notes per blocked site, the confirmed FRUS case, and word
                 n-grams shared with the collection -> reports/frus_fix_audit.json
  report         reports/frus_fix.md: blocklist, searched-again items, audit, spend, nDCG@5 before and after
"""
import argparse
import collections
import glob
import os
import shutil
from urllib.parse import urlparse

from src.dspy_experiments.common import LUNA_ROOT, PROJECT_ROOT, load_folders, load_json, log, save_json
from src.dspy_experiments.leak_fix import (FWEV_PER_DESCRIPTION, NGRAMS, PRICE_IN, PRICE_OUT, PRICE_SEARCH,
                                           RUNS_ROOT, decode_llm, lm_tokens, metrics_files, ndcg5,
                                           nine_part, notes_of, overlap)

BACKUP_ROOT = os.path.join(LUNA_ROOT, "_pre_frus_fix")
OLD_RUNS_ROOT = os.path.join(PROJECT_ROOT, "all_runs_luna_pre_frus_fix")
AUDIT_PATH = os.path.join(PROJECT_ROOT, "reports", "frus_fix_audit.json")
REPORT_PATH = os.path.join(PROJECT_ROOT, "reports", "frus_fix.md")
QTS = ("T--", "TD-")
BUDGET_NOTE = "about $7.4 left on 2026-12-05 (dissertation_plan.md)"

BACKUP_GLOBS = [
    "web/notes/*.json",
    "web/folder_label_augmentation/2_folder_context/folders.json",
    "web/query_expansion/2_core_themes_and_related_concepts/*.json",
    "web/folder_label_augmentation_with_evidence/2_folder_context/seed_*.json",
    "web/usage/*.json",
]

FRUS_MIRRORS = ("2001-2009.state.gov", "1997-2001.state.gov", "webdoc.sub.gwdg.de", "goodtimesweb.org")
NSA = ("nsarchive.gwu.edu", "nsarchive2.gwu.edu")
# The confirmed same-document case (methodology.tex, sec:web): FRUS 1964-68 vol. XXXI doc. 198 = S35830.
CONFIRMED = {"folders": "N23812975", "topics": ["T18Eval-00011|T", "T18Eval-00011|TD"]}
CONFIRMED_PHRASE = "110 tons of ammunition"     # in A99990085's notes, and in the collection only in S35830


def _host_in(host, domains):
    return any(host == d or host.endswith("." + d) for d in domains)


def site_of(url):
    """'FRUS' (mirrors, archived state.gov, any URL naming FRUS), 'NSA', 'earlier blocklist' or None."""
    from src.dspy_experiments.generation.web_notes import BLOCKED_URLS, domain_blocked
    host = (urlparse(url).hostname or "").lower()
    if _host_in(host, FRUS_MIRRORS) or (BLOCKED_URLS.search(url) and "naraprodstorage" not in url.lower()):
        return "FRUS"
    if _host_in(host, NSA):
        return "NSA"
    return "earlier blocklist" if domain_blocked(url) else None


def kept_sites(rec):
    if rec.get("status") != "ok":
        return set()
    return {s for u in rec.get("sources", []) + rec.get("cited", []) for s in [site_of(u)] if s}


def in_scope(kind, item):
    return kind == "folders" or item.split("|")[1] in ("T", "TD")


# ---------------------------------------------------------------- scope (no call)
def cmd_scope():
    from src.dspy_experiments.generation.web_notes import is_done, items_of, label_of, notes_path
    for kind in ("folders", "topics"):
        items, cache = items_of(kind), load_json(notes_path(kind), {})
        todo = [i for i in items if in_scope(kind, i) and not is_done(cache.get(i, {}), items[i])]
        by = collections.Counter(s for i in todo for s in kept_sites(cache.get(i, {})))
        print(f"{kind}: {len(todo)} to search again; kept notes using {dict(by)}")
        if kind == "folders":
            folders = load_folders()
            n = sum(1 for fid, f in folders.items() if label_of(fid, f) in set(todo))
            print(f"  {n} of {len(folders)} folders carry those labels: up to {n * 30} FL-ev+web descriptions "
                  f"(30 seeds, ~${n * 30 * FWEV_PER_DESCRIPTION:.2f})")
        else:
            print(f"  {', '.join(todo)}")


# ---------------------------------------------------------------- backup
def cmd_backup():
    if os.path.exists(BACKUP_ROOT):
        raise SystemExit(f"{BACKUP_ROOT} exists: it must hold the text from before this fix, so it is not overwritten")
    n = 0
    for pattern in BACKUP_GLOBS:
        for src in sorted(glob.glob(os.path.join(LUNA_ROOT, pattern))):
            dst = os.path.join(BACKUP_ROOT, os.path.relpath(src, LUNA_ROOT))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            n += 1
    log(f"copied {n} files to {BACKUP_ROOT}")


# ---------------------------------------------------------------- runs
def fix_of(name, with_iv=True):
    """True for a U5 T/TD run that reads web text: folder text i- or iv, or query text --GI- (any folder text).
    with_iv=False leaves out the iv runs (iv not regenerated: they keep their old numbers and are not reported)."""
    if not nine_part(name):
        return False
    parts = nine_part(name).split(".")
    table, _, query_set, reranker = decode_llm(*parts[6:])
    if table == "FWEV" and not with_iv:
        return False
    return (parts[0] == "U5" and parts[1] in QTS and not reranker
            and (table in ("FW", "FWEV") or query_set == "QWEB"))


def cmd_runs(apply, with_iv=True):
    names = sorted(n for n in os.listdir(RUNS_ROOT)
                   if os.path.isdir(os.path.join(RUNS_ROOT, n)) and fix_of(n, with_iv))
    by = collections.Counter((k[1], k[6], k[7]) for k in (nine_part(n).split(".") for n in names))
    for (qt, folder, query), n in sorted(by.items()):
        print(f"  {qt}  {folder}.{query:<6} {n:>3} runs")
    pairs = sum(len(metrics_files(os.path.join(RUNS_ROOT, n))) for n in names)
    clash = [n for n in names if os.path.exists(os.path.join(OLD_RUNS_ROOT, n))]
    if clash:
        raise SystemExit(f"{len(clash)} already in {OLD_RUNS_ROOT} (e.g. {clash[0]}): it keeps the runs from before "
                         f"this fix; move or delete it by hand if you mean to redo this")
    print(f"{len(names)} run folders, {pairs} (experiment, seed) pairs: the retrieval --dry-run should report this "
          f"many pairs pending (reports/frus_fix_commands.md step 8)")
    if not apply:
        print("dry run: nothing moved (rerun with --apply)")
        return
    os.makedirs(OLD_RUNS_ROOT, exist_ok=True)
    for n in names:
        shutil.move(os.path.join(RUNS_ROOT, n), os.path.join(OLD_RUNS_ROOT, n))
    log(f"moved {len(names)} run folders to {OLD_RUNS_ROOT}")


# ---------------------------------------------------------------- spend
def searched_again(kind):
    old = load_json(os.path.join(BACKUP_ROOT, "web", "notes", f"{kind}.json"), None)
    if old is None:
        raise SystemExit("no backup: run `leak_fix_frus backup` before the new searches")
    new = load_json(os.path.join(LUNA_ROOT, "web", "notes", f"{kind}.json"), {})
    return old, new, sorted(k for k in new if new[k].get("created_at") != old.get(k, {}).get("created_at"))


def spend():
    rows = []
    for kind in ("topics", "folders"):
        _, new, again = searched_again(kind)
        attempts = [a for k in again for a in new[k].get("attempts", [])]
        rows.append((f"web notes, {kind} ({len(again)} items searched again)",
                     sum((a.get("usage") or {}).get("input_tokens") or 0 for a in attempts),
                     sum((a.get("usage") or {}).get("output_tokens") or 0 for a in attempts),
                     sum(new[k].get("searches", 0) for k in again)))
    for side, name in (("folders", "i- (FW folder text)"), ("queries", "--GI- (web CT)")):
        u = load_json(os.path.join(LUNA_ROOT, "web", "usage", f"{side}.json"), {})
        if u != load_json(os.path.join(BACKUP_ROOT, "web", "usage", f"{side}.json"), {}):
            rows.append((name, *lm_tokens(u), 0))
    seeds = os.path.join("web", "folder_label_augmentation_with_evidence", "2_folder_context", "seed_*.json")
    before = {os.path.basename(p): load_json(p, {}).get("usage") or {} for p in glob.glob(os.path.join(BACKUP_ROOT, seeds))}
    after = {os.path.basename(p): load_json(p, {}).get("usage") or {} for p in glob.glob(os.path.join(LUNA_ROOT, seeds))}
    both = [k for k in after if k in before]
    din = sum((after[k].get("input_tokens") or 0) - (before[k].get("input_tokens") or 0) for k in both)
    dout = sum((after[k].get("output_tokens") or 0) - (before[k].get("output_tokens") or 0) for k in both)
    rows.append(("iv (FL-ev+web U5, 30 seeds, stale descriptions only)", max(din, 0), max(dout, 0), 0))
    return [(n, i, o, s, (i * PRICE_IN + o * PRICE_OUT) / 1e6 + s * PRICE_SEARCH) for n, i, o, s in rows]


def cmd_cost():
    from src.dspy_experiments.common import evidence_path
    from src.dspy_experiments.generation.generate_folder_grounded import RANDOM_SEED_LIST
    from src.dspy_experiments.generation.generate_web import WEB_ROOT, notes
    from src.dspy_experiments.generation.web_notes import label_of
    total = 0
    for name, tin, tout, s, d in spend():
        total += d
        print(f"  {name:<58} in {tin:>11,} out {tout:>9,} searches {s:>4}  ${d:6.2f}")
    folders, cache = load_folders(), notes("folders")
    label = {fid: label_of(fid, f) for fid, f in folders.items()}
    stale = 0
    for seed in RANDOM_SEED_LIST:
        data = load_json(evidence_path(WEB_ROOT, seed), {"folders": {}})["folders"]
        stale += sum(1 for fid in folders if cache[label[fid]]["status"] == "ok"
                     and (fid not in data
                          or (data[fid].get("web_fallback") and data[fid].get("fallback_reason") != GENERATION_FAILED)
                          or (not data[fid].get("web_fallback")
                              and data[fid].get("notes_created_at") != cache[label[fid]]["created_at"])))
    todo = stale * FWEV_PER_DESCRIPTION
    print(f"spent so far: ${total:.2f}; iv descriptions still to write: {stale} (~${todo:.2f}); projected total "
          f"${total + todo:.2f}. Budget: {BUDGET_NOTE}")


# ---------------------------------------------------------------- fallback
GENERATION_FAILED = "generation_failed"


def cmd_fallback(apply):
    """Invalid or missing iv descriptions (U5) -> hw/'s gv description of the same seed and folder."""
    import copy
    from src.dspy_experiments.common import evidence_path
    from src.dspy_experiments.generation.generate_folder_grounded import RANDOM_SEED_LIST
    from src.dspy_experiments.generation.generate_web import HW_ROOT, WEB_ROOT
    from src.dspy_experiments.generation.web_notes import label_of
    folders = load_folders()
    total = 0
    for seed in RANDOM_SEED_LIST:
        path = evidence_path(WEB_ROOT, seed)
        data = load_json(path, None)
        if data is None:
            raise SystemExit(f"{path} not found: generate_web_grounded has not written seed {seed}")
        todo = [fid for fid in folders if not data["folders"].get(fid, {}).get("valid")]
        if not todo:
            continue
        hw = load_json(evidence_path(HW_ROOT, seed), None)
        if hw is None:
            raise SystemExit(f"{evidence_path(HW_ROOT, seed)} not found: hw/'s gv is the fallback")
        for fid in todo:
            rec = hw["folders"].get(fid)
            if not rec or not rec.get("valid"):
                raise SystemExit(f"seed {seed} {fid}: hw/'s gv description is not valid either")
            print(f"  seed {seed:>10} {fid}: iv invalid or missing -> hw/'s gv ({rec['parsed']['core_themes'][:60]}...)")
            data["folders"][fid] = {**copy.deepcopy(rec), "program": "hw", "web_fallback": True,
                                    "fallback_reason": GENERATION_FAILED,
                                    "web_label": label_of(fid, folders[fid])}
        total += len(todo)
        if apply:
            save_json(path, data)
    print(f"{total} iv descriptions given hw/'s gv" + ("" if apply else " (dry run: nothing written; rerun with --apply)"))


# ---------------------------------------------------------------- audit and report
def confirmed_case(cache_f, cache_t):
    from src.dspy_experiments.generation.web_notes import label_of
    folders = load_folders()
    lab = label_of(CONFIRMED["folders"], folders[CONFIRMED["folders"]])
    lab_a = label_of("A99990085", folders["A99990085"])
    return {f"{CONFIRMED['folders']} ({lab})": sorted(kept_sites(cache_f.get(lab, {}))),
            **{t: sorted(kept_sites(cache_t.get(t, {}))) for t in CONFIRMED["topics"]},
            f"A99990085 ({lab_a}) notes contain '{CONFIRMED_PHRASE}'":
                CONFIRMED_PHRASE in (cache_f.get(lab_a, {}).get("notes") or "").lower()}


def cmd_audit():
    out, caches = {}, {}
    for kind in ("topics", "folders"):
        old, new, again = searched_again(kind)
        old = {k: r for k, r in old.items() if in_scope(kind, k)}
        new = {k: r for k, r in new.items() if in_scope(kind, k)}
        caches[kind] = (old, new)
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
        out[kind] = {"items": len(new), "searched_again": len([k for k in again if in_scope(kind, k)]),
                     "status_after": dict(collections.Counter(r.get("status") for r in new.values())),
                     "dropped_after": sorted(k for k, r in new.items() if r.get("status") == "dropped"),
                     "notes_using_blocked_sites": sites,
                     "ngram_overlap": {v: {str(n): {"notes": len(d), "examples": dict(list(d.items())[:15])}
                                           for n, d in by_n.items()} for v, by_n in ov.items()}}
    out["confirmed_case"] = {v: confirmed_case(caches["folders"][i], caches["topics"][i])
                             for i, v in enumerate(("before", "after"))}
    save_json(AUDIT_PATH, out)
    log(f"-> {AUDIT_PATH}")
    for kind in ("topics", "folders"):
        a = out[kind]
        print(f"{kind}: {a['searched_again']} searched again; after: {a['status_after']}; kept notes using blocked "
              f"sites before {a['notes_using_blocked_sites']['before']}, after {a['notes_using_blocked_sites']['after']}")
    print(f"confirmed FRUS case: {out['confirmed_case']}")


def cmd_report():
    from src.dspy_experiments.generation.web_notes import BLOCKED_DOMAINS, BLOCKED_URLS
    audit = load_json(AUDIT_PATH, None)
    if audit is None:
        raise SystemExit("run `leak_fix_frus audit` first")
    L = ["# Second web-leak fix (2026-12-12): FRUS mirrors and the National Security Archive", "",
         "Generated by `python3 -m src.dspy_experiments.leak_fix_frus report`. Commands: "
         "`reports/frus_fix_commands.md`. T and TD, U5 only; old generations in `data/llm_calls_luna/_pre_frus_fix/`, "
         "old runs in `all_runs_luna_pre_frus_fix/`.", "",
         "## 1. Blocklist", "",
         f"Domains (search filter and check after each call): {', '.join(f'`{d}`' for d in BLOCKED_DOMAINS)}. "
         f"URLs matching `{BLOCKED_URLS.pattern}` are checked after each call.", ""]
    for kind in ("topics", "folders"):
        a = audit[kind]
        s = a["notes_using_blocked_sites"]
        L += [f"**{kind}** ({'T and TD' if kind == 'topics' else 'one per label'}): {a['items']} items, "
              f"{a['searched_again']} searched again; status after: {a['status_after']}"
              + (f"; dropped: {', '.join(a['dropped_after'][:20])}" if a["dropped_after"] else "") + ".", "",
              "| Kept notes whose sources include | before | after |", "|---|---|---|"]
        for site in ("FRUS", "NSA", "earlier blocklist", "any blocked site"):
            L.append(f"| {site} | {s['before'].get(site, 0)} | {s['after'].get(site, 0)} |")
        L += ["", "| Notes sharing a word n-gram with the collection | before | after |", "|---|---|---|"]
        for n in map(str, NGRAMS):
            L.append(f"| {n}-gram | {a['ngram_overlap']['before'][n]['notes']} | {a['ngram_overlap']['after'][n]['notes']} |")
        L.append("")
    L += ["## 2. Confirmed same-document case", "", "| Item | before | after |", "|---|---|---|"]
    for k in audit["confirmed_case"]["before"]:
        L.append(f"| {k} | {audit['confirmed_case']['before'][k]} | {audit['confirmed_case']['after'][k]} |")
    L += ["", "## 3. Spend (standard prices)", "", "| Step | input tokens | output tokens | searches | $ |",
          "|---|---|---|---|---|"]
    total = 0
    for name, tin, tout, srch, d in spend():
        total += d
        L.append(f"| {name} | {tin:,} | {tout:,} | {srch} | {d:.2f} |")
    L += [f"| **total** | | | | **{total:.2f}** |", "", "## 4. nDCG@5 before and after", "",
          "Mean over topics of each topic's mean over seeds; Δ = after − before; + / − = topics whose nDCG@5 rose / fell.",
          "", "| Run | before | after | Δ | + | − |", "|---|---|---|---|---|---|"]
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
        L.append(f"| `{name}` | {b:.4f} | {a:.4f} | {a - b:+.4f} | {up} | {down} |")
    if missing:
        L += ["", f"{len(missing)} moved runs have no complete new run yet (e.g. `{missing[0]}`)."]
    open(REPORT_PATH, "w", encoding="utf-8").write("\n".join(L) + "\n")
    log(f"-> {REPORT_PATH} ({len(names) - len(missing)} runs compared, {len(missing)} missing)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["scope", "backup", "runs", "cost", "fallback", "audit", "report"])
    ap.add_argument("--apply", action="store_true",
                    help="runs: move the folders; fallback: write the seed files (default: dry run)")
    ap.add_argument("--no-iv", action="store_true", help="runs: leave the iv (FL-ev+web) runs in place")
    args = ap.parse_args()
    {"scope": cmd_scope, "backup": cmd_backup, "runs": lambda: cmd_runs(args.apply, not args.no_iv), "cost": cmd_cost,
     "fallback": lambda: cmd_fallback(args.apply), "audit": cmd_audit, "report": cmd_report}[args.command]()


if __name__ == "__main__":
    main()
