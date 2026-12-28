# FRUS leak fix (2026-12-12): commands to run

**The leak.** The web search blocked FRUS (*Foreign Relations of the United States*) only at
`history.state.gov`. Its copies stayed open:

- FRUS on the archived State Department sites (`2001-2009.state.gov/r/pa/ho/frus/`, `1997-2001.state.gov`);
- the FRUS mirrors `webdoc.sub.gwdg.de` and `goodtimesweb.org`;
- FRUS PDFs elsewhere (Scribd, university sites).

FRUS reprints documents of this collection. FRUS 1964–68 vol. XXXI doc. 198 is collection document S35830, and
doc. 209 is S40775. Both are in folder N23812975, which has relevance 3 for T18Eval-00011. The notes of
N23812975's label, of A99990085's label and of T18Eval-00011 (T and TD) were written from that FRUS page.

**The fix (already in the code).** `src/dspy_experiments/generation/web_notes.py` now blocks more sources.

- **Domains, in the search filter and in the check after each call:**
  - `2001-2009.state.gov` and `1997-2001.state.gov`, whole sites, because the filter takes domains only;
  - `webdoc.sub.gwdg.de` and `goodtimesweb.org`;
  - `nsarchive.gwu.edu` and `nsarchive2.gwu.edu`. The National Security Archive is not FRUS, but it reprints
    declassified U.S. documents on Brazil from 1963–1973, the same kind of source. It adds 27 labels that no
    FRUS rule would catch. Remove its two domains before step 3 if you want FRUS only.
- **URLs, in the check after each call:** any URL naming FRUS (`frus` as a word, so "frustra" is not caught),
  and the Office of the Historian paths `/r/pa/ho/` and `/about_state/history/vol_` on any site.

**What reruns.** The rule is the one the 2026-12-04 fix used:
- **Web notes.** An item is searched again only if its kept notes used a source blocked now. Every other item
  keeps its notes.
- **Generations.** Only text written from changed notes is written again: `i-` (folder text with web notes),
  `iv` (folder text with sampled docs and web notes, U5, 30 seeds) and the query web gist `--GI-`. No other
  generation reads the web notes.
- **Runs.** The rerun covers the 150 U5 T/TD runs that read that text.
- **Scope.** As before, T and TD only: TDN and K5 `iv` stay pending (`reports/rerun_after_leak_fix.md`).

| Step | Items | Est. cost (standard prices) |
|---|---|---|
| 3. topic web notes, T/TD | 10 items | ~$0.16 |
| 4. folder web notes | 382 labels (355 FRUS, 87 NSA; some use both) | ~$7.0 |
| 5. `i-` text and `--GI-` web gist | ~506 folders, 10 topic items | ~$0.2 |
| 7. `iv` descriptions (U5, 30 seeds) | ≤ 15,180 (506 folders × 30) | ~$7.1 |
| **total** | | **~$14.4** |

The estimates scale the measured spend of the 2026-12-04 fix (`reports/leak_fix.md` §3: $0.018 per folder label,
$0.016 per topic item, $0.00047 per `iv` description).

> **Budget.** About $7.4 was left on 2026-12-05. Steps 3–5 (~$7.4) use nearly all of that, so step 7 (`iv`)
> needs more budget. Step 6 checks the spend before `iv`; if `iv` cannot be paid, follow the "without iv"
> lines: the `iv` runs keep their old numbers and are reported as n/a.

Run everything from the project root, in order:

```bash
cd ~/mestrado/SUSHI_Information_Retrieval_Archives
conda activate sushi
mkdir -p data/llm_calls_luna/logs
```

Each `nohup` step writes a log. Follow it with `tail -f <log>`, and wait for the last line (`done` or a total)
before you start the next step.

## 1. Scope (no LLM)

```bash
python3 -m src.dspy_experiments.leak_fix_frus scope
```

Expect `folders: 382 to search again`, `506 of 1336 folders`, and `topics: 10 to search again`. The 10 topic items
are 9|TD, 11|T, 11|TD, 12|T, 12|TD, 13|T, 13|TD, 27|T, 27|TD and 36|TD.

## 2. Back up the web generations (no LLM)

This step copies the web notes, the `i-`, `--GI-` and U5 `iv` text, and the usage files to
`data/llm_calls_luna/_pre_frus_fix/`. They are the "before" side of the audit and the report. The step refuses
to run twice.

```bash
python3 -m src.dspy_experiments.leak_fix_frus backup
```

## 3. Topic web notes, T and TD (~$0.16)

Keep `--query-types T TD`: without it, TDN's items are searched too.

```bash
python3 -m src.dspy_experiments.generation.web_notes --kind topics --query-types T TD --dry-run   # expect 10 to search
nohup python3 -m src.dspy_experiments.generation.web_notes --kind topics --query-types T TD \
    > data/llm_calls_luna/logs/frusfix_web_topics.out 2>&1 &
tail -f data/llm_calls_luna/logs/frusfix_web_topics.out
python3 -m src.dspy_experiments.generation.web_notes --kind topics --summary
```

The first item is searched alone. If the API rejects the new `blocked_domains` (for example the subdomains of
`state.gov`), the run stops there with a message. In that case, rerun with `--no-filter`. The check after each
call still catches blocked sources, but more items may then leak twice and be dropped, which gives them
the text without web notes.

## 4. Folder web notes (~$7.0)

```bash
python3 -m src.dspy_experiments.generation.web_notes --kind folders --dry-run   # expect 382 to search
nohup python3 -m src.dspy_experiments.generation.web_notes --kind folders \
    > data/llm_calls_luna/logs/frusfix_web_folders.out 2>&1 &
tail -f data/llm_calls_luna/logs/frusfix_web_folders.out
python3 -m src.dspy_experiments.generation.web_notes --kind folders --summary
```

If the log ends with "items ended in an API error", rerun the same command: it searches only those items. The
`--summary` line "blocked sources by site" should list no kept source; a blocked site there only means an
attempt that was retried or dropped.

## 5. `i-` folder text and `--GI-` web gist (~$0.2)

Only the folders and topics whose notes changed are written again: each record keeps its notes' date. TDN's
notes did not change, so no TDN call is made.

```bash
nohup python3 -m src.dspy_experiments.generation.generate_web --side folders \
    > data/llm_calls_luna/logs/frusfix_fw_text.out 2>&1 &
tail -f data/llm_calls_luna/logs/frusfix_fw_text.out
nohup python3 -m src.dspy_experiments.generation.generate_web --side queries \
    > data/llm_calls_luna/logs/frusfix_web_ct.out 2>&1 &
tail -f data/llm_calls_luna/logs/frusfix_web_ct.out
```

## 6. Spend check (no LLM): decide on `iv`

```bash
python3 -m src.dspy_experiments.leak_fix_frus cost
python3 -m src.dspy_experiments.generation.generate_web_grounded --dry-run    # iv descriptions to write per seed
```

The first command prints the spend so far and the `iv` descriptions still to write, with their cost. If the
budget covers them, go on to step 7. If not, skip step 7 and use the "without iv" lines in steps 8 and 9.

## 7. `iv`: folder text from sampled docs and web notes, U5, 30 seeds (~$7.1)

```bash
nohup python3 -m src.dspy_experiments.generation.generate_web_grounded \
    > data/llm_calls_luna/logs/frusfix_iv.out 2>&1 &
tail -f data/llm_calls_luna/logs/frusfix_iv.out
```

Only the descriptions of folders whose label was searched again are written again; the rest are kept. The last
lines give the tokens billed and their price. A label whose notes were dropped in step 4 gives its folders
the `gv` description of the same seed (`web_fallback`).

## 8. Move the affected runs aside (no LLM)

The runs that read web text (U5, T and TD) go to `all_runs_luna_pre_frus_fix/`, so the runner computes them
again and the report can compare old and new.

```bash
python3 -m src.dspy_experiments.leak_fix_frus runs            # with iv: 150 run folders, 3456 pairs
python3 -m src.dspy_experiments.leak_fix_frus runs --apply
# without iv: 126 run folders, 2736 pairs
python3 -m src.dspy_experiments.leak_fix_frus runs --no-iv
python3 -m src.dspy_experiments.leak_fix_frus runs --no-iv --apply
```

The 150 folders, per query type (T and TD):
- `--GI-` on `--` (10 runs), `g-` (10) and `gv` (3);
- `i-` with `-----`, `--G--`, `--GI-` and `-F---` (10 runs each);
- `iv` with the same four query texts (3 runs each).

## 9. Retrieval runs (no LLM; GPU; hours)

> **2026-12-13:** the runner now has the config `W.TOFS.s---2.-`, and `--configs` defaults to every config, so
> the commands below would also run it. Use the version with the explicit `--configs` list in
> `reports/doc_side_runs_commands.md` step 3 (steps 1–4 there also cover the `iv` fallback and steps 8–10 here).

Run one process at a time: the BM25 index folders are named after the current second. Before the move, the
dry run reported 0 pairs pending; after it, it must report the pair count step 8 printed.

```bash
# with iv
python3 -m src.dspy_experiments.running_experiments --query-types T TD --query-set hw web \
    --tables PLAIN FLAUG FLEV FW FWEV --dry-run                       # expect 3456 pairs pending
nohup python3 -m src.dspy_experiments.running_experiments --query-types T TD --query-set hw web \
    --tables PLAIN FLAUG FLEV FW FWEV > data/llm_calls_luna/logs/frusfix_runs.out 2>&1 &
tail -f data/llm_calls_luna/logs/frusfix_runs.out

# without iv: the same two commands with --tables PLAIN FLAUG FLEV FW  (expect 2736 pairs pending)
```

If a run fails, rerun the same command: pairs already finished are skipped.

## 10. Audit and report (no LLM, ~5 min)

```bash
python3 -m src.dspy_experiments.leak_fix_frus audit     # -> reports/frus_fix_audit.json
python3 -m src.dspy_experiments.leak_fix_frus report    # -> reports/frus_fix.md
```

`reports/frus_fix.md` has:

- the blocklist, and the items searched again and their status;
- kept notes per blocked source (FRUS, NSA, the earlier blocklist), before and after. Every "after" count
  should be 0;
- the confirmed case before and after: the sources of N23812975's and T18Eval-00011's notes, and whether
  A99990085's notes still contain "110 tons of ammunition";
- notes sharing 8-, 12- and 16-word sequences with the collection;
- the spend;
- nDCG@5 before and after for every moved run.

## 11. Then, in the paper

- **`paper_analysis/sections/methodology.tex`, `sec:web`.** Remove the red FRUS `\todo` once the "after" counts
  are 0. Then check these numbers against `reports/frus_fix.md`:
  - "none of the 1,068 folder notes and none of the 90 T and TD topic notes list a blocked site";
  - the 16-gram sentence ("2 folder notes").
- **If `iv` was skipped.** Report the U5 `iv` cells as n/a, as for K5 `iv`.
- **Tables.** Build them from `all_runs_luna/` only. The old runs in `all_runs_luna_pre_frus_fix/` are the
  "before" side of the report only.

Nothing is committed. When you commit, add files by path, because `all_runs_luna*` is large. The backups
(`data/llm_calls_luna/_pre_frus_fix/`, `all_runs_luna_pre_frus_fix/`) are in `.gitignore`.

## Still pending after this fix

These are also listed in `reports/rerun_after_leak_fix.md`:

- **TDN topic notes.** They are not searched again. The TDN topic notes that used FRUS or NSA stay as they are,
  along with TDN's `--GI-` text and runs.
- **K5 `iv`.** It was already stale after the first fix, and it gets more stale now.
- **`all_runs_luna_rerank/` and `all_runs_luna_fix/`.** Their web runs are not rerun. The paper does not
  report them.
