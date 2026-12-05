# Reviewer fixes (2026-12-04): commands to run

Two reviewer comments, fixed for **T and TD** only (TDN and K5 FL-ev+web wait: `reports/rerun_after_leak_fix.md`):

1. **Web leak.** The web search blocked SUSHI/NTCIR, FRUS and NARA's catalogue, but not the rest of
   `archives.gov`, Brown (`brown.edu`) or the Opening the Archives copy at UEM (`cdo.comcap.uem.br`). Before
   the fix, 297 folder labels' notes and 13 topic items' notes (11 T/TD) used one of these as a source. Those
   items are searched again with the larger blocklist, and everything written from their notes is written again
   (FW, web CT, FL-ev+web U5). Every other item keeps its notes.
2. **Code list.** FL's `code_list` had 320 of the collection's 378 codes: the 58 codes with no
   `label_parent_expanded` were dropped. Their meaning now comes from their folder labels
   (`reports/code_list_378_review.md`), and FL is generated again for T and TD.

Budget: about $12.4 estimated, $16 hard cap (step 6 checks it).

Run everything from the project root, in order, with the environment active:

```bash
cd ~/mestrado/SUSHI_Information_Retrieval_Archives
conda activate sushi
mkdir -p data/llm_calls_luna/logs
```

Each `nohup` step writes a log; follow it with `tail -f <log>`, and wait for it to end (the last line says
`done` or a total) before the next step.

## 0. Merge the run folders split by the rename (no LLM, ~1 min)

When the rename commit (8b091480) was pulled, git moved only the tracked files (aggregates, `info.json`) to the
new folder names. The per-seed metrics (`Random*_TopicsFolderMetrics.json`, the runner's resume marker) and
`runs/` stayed in 2,076 untracked folders with the old names, so the runner would think no run is done. This
moves them into the new-name folders; it overwrites nothing.

```bash
python3 scripts/merge_renamed_runs.py            # dry run: expect "2076 would be merged", no conflicts
python3 scripts/merge_renamed_runs.py --apply
```

## 1. Back up the generations the fixes rewrite (no LLM)

Copies the web notes, FW / web CT / FL-ev+web text, FL text and usage files to `data/llm_calls_luna/_pre_leak_fix/`
(the "before" of the report). It refuses to run twice.

```bash
python3 scripts/merge_renamed_runs.py --apply
```

## 2. FL with the 378-code list (~$0.06)

```bash
nohup python3 -m src.dspy_experiments.generation.generate_query_side --out hw --arms folder_label --redo \
    --query-types T TD > data/llm_calls_luna/logs/leakfix_fl378.out 2>&1 &
tail -f data/llm_calls_luna/logs/leakfix_fl378.out
```

Expect `[T] folder_label: 45/45 valid` and `[TD] folder_label: 45/45 valid`. The file is saved at the end of
each query type; if the run stops in the middle, rerun it **without `--redo`** (with it, T would be generated again).

## 3. Topic web notes, T and TD (~$0.25)

```bash
python3 -m src.dspy_experiments.generation.web_notes --kind topics --query-types T TD --dry-run   # expect 11 to search
nohup python3 -m src.dspy_experiments.generation.web_notes --kind topics --query-types T TD \
    > data/llm_calls_luna/logs/leakfix_web_topics.out 2>&1 &
tail -f data/llm_calls_luna/logs/leakfix_web_topics.out
python3 -m src.dspy_experiments.generation.web_notes --kind topics --summary
```

The first item is searched alone: if the API rejects the new `blocked_domains`, the run stops there with a
message (then rerun with `--no-filter`: the check after each call still drops blocked sources).

## 4. Folder web notes (~$6)

```bash
python3 -m src.dspy_experiments.generation.web_notes --kind folders --dry-run   # expect 297 to search
nohup python3 -m src.dspy_experiments.generation.web_notes --kind folders \
    > data/llm_calls_luna/logs/leakfix_web_folders.out 2>&1 &
tail -f data/llm_calls_luna/logs/leakfix_web_folders.out
python3 -m src.dspy_experiments.generation.web_notes --kind folders --summary
```

If the log ends with "items ended in an API error", rerun the same command (it searches only those).

## 5. FW text and web CT (~$0.15)

Only the folders and topics whose notes changed are written again (each record keeps its notes' date). TDN's
notes did not change, so TDN's web CT is not called.

```bash
nohup python3 -m src.dspy_experiments.generation.generate_web --side folders \
    > data/llm_calls_luna/logs/leakfix_fw_text.out 2>&1 &
tail -f data/llm_calls_luna/logs/leakfix_fw_text.out
nohup python3 -m src.dspy_experiments.generation.generate_web --side queries \
    > data/llm_calls_luna/logs/leakfix_web_ct.out 2>&1 &
tail -f data/llm_calls_luna/logs/leakfix_web_ct.out
```

## 6. Spend check (no LLM): stop here if the projection is over $16

```bash
python3 -m src.dspy_experiments.leak_fix cost
```

It prints the spend so far (notes, FL, FW, CT) and the FL-ev+web descriptions still to write with their cost
(~$0.00047 each, measured on the first U5 run); about 426 folders × 30 seeds ≈ $6 is expected.

## 7. FL-ev+web, uniform sample (U5), 30 seeds (~$6)

```bash
python3 -m src.dspy_experiments.generation.generate_web_grounded --dry-run    # descriptions to write per seed
nohup python3 -m src.dspy_experiments.generation.generate_web_grounded \
    > data/llm_calls_luna/logs/leakfix_fwev.out 2>&1 &
tail -f data/llm_calls_luna/logs/leakfix_fwev.out
```

The last lines give the tokens billed by this run and their price. A label whose notes were dropped in step 4
gets hw/'s FL-ev text for its folders (`web_fallback`), as FW does.

## 8. Move the affected runs aside (no LLM)

The 408 run folders the fixes change (T and TD: every hw FL/DOCFL column, U5 and K5 FL-ev; every U5 FW and FWEV
run; every QWEB run) go to `all_runs_luna_pre_leak_fix/`, so the runner computes them again and the report can
compare.

```bash
python3 -m src.dspy_experiments.leak_fix runs            # dry run: per group, and the (experiment, seed) pairs
python3 -m src.dspy_experiments.leak_fix runs --apply
```

## 9. Retrieval runs (no LLM; GPU; hours)

One process at a time (BM25 index folders are named after the current second). Check with `--dry-run` first:
the pending pairs of the two commands together must equal the pairs step 8 printed; every other run of these
tables is skipped because its metrics exist.

```bash
# U5: every table with an affected run, hw and web query sets
python3 -m src.dspy_experiments.running_experiments --query-types T TD --query-set hw web \
    --tables PLAIN FLAUG FLEV FLEVOWN FLOPTCV FLOPTALL FDQ FDQK FDQF FDQKF FW FWEV --dry-run
nohup python3 -m src.dspy_experiments.running_experiments --query-types T TD --query-set hw web \
    --tables PLAIN FLAUG FLEV FLEVOWN FLOPTCV FLOPTALL FDQ FDQK FDQF FDQKF FW FWEV \
    > data/llm_calls_luna/logs/leakfix_runs_u5.out 2>&1 &
tail -f data/llm_calls_luna/logs/leakfix_runs_u5.out

# K5: FL-ev's FL column only (K5 FL-ev+web is left out)
python3 -m src.dspy_experiments.running_experiments --sampling uneven --tables FLEV --query-types T TD --dry-run
nohup python3 -m src.dspy_experiments.running_experiments --sampling uneven --tables FLEV --query-types T TD \
    > data/llm_calls_luna/logs/leakfix_runs_k5.out 2>&1 &
tail -f data/llm_calls_luna/logs/leakfix_runs_k5.out
```

If a run fails, rerun the same command: finished (experiment, seed) pairs are skipped.

## 10. Audit and report (no LLM, ~5 min)

```bash
python3 -m src.dspy_experiments.leak_fix audit     # -> reports/leak_fix_audit.json
python3 -m src.dspy_experiments.leak_fix report    # -> reports/leak_fix.md
```

`reports/leak_fix.md` has:

- the blocklist and the items searched again;
- kept notes per blocked site, before and after;
- notes sharing 8-, 12- and 16-word sequences with the collection. 8 words already catch shared names
  ("the u s embassy in rio de janeiro"), and 16 catch copied text;
- the spend;
- nDCG@5 before and after for every moved run.

Nothing is committed. When you commit, add files by path (`all_runs_luna*` is large); the backups
(`data/llm_calls_luna/_pre_leak_fix/`, `all_runs_luna_pre_leak_fix/`) are in `.gitignore`.
