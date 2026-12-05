# Filing with the Records Classification Handbook (2026-12-05): commands to run

Reviewer comment: FL gives the LLM a spreadsheet of code meanings, while the documents that define the codes (the State
Department's Records Classification Handbooks, 1963 and 1965 editions, on NARA's site) say much more. This tests that
with one new query-side arm, **QHB**:

- **Prompt:** `PredictFilingHandbook`. It is FL's hand-written prompt, plus one sentence on the handbook.
- **Code list:** each code's line also carries its handbook entry: what it covers, what it includes, and SEE
  cross-references.
- **Edition:** the 1965 handbook when the code's folders have a `label1965`, the 1963 one when they only have a
  `label1963`.
- **Lookup:** the entry is found by that label (the printed title), not by the code.

Everything else is unchanged:

- the same 378 codes and outputs, and the query text is built the same way;
- zero-shot, no GEPA;
- T and TD on the uniform sample (U5);
- the FL and DOCFL columns of PLAIN, FLAUG and FLEV, against the same runs with FL's filing.

**Run names:** query set `handbook`, suffix code `M-`. So FL is `-F-M-` and DOCFL is `HF-M-`, for example
`U5.T--.-.----.-.b.--.-F-M-.-` against `U5.T--.-.----.-.b.--.-F---.-`.

**Budget:** ~$0.3 estimated (27.8k prompt tokens a call, FL 13.5k; 90 calls), hard cap $3, of the ~$7.4 left after the leak fix.

Everything else the entries could help (the folder side, QWEB, reranks, TDN) is in `reports/handbook_followups.md`.

Run from the project root, with the environment active:

```bash
cd ~/mestrado/SUSHI_Information_Retrieval_Archives
conda activate sushi
```

## 0. Review the entries (no LLM)

The entries are already extracted (`data/folders_metadata/snc_handbook_entries.json`). The OCR text of each PDF page is
cached next to the PDFs as `handbook_<year>_pages.json`.

Read `reports/handbook_code_entries_review.md`. It has these sections:

1. **Codes looked up by code (13).** These are among the 58 codes with no `label<year>`, so the lookup used the code.
   They go into the prompt only once you approve them.
2. **Label matches to check (21).** Either the printed title is less similar, or the title shared an OCR line with
   another column's code, so the text below it may belong to that other code (e.g. `ORG 11` has `ORG 8`'s text).
3. **Codes with no entry (54).** They keep the code-list meaning only: 45 of the 58 label-less codes, the 3 AID codes of
   1963 (scrambled tables), and a few codes whose title the OCR lost.
4. **All other entries (290).** Spot-check some; the OCR is noisy in places (e.g. `POL`'s instructions).
5. **Category headings (V, PS, PPT).** These categories have codes in the collection but no folder of their own, so
   their instructions get one line each.

**Done on 2026-12-05.** The review was applied as follows:

- **Approved (12 code matches):** `BUD`, `ECIN`, `EP`, `ES`, `FMGT`, `FSE`, `OS`, `PER 12`, `PET`, `PO`, `PPB` and
  `SP 13`. Each is the right entry.
- **Rejected (7):**
  - `ORG 11`: it had ORG 8's text, because the OCR merged the two columns.
  - `TR`, `POL`, `TP`, `INCO`, `PER` and `CR`: the OCR garbled their category instructions.

A rejected code keeps exactly FL's line, `CODE | MEANING`. It stays in the list and can still be chosen; only the
handbook text is left out. The other matches to check are the right entries with OCR'd titles (`El ECTIOMS` =
ELECTIONS). Instructions now stop where the category's outline or its arrangement rules begin.

**Result:** 246 of 378 codes carry an entry. The code list is 381 lines and about 12.4k words.

To change anything:

```bash
python3 -m src.dspy_experiments.handbook approve CODE ...    # a code match goes in
python3 -m src.dspy_experiments.handbook reject CODE ...     # an entry stays out (the code keeps FL's line)
python3 -m src.dspy_experiments.handbook show | less         # the exact code_list the prompt gets
```

Codes with a space are quoted (`"ORG 11"`). Approvals and rejections survive a new `extract`, which you only need again
if `handbook.py` changes.

## 1. Generate QHB's filing, T and TD (~$0.3; LLM)

```bash
nohup python3 -m src.dspy_experiments.generation.generate_query_side --handbook --query-types T TD \
    > data/llm_calls_luna/logs/handbook_fl.out 2>&1 &
tail -f data/llm_calls_luna/logs/handbook_fl.out
```

What the log should show:

- **First line:** the code list's size (about 381 lines and 13k words; the whole prompt is about 28k tokens a call).
- **Validity:** `[T] folder_label: 45/45 valid`, then the same for `[TD]`.
- **Last line:** the billed tokens and their price. They are also saved to
  `data/llm_calls_luna/handbook/usage/query_side_folder_label.json`.

Output goes to `data/llm_calls_luna/handbook/query_expansion/1_doc_folder_hip/{T,TD}.json`. hw's HyDE passages are
copied in, marked `copied_from`, so DOCFL differs from hw's DOCFL only in the filing.

**Cap:** if T alone goes over $1.5 (check the first `round` lines and the usage file), stop it (`kill %1`) and tell
me. If the run is interrupted, rerun the same command: valid topics are kept, and cached calls are free.

This run also fixes token logging. Until now `generate_query_side` logged `{}` and 0 tokens per record, because an
outer `dspy.track_usage()` blocks per-prediction usage. That is why the leak fix's report showed FL at $0.00. Now
every prediction's billed tokens are summed.

## 2. Retrieval runs (no LLM; GPU; hours)

One process at a time.

```bash
python3 -m src.dspy_experiments.running_experiments --query-types T TD --query-set handbook \
    --tables PLAIN FLAUG FLEV --dry-run        # expect 86 experiments; 1884 (experiment, seed) pairs pending
nohup python3 -m src.dspy_experiments.running_experiments --query-types T TD --query-set handbook \
    --tables PLAIN FLAUG FLEV > data/llm_calls_luna/logs/handbook_runs.out 2>&1 &
tail -f data/llm_calls_luna/logs/handbook_runs.out
```

If a run fails, rerun the same command: finished (experiment, seed) pairs are skipped.

## 3. Report (no LLM, ~1 min)

```bash
python3 -m src.dspy_experiments.handbook report       # -> reports/handbook_fl.md
```

`reports/handbook_fl.md` has:

1. the entries (per edition, approvals, rejections);
2. the spend;
3. how often the filing changed (overlap of the code sets per topic);
4. nDCG@5 for every QHB run against its FL run, per table and column and run by run, with Δ and topics up and down;
5. two T examples (largest gain and largest loss on PLAIN ALLFL BM25), with the code lines the model read.

Nothing is committed. When you commit, add files by path (`all_runs_luna*` is large). The new files are:

- `src/dspy_experiments/handbook.py`;
- `data/folders_metadata/snc_handbook_entries.json` and `data/folders_metadata/snc_files/handbook_*_pages.json`;
- `data/llm_calls_luna/handbook/`;
- the `-F-M-` / `HF-M-` runs.
