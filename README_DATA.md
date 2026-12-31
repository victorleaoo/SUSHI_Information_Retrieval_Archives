# Data for the web app

The repository holds everything the web app (`streamlit run web_app/app_sushi.py`) needs, but not the full
experiment outputs: those are about 8 GB. This file says what was left out and how to add it.

One file must be downloaded first: `data/items_metadata/itemsV1.2.json` (207 MB, too large for GitHub; link in
`README.md`). The Collection Viewer and the Training Set Viewer need it; the experiment viewers work without it.

## What is in the repository

- **Every run's results** (`all_runs/`: 146 baselines without LLM; `all_runs_luna/`: 3,344 runs): the summary files the
  app reads (`info.json`, `*overall_stats.json`, `topics_mean_margin.json`, `topics_values.json`,
  `topics_relevant_count_stats.json`), plus `seed_ndcg5.json`, the per-topic nDCG@5 of each
  seed. That file replaces the per-seed `Random<s>_TopicsFolderMetrics.json` files: the significance test, the
  charts and the seed-variance plot give the same numbers with either. Every run also holds
  `seed_ap20.json`, the per-topic AP@20 and AP^u of each seed (MAP@20 and MAP^u in the experiment viewers), computed
  from the 20-folder rankings `runs/*.tsv`, which are not in the repository
  (baselines: `src/legacy_ap20.py`, from their stored metrics). The Single and Two-Experiment Viewers need nothing else.
- `all_runs_luna/summary.tsv`: nDCG@5, MAP@20 and MAP^u of every run in one table. `all_runs_luna/weights.json`: the
  weights tuned for the LLM texts (the runs with the plain folder label, `F` / `f`, use those of the earlier paper).
- **The LLM text** the 🤖 LLM Experiments page shows (`data/llm_calls_luna/`): the folder descriptions, the query texts and
  the web notes. The folder descriptions that read documents have one file per seed, included for **seed 42 only**.

## Run names

The run names are explained on the app's 🤖 LLM Experiments and 📖 How-To Guide pages, and decoded by `parse_run` in
`src/run_names.py`. Example: `U5.TD-G.W.TONS.s--2.ne`.

The runs made before 2026-12-30, whose weights were not tuned for LLM text, had other names and more texts (GEPA prompts,
Doc2Query, reranking). They are under the git tag `runs-before-tuning`: `git checkout runs-before-tuning`.

## Optional: the other 29 seeds (LLM Experiments examples)

Without this archive, the seed pickers on the LLM Experiments page offer seed 42 only. Everything else works.

1. Download `sushi_extra_seeds.tar.gz` from <!-- FILL IN: the release / Zenodo / Drive link --> **[link]**.
2. Extract it in the repository root (it holds paths such as `data/llm_calls_luna/...`):

   ```bash
   tar -xzf sushi_extra_seeds.tar.gz
   ```

3. Restart the app, or press **🔄 Reload runs** in the sidebar.

## For the maintainer: rebuilding the upload

```bash
python3 -m src.dspy_experiments.tuned.runs summary   # from the repository root: the means of every run, and summary.tsv
cd web_app
python3 build_seed_summaries.py           # seed_ndcg5.json + seed_ap20.json in every run folder (--check verifies them;
                                          # needs the full runs/*.tsv)
python3 build_upload_manifest.py          # upload_manifest/manifest_{git,extra,untrack}.txt
cd ..
git rm --cached -q --pathspec-from-file=upload_manifest/manifest_untrack.txt   # per-seed files now in the archive
git add --pathspec-from-file=upload_manifest/manifest_git.txt
git add all_runs_luna/summary.tsv all_runs_luna/weights.json
tar -czf sushi_extra_seeds.tar.gz -T upload_manifest/manifest_extra.txt         # upload outside GitHub
```

Never use `git add -A` or `git add .`: `all_runs_luna/` (8 GB) and `data/llm_calls_luna/` (2.4 GB) are not
gitignored.
