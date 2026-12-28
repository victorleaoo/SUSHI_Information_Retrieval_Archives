# Equal-weight fusions of the ALLFL rankers (2026-12-26)

**Question.** ALLFL ranks every folder by its label text, with BM25 (`b`), ColBERT (`c`) or Embeddings (`e`). Does
fusing two or three of these rankers beat the single ones, alone and as the partner of `W.TOFS.s---2`?

**Status.** Finished on 2026-12-27 at 09:55, on the first attempt: all 1,892 run folders are complete and their web app
summaries are written. Nothing is committed.

## Run it

```bash
cd ~/mestrado/SUSHI_Information_Retrieval_Archives
nohup bash scripts/run_allfl_fusion.sh > /dev/null 2>&1 &

tail -f data/llm_calls_luna/logs/allfl_fusion/summary.log                          # the steps
grep -E "ETA|pairs" data/llm_calls_luna/logs/allfl_fusion/runs.log | tail -2       # progress of step 3
```

- **It worked** if the last line of `summary.log` is `=== ALL DONE ===`. Otherwise the last line is `STOPPED:` and
  the reason.
- **To resume** after a stop, a crash or a reboot, run the same command. Finished (run, seed) pairs are skipped.
- **Before leaving it overnight**, keep the computer plugged in: WSL stops when Windows sleeps, and this computer is
  set to sleep after 10 minutes on battery (never when plugged in).
- **Time:** about 8 hours: 20 minutes for step 2, then about 15 minutes for each of the 30 seeds. This is an estimate from
  a full test on one seed; `runs.log` shows the live ETA after the first seed. Run nothing else on the GPU meanwhile:
  two processes do not fit in its 8 GB, and ColBERT indexing then takes about 20 times longer.
- It makes no LLM call and changes no existing run.

| Step | What it does |
|---|---|
| 1 Checks | GPU, disk space, no other runner active, unit tests |
| 2 Parity | Recomputes all existing `b`, `c`, `e`, `W.TOFS.s---2.-` and `W.TOFS.s---2.c` runs on seed 42 with the changed code. Stops unless every ranking and metric equals the saved one |
| 3 Runs | The 1,892 new run folders, up to three attempts |
| 4 Completeness | Every folder has all its seeds |
| 5 Summaries | `seed_ap20.json` and `seed_ndcg5.json` (MAP@20, MAP^u and nDCG@5 for the web app) |

## The runs

All are U5, `T--` and `TD-`, with the 86 combinations of folder text and query text that ALLFL already has.

| Code (segment 6) | ALLFL rankers | Alone: `-.----.-.` | On `W.TOFS.s---2.` |
|---|---|:---:|:---:|
| `x1` | BM25 + ColBERT | new | new |
| `y1` | BM25 + Embeddings | new | new |
| `n1` | ColBERT + Embeddings (the two **n**eural rankers) | new | new |
| `z1` | BM25 + ColBERT + Embeddings | new | new |
| `b1`, `c1`, `e1` | one ranker | same as `b`, `c`, `e` | new |

| Block | Run folders | (run, seed) pairs |
|---|---:|---:|
| ALLFL alone | 688 | 5,560 |
| On `W.TOFS.s---2` | 1,204 | 36,120 |
| Total | 1,892 | 41,680 |

Examples: `U5.TD-.-.----.-.n1.gv.--G--.-` and `U5.TD-.W.TOFS.s---2.n1.gv.--G--.-`.

**The `1` means that every fused list weighs 1.0.** The older codes use other weights, so the two must not be mixed:

| Code | Weights inside ALLFL | Weight of ALLFL against the document side |
|---|---|---|
| `x`, `y`, `z` (legacy, `all_runs/`) | BM25 1.0, ColBERT and Embeddings 0.65 | 0.65 |
| `b`, `c`, `e` | one ranker | 0.65 |
| `x1`, `y1`, `z1`, `n1` | all 1.0 | 1.0 |
| `b1`, `c1`, `e1` | one ranker | 1.0 |

Not run: K5, TDN and reranked (`.R`) runs.

## How the fusion works

1. **Inside ALLFL** (`src/allfl_fusion.py`). A folder scores the sum of 1/rank over the rankers in the combination
   (reciprocal rank fusion with k = 0, as in the rest of the project). BM25 is untuned, as in `b`.
2. **On W.** The fused ALLFL list is then fused with the document side as one list, by the same function as
   `W.TOFS.s---2.c` (`perform_hybrid_fusion`), at weight 1.0 instead of 0.65.
3. **`W` itself does not change.** Its document fusion keeps BM25 1.0, ColBERT 0.65 and Embeddings 0.65, so `c1`
   against `c` measures only the partner's weight.

No weight was tuned.

**Ties.** With equal weights, a folder ranked 1st and 2nd scores the same as one ranked 2nd and 1st. How often this
happens, measured before the runs on the saved top-20 lists (`c1`: three seeds):

| Fusion | Tie touching the top 5 | Tie at rank 1 |
|---|---:|---:|
| `x1` | 55% | 27% |
| `y1` | 53% | 25% |
| `n1` | 56% | 27% |
| `z1` | 31% | 7% |
| `W.TOFS.s---2.c1` | 69% | 38% |

- **Inside ALLFL**, a tie goes to the folder that Embeddings ranks higher, then BM25, then ColBERT, skipping
  rankers outside the combination. So BM25 decides in `x1`, and Embeddings in `y1`, `n1` and `z1`.
- **Between W and ALLFL**, a tie goes to the document side, as the existing code already does. In the equal-weight
  runs the scores are first rounded to 12 decimals. Without that, equal sums such as 1/2 + 1/12 and 1/3 + 1/4 differ
  in the last digit and the tie rule is skipped (53 of 409,950 top-5 positions in the test). The 0.65 runs keep the
  old behaviour, so the saved results stay valid.

The weights are equal, but the ranker or side that settles ties therefore counts slightly more than the others.
Mention this whenever these runs are discussed.

## Comparisons fixed before seeing results

These runs are exploratory. The paper keeps `b`, `c`, `e` and `W.TOFS.s---2.c` as its configurations. Choosing the
best of 1,892 runs afterwards would be selection on the test topics, so only these comparisons were planned, each with
the same folder text and query text on both sides:

1. **ALLFL alone:** each combination against its own rankers. `x1` against `b` and `c`; `y1` against `b` and `e`;
   `n1` against `c` and `e`; `z1` against `b`, `c` and `e`.
2. **On W:** the same, at equal weights. `x1` against `b1` and `c1`, and so on.
3. **Partner weight:** `W.TOFS.s---2.c1` against `W.TOFS.s---2.c`.

The in-sample texts (`a-`, `-A`) are a reference only.

## What changed in the code

| File | Change |
|---|---|
| `src/allfl_fusion.py` (new) | The codes, the fusion and the tie rule |
| `src/dspy_experiments/running_experiments.py` | The 11 configurations, which run only when named in `--configs`, so older commands do the same as before. `--one-pass` builds each index once for all query sets. The document side is computed once and shared by all partners |
| `src/hybrid_models.py` | Optional rounding in `perform_hybrid_fusion`, off by default |
| `src/run_generator.py` | A faster loop in the similar-SNC propagation, same result |
| `src/dspy_experiments/allfl_fusion_check.py` (new) | The parity and completeness checks |
| `scripts/run_allfl_fusion.sh` (new) | The night script |
| `web_app/build_seed_summaries.py` | `--missing`: write only the summaries that do not exist yet |
| `web_app/llm_registry.py`, `web_app/app_sushi.py` | Labels and notation for the new codes |
| `reports/run_catalog.md` | The new codes |
| `tests/test_allfl_fusion.py` (new) | Tests of the fusion and the tie rule |

**Tested on seed 42.** 
- **Existing runs:** all 860 `b`, `c`, `e`, `W.TOFS.s---2.-` and `W.TOFS.s---2.c` runs were recomputed. The 850 that have
  a saved counterpart are identical to it. The other 10 are `W.TOFS.s---2.-` with five `go` texts, which was never run.
- **New runs:** the top 5 of 1,822 of the 1,892 runs was checked against scores rebuilt separately from the saved top-20
  lists. The scores were right everywhere, and the check found the rounding problem described above. The other 70 runs
  have no saved document-side list to check against.
- **After the rounding fix and the faster loop**, a smaller test (176 new runs) had no wrong score or tie, and 16
  recomputed existing runs were identical. Step 2 of the script repeats the full comparison with the final code.

Nothing was committed. When committing, add files by path: `all_runs_luna/` is large.
