# Left to re-run after the 2026-12-04 reviewer fixes

The fixes (`reports/leak_fix_commands.md`, results in `reports/leak_fix.md`) covered **T and TD** only, with a
$16 cap, and rebuilt no table. Everything below still holds text or numbers from before the fixes: the web notes
that used NARA, Brown or UEM sources, and/or FL with the 320-code list. Costs are at standard prices.

> **2026-12-12: second web leak (FRUS mirrors).** `reports/frus_fix_commands.md` re-searches the notes that used
> FRUS copies or the National Security Archive and reruns `i-`, `iv` and `--GI-` (U5, T and TD). Items 1, 2 and 3
> below also cover that fix: TDN's notes, K5 `iv` and the reranks still hold notes from before it.

## 1. TDN (all of it)

TDN is not analyzed for now, so nothing with TDN was generated or run again.

| What | Why | Est. cost |
|---|---|---|
| Web notes of the 2 TDN topic items whose notes used a blocked source | leak | ~$0.05 |
| Web CT (QWEB) for those 2 topics, TDN | written from those notes | <$0.01 |
| FL (Filing) for TDN with the 378-code list | code list | ~$0.03 |
| 201 U5 TDN retrieval runs (FL/DOCFL hw columns of every table; FW, FWEV; QWEB) | both | $0 (GPU) |
| 3 K5 TDN FL-ev FL runs | code list | $0 |

Commands, once the T/TD fix is done (same steps as `leak_fix_commands.md`):

```bash
python3 -m src.dspy_experiments.generation.web_notes --kind topics          # the 2 TDN items left
python3 -m src.dspy_experiments.generation.generate_web --side queries
python3 -m src.dspy_experiments.generation.generate_query_side --out hw --arms folder_label --redo --query-types TDN
# move the TDN runs aside (leak_fix.QTS = ("TDN",) in leak_fix.py), then:
python3 -m src.dspy_experiments.running_experiments --query-types TDN --query-set hw web \
    --tables PLAIN FLAUG FLEV FLEVOWN FLOPTCV FLOPTALL FDQ FDQK FDQF FDQKF FW FWEV
python3 -m src.dspy_experiments.running_experiments --sampling uneven --tables FLEV --query-types TDN
```

## 2. K5 FL-ev+web (FWEV, uneven sample)

Its descriptions (`web/.../2_folder_context_uneven/seed_*.json`) were written from the old notes. About 426 folders ×
30 seeds are stale: **~$7.2** (`generate_web_grounded --sampling uneven`, which refreshes the stale ones as the U5
run did). Then the 27 K5 FWEV runs (BASE, CT, FL × T, TD, TDN; 18 for T and TD) run again
(`running_experiments --sampling uneven --tables FWEV`; their FL column also takes the 378-code list).
Until then, the K5 FL-ev+web numbers should not be reported.

## 3. Reranks

Four reranked runs per query type (T, TD, TDN; 12 in all) in `all_runs_luna_rerank/` rerank a first stage the
fixes change. Before step 0 of the commands each also appears under its old name, so a listing shows 24.

- `-.----.-.b` FW / CT (`i-.--G--`)
- `-.----.-.e` FL-ev / web CT (`gv.--GI-`)
- `W.TOFS.s---2.c` FL-aug / DOCFL (`g-.HF---`)
- `W.TOFS.s---2.c` FW / BASE (`i-.-----`)

Plus stage 8 (`rerank.py` PLAN_STAGES: FL-ev+web, W, CT, order fix), in `all_runs_luna_rerank/order/`, which
needs its `all_runs_luna_fix/order/` first stage re-run too (section 4). Their first stages are re-run for T and TD
by the fix; then `rerank.py` again (~$1–3; the answer cache answers unchanged candidate lists). The picks rule (best
FW / FLEV families) may now pick other families: check before reranking.

## 4. Retrieval-fix runs (E1: `all_runs_luna_fix/`)

Runs with FL/DOCFL columns or web text, per fix set (folders still under the old names; the rename did not
cover this root): `clean+order+qlen` 330 of 541, `order` 333 of 550, `clean`
60 of 151, `qlen` 60 of 151. No LLM cost; `running_experiments --fixes ...` after moving them aside.

## 5. GEPA filing arm

The GEPA-optimized Filing programs (`opt_cv/`, `opt_all/`; query sets QCV and QALL, 172 FL/DOCFL runs per query
type) were optimized and generated with the 320-code list. Not redone (GEPA is closed): footnote it if reported.

## 6. Tables and analyses

Nothing was rebuilt: `build_storyline_tables.py`, `build_best_results.py`, `analysis/planned.py`, `compare_*.py`,
`check_luna.py` and the reports under `reports/analysis/` still read the old numbers. (`build_luna_tables.py` was
deleted upstream in 8b091480; `compare_*` and `check_luna` still import it.)
