# RQ1

How much do the model's own knowledge, the sampled documents and the Web (FL-web) each add, alone and combined?

## Runs in the tables

Run names: `U5.{T--,TD-}.<config>.<F>.-----.-` (uniform 5-per-box sample, plain query, no reranker). Only the
folder text `<F>` changes.

**Configs (rows):**

- `-.----.-.{b,c,e}` (ALLFL): BM25, ColBERT and Embeddings over the label text of every folder (1,336), with or
  without sampled documents.
- `W.TOFS.-.-`: the document side alone. Fusion of BM25, Embeddings and ColBERT over the sampled documents (title,
  OCR, folder label, summary). The folder text reaches it only through the documents' folder-label field, and it can
  only return folders that have sampled documents.
- `W.TOFS.s---2.-`: the document side + similar-SNC score propagation (no ALLFL).
- `W.TOFS.-.c`: the document side, then fusion with ALLFL ColBERT (no propagation).
- `W.TOFS.s---2.c`: the document side + similar-SNC score propagation, then fusion with ALLFL ColBERT (best
  document-side baseline).

**Folder text (`<F>`), in table order:**

- `--`: plain folder label, no LLM text (baseline).
- `g-` (**K**, model knowledge only): the gist (a paragraph starting "This folder contains", plus 15-20 entities
  and terms) written from the catalogue fields only (label, SNC, code meaning, scope note, dates). The prompt says
  no documents are available. One call per folder, so the text is the same for every seed.
- `gv` (**K + D**, sampled documents): the same gist, grounded in document evidence (`title - summary`). The
  evidence is the folder's own sampled documents, or else up to 5 *borrowed* documents from the first non-empty
  pool among same SNC, similar SNC and same box. For borrowed evidence the prompt warns that the documents are not
  in this folder. One text set per seed.
- `i-` (**K + W**, Web): the `g-` prompt plus web notes (100-150 words) on the folder label's subject in
  1963-1973, one search per distinct label. Archive, FRUS and SUSHI domains are blocked, and the notes are checked
  for leaks afterwards. The model must not claim that the notes' content is in the folder.
- `iv` (**K + D + W**): the `gv` prompt plus the same web notes as `i-`. Per seed, the notes are the only
  difference from `gv`.
- `go` (**K + own D**): no new LLM call. Per seed and folder it takes `gv`'s text when the evidence is the folder's
  own documents, and `g-`'s text otherwise. It removes the borrowed documents.

**How to read the cells:** mean nDCG@5 over the 45 topics (a topic with nothing relevant retrieved counts as 0).
For runs that vary by seed, the mean is taken over the 30 seeds and `±` is the standard deviation of the 30 seed
means. ALLFL `--`, `g-` and `i-` don't depend on the sample, so they have no `±`. Bold marks the best value in the
row.

**W rows are complete** since the doc-side runs of 2026-12-13 (`reports/doc_side_runs_commands.md`): `gv`, `iv` and
`go` now also run on the four W configs, each seed's text in its sampled documents' folder-label field (and, for `.c`,
fused with that seed's own ALLFL index). On `W.TOFS.-.-` and `W.TOFS.s---2.-`, `go` = `gv` exactly: these configs
only return folders with sampled documents, and for those `go` takes `gv`'s text.

**Values regenerated 2026-12-14** (`paper_analysis/rq1_tables.py`). The `i-`/`iv` cells changed with the FRUS fix
rerun (web runs replaced in `all_runs_luna/`); the Analysis and Considerations below still quote the old `i-`/`iv`
numbers and predate the new W cells.

**Significance:** paired, two-sided randomization test over the 45 topics (100,000 sign flips), p < 0.05. For runs
that vary by seed, each topic's value is its mean over the 30 seeds.

## Tables (nDCG@5)

### T

| Config             |           `--` |                     `g-` |           `gv` |                     `i-` |           `iv` |                     `go` |
| ------------------ | ---------------: | -------------------------: | ---------------: | -------------------------: | ---------------: | -------------------------: |
| `-.----.-.b`     |           0.0955 |                     0.1853 | 0.2474 ± 0.0294 |                     0.2149 | 0.2512 ± 0.0299 | **0.2536 ± 0.0284** |
| `-.----.-.c`     |           0.1481 |                     0.2046 | 0.2594 ± 0.0318 |                     0.2020 | 0.2747 ± 0.0251 | **0.2797 ± 0.0299** |
| `-.----.-.e`     |           0.1588 |                     0.2679 | 0.3115 ± 0.0322 |                     0.2364 | 0.3221 ± 0.0322 | **0.3380 ± 0.0319** |
| `W.TOFS.-.-`     | 0.2172 ± 0.0339 |           0.2283 ± 0.0351 | 0.2244 ± 0.0319 | **0.2312 ± 0.0343** | 0.2284 ± 0.0352 |           0.2244 ± 0.0319 |
| `W.TOFS.s---2.-` | 0.2225 ± 0.0349 |           0.2359 ± 0.0352 | 0.2314 ± 0.0333 | **0.2374 ± 0.0336** | 0.2349 ± 0.0345 |           0.2314 ± 0.0333 |
| `W.TOFS.-.c`     | 0.2426 ± 0.0330 | **0.2789 ± 0.0313** | 0.2647 ± 0.0339 |           0.2643 ± 0.0320 | 0.2751 ± 0.0353 |           0.2754 ± 0.0334 |
| `W.TOFS.s---2.c` | 0.2455 ± 0.0328 | **0.2838 ± 0.0317** | 0.2700 ± 0.0341 |           0.2749 ± 0.0306 | 0.2805 ± 0.0344 |           0.2825 ± 0.0331 |

**Analysis**

1. **On ALLFL, adding the model's knowledge (`--` → `g-`) gives large gains, significant for b (+0.090) and e
   (+0.109). For c the gain (+0.057) is not significant.**
2. **Adding documents to generate the folder text (`g-` → `gv`, with borrowed evidence when the folder has no
   documents of its own) also gives significant gains for b (+0.062) and c (+0.055); e (+0.044) is not
   significant.**
3. **Knowledge + internet notes (`i-`) is not significantly better than knowledge alone (`g-`) in any config. With
   documents (`iv`), it is significantly better than `g-` for b and c, but this gain comes from the
   documents: `iv` is significantly better than `gv` only for ColBERT (+0.018), so the internet adds little.**
4. **Using the folder's own documents without borrowing (`go`) gives the best results for c and e. For e, `go` is
   significantly better than `gv` (+0.027), but not than `iv`.**
5. **For document search only `W.TOFS.-.-` and `W.TOFS.s---2.-`, we don't see much improvement, adding expansion is not relevant in any same llm combination. For `W.TOFS.s---2.-` the runs that use document sample in the llm text are relevant.**
6. On the document baseline (`W.TOFS.s---2.c`), adding the LLM text to the folders is significantly better than the
   plain labels (`g-` +0.038, but not internet alone`i-`), which shows that the LLM text helps there too. The internet doesn't add
   to the model's knowledge (`i-` vs `g-` +0.001). Only Embeddings with `go` (the best ALLFL run) is significantly
   better than the best W run (+0.054).

**Considerations**

1. Searching without documents already gives good results: ALLFL e with `g-` (0.2679) is comparable to the best
   document baseline with plain labels (0.2455; the difference is not significant). The model's knowledge alone
   brings real value without reading any document.
2. Bringing documents into the folder text gives better values than the baseline and than the label information
   alone.
3. Internet information doesn't bring more than the model's knowledge, alone or with documents.
4. Borrowing documents the way we do it is not helping to generate better text (on Embeddings it even hurts:
   `gv` is below `go`).
5. Adding the text to the documents alone (`W.TOFS.-.-`) is not helping, not even with the internet. Note that this
   config can only return folders with sampled documents, so the text can only reorder those.
6. Embeddings profit the most from the LLM-generated text: with any LLM text they are the best ALLFL ranker, while
   with plain labels they are not significantly better than BM25 or ColBERT.

**Answering the question in a few words**

The model's own knowledge helps when searching without documents; adding the folder's own documents also helps; web
search doesn't add.

### TD

| Config             |           `--` |           `g-` |           `gv` |           `i-` |                     `iv` |                     `go` |
| ------------------ | ---------------: | ---------------: | ---------------: | ---------------: | -------------------------: | -------------------------: |
| `-.----.-.b`     |           0.1079 |           0.1995 | 0.2495 ± 0.0263 |           0.2349 |           0.2531 ± 0.0289 | **0.2693 ± 0.0234** |
| `-.----.-.c`     |           0.0997 |           0.2238 | 0.2680 ± 0.0300 |           0.2359 |           0.2882 ± 0.0249 | **0.2933 ± 0.0257** |
| `-.----.-.e`     |           0.0905 |           0.2591 | 0.3011 ± 0.0233 |           0.2520 |           0.3019 ± 0.0232 | **0.3052 ± 0.0230** |
| `W.TOFS.-.-`     | 0.2040 ± 0.0313 | 0.2122 ± 0.0340 | 0.2167 ± 0.0292 | 0.2145 ± 0.0318 | **0.2196 ± 0.0315** |           0.2167 ± 0.0292 |
| `W.TOFS.s---2.-` | 0.2084 ± 0.0325 | 0.2193 ± 0.0347 | 0.2236 ± 0.0290 | 0.2209 ± 0.0324 | **0.2256 ± 0.0312** |           0.2236 ± 0.0290 |
| `W.TOFS.-.c`     | 0.2131 ± 0.0311 | 0.2608 ± 0.0332 | 0.2648 ± 0.0325 | 0.2667 ± 0.0289 | **0.2766 ± 0.0329** |           0.2729 ± 0.0284 |
| `W.TOFS.s---2.c` | 0.2168 ± 0.0317 | 0.2707 ± 0.0301 | 0.2690 ± 0.0311 | 0.2763 ± 0.0297 | **0.2831 ± 0.0317** |           0.2797 ± 0.0268 |

*ColBERT reads only the first 32 query tokens (`.c` rows and the ColBERT parts of W). The query is plain here, so this
affects only longer TD queries, the same way in every column.*

**Analysis**

The same picture as T holds, with some differences:

- The model's knowledge helps more: `g-` vs `--` is significant for b, c and e.
- Documents help less: `gv` vs `g-` is significant only for b, while `go` vs `g-` is still significant for all three.
- The internet still doesn't add (`i-` vs `g-` not significant anywhere).
- `gv` is below `go` for all three rankers, but not significantly.
- No ALLFL run is significantly better than the best W run.

## MAP and MAP^u (folders without sampled documents)

Generated 2026-12-19 by `paper_analysis/umap_metric.py` → `paper_analysis/umap/umap.md` (definition in the script's
docstring and in `sections/methodology.tex`, §MAP^u). Each cell is **MAP / MAP^u** at depth 20. MAP is on the same
(topic, seed) pairs as MAP^u (1,187 of 1,350 pairs, 43 topics). `–`: the ALLFL text ignores the sample, so it has no
MAP^u. `W.TOFS.-.-` can only return folders with sampled documents, so its MAP^u is 0 by construction. ▲/▼:
significant (randomization test, p < 0.05), on each metric separately.

Update 2026-12-21: ALLFL `g-` now has MAP^u too (its one ranking scored against each seed's seen/unseen split),
as the reference of the sample-based texts; `umap.md` also has the new MAP^u contrasts `gv`/`go`/`iv` − `g-` on ALLFL
(e.g. `go` − `g-` on `-.----.-.e` T: −0.009▼). The contrast table below predates this; `umap.md` is current.

### Cells

| Config             |        `--` |        `g-` |        `gv` |        `i-` |        `iv` |        `go` |
| ------------------ | ------------: | ------------: | ------------: | ------------: | ------------: | ------------: |
| **T**        |               |               |               |               |               |               |
| `-.----.-.b`     |    0.059 / – | 0.120 / 0.137 | 0.145 / 0.140 |    0.123 / – | 0.151 / 0.144 | 0.145 / 0.133 |
| `-.----.-.c`     |    0.089 / – | 0.127 / 0.157 | 0.150 / 0.137 |    0.129 / – | 0.159 / 0.155 | 0.159 / 0.145 |
| `-.----.-.e`     |    0.094 / – | 0.150 / 0.178 | 0.192 / 0.180 |    0.140 / – | 0.191 / 0.187 | 0.192 / 0.169 |
| `W.TOFS.-.-`     | 0.093 / 0.000 | 0.099 / 0.000 | 0.098 / 0.000 | 0.099 / 0.000 | 0.101 / 0.000 | 0.098 / 0.000 |
| `W.TOFS.s---2.-` | 0.107 / 0.027 | 0.114 / 0.031 | 0.114 / 0.033 | 0.113 / 0.030 | 0.116 / 0.033 | 0.114 / 0.033 |
| `W.TOFS.-.c`     | 0.117 / 0.046 | 0.138 / 0.077 | 0.135 / 0.062 | 0.137 / 0.072 | 0.142 / 0.070 | 0.136 / 0.063 |
| `W.TOFS.s---2.c` | 0.123 / 0.062 | 0.149 / 0.101 | 0.144 / 0.085 | 0.145 / 0.094 | 0.152 / 0.096 | 0.149 / 0.090 |
| **TD**       |               |               |               |               |               |               |
| `-.----.-.b`     |    0.073 / – | 0.124 / 0.145 | 0.147 / 0.138 |    0.133 / – | 0.151 / 0.144 | 0.156 / 0.144 |
| `-.----.-.c`     |    0.065 / – | 0.134 / 0.161 | 0.156 / 0.148 |    0.154 / – | 0.171 / 0.169 | 0.164 / 0.150 |
| `-.----.-.e`     |    0.068 / – | 0.155 / 0.184 | 0.184 / 0.189 |    0.147 / – | 0.177 / 0.186 | 0.184 / 0.192 |
| `W.TOFS.-.-`     | 0.087 / 0.000 | 0.092 / 0.000 | 0.099 / 0.000 | 0.093 / 0.000 | 0.098 / 0.000 | 0.099 / 0.000 |
| `W.TOFS.s---2.-` | 0.100 / 0.024 | 0.106 / 0.030 | 0.115 / 0.032 | 0.108 / 0.030 | 0.113 / 0.031 | 0.115 / 0.032 |
| `W.TOFS.-.c`     | 0.103 / 0.030 | 0.135 / 0.077 | 0.141 / 0.069 | 0.142 / 0.083 | 0.148 / 0.078 | 0.143 / 0.069 |
| `W.TOFS.s---2.c` | 0.110 / 0.043 | 0.143 / 0.098 | 0.149 / 0.092 | 0.151 / 0.104 | 0.156 / 0.100 | 0.154 / 0.094 |

## Analysis

T:

- For ALLFL, internet brought better results for folders without documents in all cases.
- ALLFL are good in both, with and without documents, while expansion is way better with documents, but LLM helps finding more without documents.
- For expansion with ALLFL, all with LLM helped find more folders.
- Significant results comes first from gist, the rest is not significant, but can show a bit better results.

TD:

- For B and C ALLFL, internet bring good results (in B similar to go)
- For E, the best is go, but all very similar.
- For expansion with ALLFL, very best results (bringing more folders without documents).

### Contrasts: Δ MAP / Δ MAP^u

| Config             |    `g-` − `--` | `gv` − `g-` | `i-` − `g-` |    `iv` − `gv` |  `iv` − `i-` |  `go` − `g-` | `gv` − `go` | `iv` − `go` |
| ------------------ | ------------------: | ---------------: | ---------------: | ------------------: | ----------------: | ----------------: | ---------------: | ---------------: |
| **T**        |                     |                  |                  |                     |                   |                   |                  |                  |
| `-.----.-.b`     |       +0.062▲ / – |      +0.024 / – |      +0.002 / – |     +0.006 / +0.004 |     +0.028▲ / – |     +0.024▲ / – |  +0.000 / +0.007 |  +0.006 / +0.011 |
| `-.----.-.c`     |         +0.038 / – |      +0.022 / – |      +0.002 / – |   +0.010 / +0.018▲ |     +0.030▲ / – |     +0.031▲ / – |  -0.009 / -0.007 |  +0.001 / +0.010 |
| `-.----.-.e`     |       +0.056▲ / – |    +0.042▲ / – |      -0.010 / – |     -0.000 / +0.007 |     +0.051▲ / – |     +0.042▲ / – |  -0.000 / +0.011 |  -0.000 / +0.018 |
| `W.TOFS.-.-`     |     +0.006 / +0.000 |  -0.001 / +0.000 |  -0.001 / +0.000 |     +0.003 / +0.000 |   +0.002 / +0.000 |   -0.001 / +0.000 |  +0.000 / +0.000 |  +0.003 / +0.000 |
| `W.TOFS.s---2.-` |   +0.007 / +0.004▲ |  -0.000 / +0.002 |  -0.001 / -0.001 |     +0.002 / +0.001 |   +0.003 / +0.004 |   -0.000 / +0.002 |  +0.000 / +0.000 |  +0.002 / +0.001 |
| `W.TOFS.-.c`     |   +0.021 / +0.031▲ |  -0.002 / -0.014 |  -0.001 / -0.004 |     +0.006 / +0.008 |   +0.005 / -0.002 | -0.002 / -0.013▼ |  -0.001 / -0.001 |  +0.006 / +0.007 |
| `W.TOFS.s---2.c` | +0.026▲ / +0.039▲ |  -0.005 / -0.015 |  -0.004 / -0.007 | +0.008▲ / +0.010▲ |   +0.007 / +0.002 | -0.001 / -0.011▼ |  -0.004 / -0.005 |  +0.003 / +0.006 |
| **TD**       |                     |                  |                  |                     |                   |                   |                  |                  |
| `-.----.-.b`     |         +0.052 / – |      +0.023 / – |      +0.008 / – |     +0.004 / +0.006 |       +0.018 / – |     +0.031▲ / – |  -0.008 / -0.005 |  -0.004 / +0.000 |
| `-.----.-.c`     |       +0.069▲ / – |      +0.022 / – |      +0.020 / – |   +0.015 / +0.021▲ |       +0.017 / – |     +0.030▲ / – |  -0.008 / -0.002 |  +0.007 / +0.020 |
| `-.----.-.e`     |       +0.087▲ / – |    +0.029▲ / – |      -0.009 / – |     -0.007 / -0.003 |     +0.030▲ / – |     +0.029▲ / – |  +0.000 / -0.003 |  -0.007 / -0.006 |
| `W.TOFS.-.-`     |     +0.004 / +0.000 |  +0.007 / +0.000 |  +0.002 / +0.000 |     -0.001 / +0.000 | +0.005▲ / +0.000 |   +0.007 / +0.000 |  +0.000 / +0.000 |  -0.001 / +0.000 |
| `W.TOFS.s---2.-` |   +0.006 / +0.006▲ |  +0.009 / +0.002 |  +0.002 / +0.000 |     -0.002 / -0.001 |   +0.005 / +0.001 |   +0.009 / +0.002 |  +0.000 / +0.000 |  -0.002 / -0.001 |
| `W.TOFS.-.c`     | +0.032▲ / +0.047▲ |  +0.006 / -0.008 |  +0.007 / +0.006 |     +0.007 / +0.009 |   +0.006 / -0.005 |   +0.008 / -0.008 |  -0.002 / +0.001 |  +0.005 / +0.009 |
| `W.TOFS.s---2.c` | +0.034▲ / +0.055▲ |  +0.006 / -0.006 |  +0.008 / +0.006 |     +0.007 / +0.009 |   +0.005 / -0.004 |   +0.011 / -0.004 |  -0.005 / -0.002 |  +0.002 / +0.006 |

### Cross-row: ALLFL Embeddings − best document side (Δ MAP / Δ MAP^u)

| Run A                 | Run B                     |                   T |                  TD |
| --------------------- | ------------------------- | ------------------: | ------------------: |
| `-.----.-.e` `gv` | `W.TOFS.s---2.c` `g-` | +0.042▲ / +0.079▲ | +0.040▲ / +0.091▲ |
| `-.----.-.e` `gv` | `W.TOFS.s---2.c` `iv` | +0.040▲ / +0.084▲ |   +0.027 / +0.089▲ |
| `-.----.-.e` `iv` | `W.TOFS.s---2.c` `g-` | +0.042▲ / +0.086▲ |   +0.033 / +0.088▲ |
| `-.----.-.e` `iv` | `W.TOFS.s---2.c` `iv` | +0.040▲ / +0.091▲ |   +0.020 / +0.085▲ |
| `-.----.-.e` `go` | `W.TOFS.s---2.c` `g-` | +0.043▲ / +0.068▲ | +0.040▲ / +0.094▲ |
| `-.----.-.e` `go` | `W.TOFS.s---2.c` `iv` | +0.040▲ / +0.073▲ |   +0.027 / +0.092▲ |

### Figure

`paper_analysis/rq1_mapu_figure.py` → `paper_analysis/figures/rq1_mapu.tex`: bars = MAP^u, ticks = MAP on the same
pairs, for `gv`, `iv`, `go` on ALLFL b/c/e and `W.TOFS.s---2.c`, T and TD panels. These are the only cells where
all three texts have MAP^u, which makes the `iv`-vs-`go` comparison direct.

### Analysis

1. **ALLFL reaches the folders without documents; the document side mostly does not.** On ALLFL, MAP^u stays close to
   MAP (e.g. e `gv` T: 0.192 / 0.180). On the document side it is far below MAP (`W.TOFS.s---2.c` `gv` T: 0.144 /
   0.085), and on `W.TOFS.-.-` it is 0. ALLFL Embeddings has a significantly higher MAP^u than the best document-side
   runs, with every text and in both forms (+0.068 to +0.094).
2. **`iv` vs `go`: `iv` has the higher MAP^u in 4 of 6 ALLFL cells, but the differences are not significant anywhere**
   (T: b +0.011, c +0.010, e +0.018; TD: b +0.000, c +0.020, e −0.006). On MAP the two are within 0.007. So by this
   measure `go`'s nDCG@5 lead over `iv` does not come with a measurable loss on unseen folders, and `iv`'s extra
   MAP^u is not measurable either.
3. **Web notes help ColBERT reach unseen folders.** `iv` − `gv` on MAP^u is significant for ColBERT in both forms
   (T +0.018, TD +0.021), and for `W.TOFS.s---2.c` on T (+0.010, also MAP +0.008). Nowhere else.
4. **Borrowed vs own evidence makes no measurable difference on unseen folders.** `gv` − `go` on MAP^u is not
   significant in any ALLFL row or form (−0.007 to +0.011). Note: on ALLFL the two texts differ *only* on the unseen
   folders (borrowed-evidence gist in `gv`, `g-` gist in `go`), so this is the direct test of whether borrowing helps
   the unseen folders. It does not, measurably.
5. **On the fused document side, `g-` is what reaches unseen folders.** `g-` − `--` on MAP^u is significant on
   `W.TOFS.-.c` and `W.TOFS.s---2.c` in both forms (`W.TOFS.s---2.c`: 0.062 → 0.101 on T, 0.043 → 0.098 on TD), larger
   than the MAP gain. `go` lowers MAP^u relative to `g-` on T (`W.TOFS.s---2.c` −0.011, `W.TOFS.-.c` −0.013, both
   significant) while its MAP is unchanged (−0.001, −0.002). Since `go` has the `g-` text on every unseen folder, the
   drop comes from the seen folders' text moving those folders up. On TD the drop (−0.004, −0.008) is not significant.
6. `W.TOFS.s---2.-`: `g-` raises MAP^u significantly but only by +0.004 (T) / +0.006 (TD), from a base of
   0.027 / 0.024: the propagation reaches few unseen relevant folders.

## Next Steps

- Understand why borrowed evidence is not helping (look at unseen folders to see if it helping in any way)
  - See if one relation is better than other
