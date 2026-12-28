# RQ2

Is the gain on the query side, the folder side, or both, and how do they interact?

## Runs in the tables

Run names: `U5.{T--,TD-}.<config>.<F>.<Q>.-` (uniform 5-per-box sample, no reranker). `<F>` is the folder text (as in
RQ1) and `<Q>` the query text. Folder texts are those of RQ1:

- `--` plain label, `g-` model knowledge (K), `gv` K + sampled documents, `i-` K + Web, `iv` K + documents + Web,
  `go` K + own documents only.

**Query text (`<Q>`), in table order:** all hand-written prompts (`hw`). The searched string is
`<plain query>. <expansion>`. One text per topic and query type, the same for every seed.

- `-----`: plain query, no LLM text.
- `-F---` (Filing): the catalogue meanings of 3-5 SNC codes the model predicts for the topic (not the codes), then
  10-15 subject terms in the register of folder labels.
- `--G--` (gist): the topic restated in the language of the records (80-120 words) plus 15-20 entities and terms.
  It comes from the same prompt family as the `g-` folder gist, so `--G--` × `g-` changes *where* the text goes
  and keeps the *kind* of text.
- `--GI-` (gist + Web): the same gist prompt with web notes on the topic (120-200 words, up to 2 searches; the same
  blocked domains and leak checks as the folder notes). The model takes names and terms from the notes and must not
  copy sentences. A topic whose notes were dropped keeps its `--G--` text. Exists with every folder text (`go` runs added 2026-12-18).

**Rows and columns kept (as planned for the paper):** configs `-.----.-.b`, `-.----.-.c`, `-.----.-.e`,
`W.TOFS.-.-`, `W.TOFS.s---2.c`; folder texts `--`, `g-`, `go`; query texts `-----`, `-F---`, `--G--`, `--GI-`. Cut:
HyDE (`H----`, `HF---`), the folder texts `gv`, `i-`, `iv`, and the configs `W.TOFS.s---2.-` and `W.TOFS.-.c`. The full
grid is printed by `python3 paper_analysis/rq2_stats.py visual`.

**How to read the cells:** mean nDCG@5 over the 45 topics (a topic with nothing relevant retrieved counts as 0), 3
decimals; for runs that vary by seed, the mean over the 30 seeds (seed SDs are left out, as planned for the paper).
Bold marks the best value of each config over the cells shown.

**Significance:** ▲/▼ = significantly better/worse than the same row's `-----` (same folder text, plain query).
Paired, two-sided randomization test over the 45 topics (100,000 sign flips), p < 0.05, no multiple-comparison
correction. For runs that vary by seed, each topic's value is its mean over the 30 seeds.

**Values regenerated 2026-12-19** (`python3 paper_analysis/rq2_stats.py paper`), after the FRUS fix rerun, the
doc-side runs of 2026-12-13 and the `go` × `--GI-` runs of 2026-12-18 (no n/a left). The Analysis and Considerations below predate them, and some of their points refer to
cut cells (HyDE, `HF---`, `iv`).

**Best run vs best plain-query run** is computed over the full grid (all folder texts and query texts).

## Tables

### T

**nDCG@5**

| Config             | Folder | `-----` | `-F---` |          `--G--` |       `--GI-` |
| ------------------ | ------ | --------: | --------: | -----------------: | --------------: |
| `-.----.-.b`     | `--` |     0.095 |  0.160 ▲ |              0.115 |           0.049 |
| `-.----.-.b`     | `g-` |     0.185 |  0.256 ▲ |           0.285 ▲ |        0.262 ▲ |
| `-.----.-.b`     | `go` |     0.254 |     0.311 | **0.326** ▲ |        0.310 ▲ |
| `-.----.-.c`     | `--` |     0.148 |     0.149 |           0.072 ▼ |        0.078 ▼ |
| `-.----.-.c`     | `g-` |     0.205 |     0.224 |              0.231 |           0.228 |
| `-.----.-.c`     | `go` |     0.280 |     0.255 |              0.263 | **0.287** |
| `-.----.-.e`     | `--` |     0.159 |     0.177 |              0.142 |           0.146 |
| `-.----.-.e`     | `g-` |     0.268 |     0.278 |              0.275 |           0.288 |
| `-.----.-.e`     | `go` |     0.338 |     0.331 |              0.335 | **0.356** |
| `W.TOFS.-.-`     | `--` |     0.217 |     0.235 |              0.231 |           0.224 |
| `W.TOFS.-.-`     | `g-` |     0.228 |     0.226 |              0.237 |           0.224 |
| `W.TOFS.-.-`     | `go` |     0.224 |  0.247 ▲ |    **0.249** |           0.238 |
| `W.TOFS.s---2.c` | `--` |     0.246 |     0.234 |              0.223 |           0.231 |
| `W.TOFS.s---2.c` | `g-` |     0.284 |     0.265 |              0.273 |           0.284 |
| `W.TOFS.s---2.c` | `go` |     0.282 |     0.285 |              0.303 | **0.306** |

**Best run vs best plain-query run** (does the query side add anything on top of the best folder side?)

| Config             | best plain-query run | best run            |         Δ (p) |
| ------------------ | -------------------- | ------------------- | -------------: |
| `-.----.-.b`     | `go.-----` 0.2536  | `iv.--G--` 0.3316 | +0.078 (0.005) |
| `-.----.-.c`     | `go.-----` 0.2797  | `go.--GI-` 0.2872 | +0.007 (0.744) |
| `-.----.-.e`     | `go.-----` 0.3380  | `go.--GI-` 0.3555 | +0.017 (0.447) |
| `W.TOFS.-.-`     | `i-.-----` 0.2312  | `iv.--G--` 0.2609 | +0.030 (0.011) |
| `W.TOFS.s---2.-` | `i-.-----` 0.2374  | `iv.--G--` 0.2729 | +0.036 (0.006) |
| `W.TOFS.-.c`     | `g-.-----` 0.2789  | `go.--G--` 0.2937 | +0.015 (0.396) |
| `W.TOFS.s---2.c` | `g-.-----` 0.2838  | `go.--GI-` 0.3058 | +0.022 (0.219) |

**Web gist vs topic gist** (`F.--GI-` vs `F.--G--` on the same row; ▲/▼ p < 0.05, · not significant; the paper cells of `rq2_stats.py visual`)

| Config             | Folder | `--GI-` − `--G--` |
| ------------------ | ------ | ---------------------: |
| `-.----.-.b`     | `--` |              ▼ -0.066 |
| `-.----.-.b`     | `g-` |              · -0.023 |
| `-.----.-.b`     | `go` |              · -0.016 |
| `-.----.-.c`     | `--` |              · +0.007 |
| `-.----.-.c`     | `g-` |              · -0.003 |
| `-.----.-.c`     | `go` |              · +0.024 |
| `-.----.-.e`     | `--` |              · +0.004 |
| `-.----.-.e`     | `g-` |              · +0.014 |
| `-.----.-.e`     | `go` |              · +0.021 |
| `W.TOFS.-.-`     | `--` |              · -0.007 |
| `W.TOFS.-.-`     | `g-` |              · -0.013 |
| `W.TOFS.-.-`     | `go` |              · -0.011 |
| `W.TOFS.s---2.c` | `--` |              · +0.008 |
| `W.TOFS.s---2.c` | `g-` |              · +0.012 |
| `W.TOFS.s---2.c` | `go` |              · +0.003 |

**Analysis**

- For BM25:
  - Without LLM text on the folders: Filing (`-F---`, `HF---`) helps significantly (+0.065), HyDE (`H----`) doesn't.
  - Gist combination: great improvement on every folder text with LLM text (`g-`, `gv`, `i-`, `iv`, `go`: +0.073 to
    +0.099), while the gist on plain labels doesn't help (+0.020). Matching the query gist with the folder gist is a
    good choice for BM25, and `iv.--G--` is the best BM25 run.
  - Internet combination (`--GI-`): worse than the gist without internet (`--G--`) on every BM25 row.
- `go.--GI-` (added 2026-12-18): the best value of ColBERT (0.287), Embeddings (0.356) and `W.TOFS.s---2.c` (0.306) on
  T, none significantly different from the plain query or from `go.--G--`. Over the paper rows `--GI-` is never
  significantly better than `--G--`; it is significantly worse for BM25 on the plain labels (−0.066).
- For ColBERT:
  - No help, or a small improvement only for `g-.HF---`. On plain labels the query text even hurts (about −0.07 for
    `H----`, `HF---`, `--G--` and `--GI-`), and `iv.--G--` drops too (−0.050).
- For Embeddings:
  - No significant change from any query text, with or without LLM text on the folders.
- For the baseline (`W.TOFS.s---2.c`):
  - No significant change from any query text.

**Considerations**

- Query text helps mostly with BM25, especially combined with the gist on the folders. BM25 seems to reward shared
  keywords: it gains when both sides use the same kind of words (Filing's catalogue wording against plain labels, the
  query gist against the folder gist).
- For Embeddings and ColBERT, all the gain comes from the folder side; query text doesn't add to it (and on ColBERT it
  hurts the plain labels). ColBERT reads only the first 32 query tokens, so it sees just the start of the expansion.
- The baseline doesn't get more information from the query text either.

**Answering the question in a few words**

For Embeddings and ColBERT, the gain comes only from the folder side, as RQ1 shows; adding query text, alone or
together with folder text, doesn't help.

For BM25, the improvement comes from both sides: Filing helps on the query side alone, the folder text helps alone,
and the best results come from the gist on both sides together.

### TD

**nDCG@5**

| Config             | Folder | `-----` |          `-F---` |          `--G--` |          `--GI-` |
| ------------------ | ------ | --------: | -----------------: | -----------------: | -----------------: |
| `-.----.-.b`     | `--` |     0.108 |              0.183 |              0.103 |              0.098 |
| `-.----.-.b`     | `g-` |     0.200 |           0.265 ▲ |           0.273 ▲ |              0.238 |
| `-.----.-.b`     | `go` |     0.269 |              0.317 | **0.327** ▲ |              0.299 |
| `-.----.-.c`     | `--` |     0.100 |              0.114 |           0.057 ▼ |              0.082 |
| `-.----.-.c`     | `g-` |     0.224 |              0.265 |              0.229 |              0.235 |
| `-.----.-.c`     | `go` |     0.293 |    **0.314** |              0.284 |              0.279 |
| `-.----.-.e`     | `--` |     0.090 |           0.136 ▲ |              0.115 |              0.111 |
| `-.----.-.e`     | `g-` |     0.259 |              0.300 |              0.276 |              0.292 |
| `-.----.-.e`     | `go` |     0.305 |              0.328 |              0.330 | **0.346** ▲ |
| `W.TOFS.-.-`     | `--` |     0.204 |           0.235 ▲ |           0.228 ▲ |           0.217 ▲ |
| `W.TOFS.-.-`     | `g-` |     0.212 |              0.225 |              0.229 |              0.220 |
| `W.TOFS.-.-`     | `go` |     0.217 | **0.244** ▲ |           0.242 ▲ |           0.232 ▲ |
| `W.TOFS.s---2.c` | `--` |     0.217 |              0.247 |              0.230 |              0.216 |
| `W.TOFS.s---2.c` | `g-` |     0.271 |              0.285 |              0.291 |              0.279 |
| `W.TOFS.s---2.c` | `go` |     0.280 |           0.311 ▲ | **0.313** ▲ |           0.295 ▲ |

**Best run vs best plain-query run**

| Config             | best plain-query run | best run            |         Δ (p) |
| ------------------ | -------------------- | ------------------- | -------------: |
| `-.----.-.b`     | `go.-----` 0.2693  | `go.--G--` 0.3274 | +0.058 (0.030) |
| `-.----.-.c`     | `go.-----` 0.2933  | `go.-F---` 0.3140 | +0.021 (0.167) |
| `-.----.-.e`     | `go.-----` 0.3052  | `go.--GI-` 0.3456 | +0.040 (0.014) |
| `W.TOFS.-.-`     | `iv.-----` 0.2196  | `iv.--G--` 0.2472 | +0.028 (0.003) |
| `W.TOFS.s---2.-` | `iv.-----` 0.2256  | `iv.--G--` 0.2570 | +0.031 (0.002) |
| `W.TOFS.-.c`     | `iv.-----` 0.2766  | `go.-F---` 0.3060 | +0.029 (0.076) |
| `W.TOFS.s---2.c` | `iv.-----` 0.2831  | `go.--G--` 0.3131 | +0.030 (0.038) |

**Web gist vs topic gist** (`F.--GI-` vs `F.--G--` on the same row; ▲/▼ p < 0.05, · not significant; the paper cells of `rq2_stats.py visual`)

| Config             | Folder | `--GI-` − `--G--` |
| ------------------ | ------ | ---------------------: |
| `-.----.-.b`     | `--` |              · -0.005 |
| `-.----.-.b`     | `g-` |              · -0.035 |
| `-.----.-.b`     | `go` |              · -0.028 |
| `-.----.-.c`     | `--` |              · +0.025 |
| `-.----.-.c`     | `g-` |              · +0.006 |
| `-.----.-.c`     | `go` |              · -0.006 |
| `-.----.-.e`     | `--` |              · -0.004 |
| `-.----.-.e`     | `g-` |              · +0.016 |
| `-.----.-.e`     | `go` |              · +0.016 |
| `W.TOFS.-.-`     | `--` |              ▼ -0.012 |
| `W.TOFS.-.-`     | `g-` |              · -0.009 |
| `W.TOFS.-.-`     | `go` |              · -0.010 |
| `W.TOFS.s---2.c` | `--` |              · -0.015 |
| `W.TOFS.s---2.c` | `g-` |              · -0.012 |
| `W.TOFS.s---2.c` | `go` |              ▼ -0.018 |

**Analysis**

Mostly the same picture as T:

- BM25: the query gist still helps on `g-`, `gv` and `go`; Filing on plain labels is no longer significant. `go.--G--`
  is the best BM25 run and is significantly better than the best plain-query run.
- ColBERT: query text still hurts the plain labels and never helps the folders with LLM text.
- Embeddings: small significant gains appear on the plain labels (`-F---`, `HF---`, `--GI-`) and for `gv.--GI-` (full
  grid; in the paper rows only `--.-F---`). Since 2026-12-18 `go.--GI-` (0.346 ▲ vs `go.-----` 0.305) is the best
  Embeddings run and is significantly better than the best plain-query run (+0.040, p = 0.014), but not significantly
  different from `go.--G--` (+0.016).
- `--GI-` on `go` is significantly better than the plain query for Embeddings, `W.TOFS.-.-` and `W.TOFS.s---2.c`; it is
  never significantly better than `--G--` in the paper rows, and significantly worse for `W.TOFS.-.-` on `--` (−0.012)
  and `W.TOFS.s---2.c` on `go` (−0.018).
- Baseline: every query text significantly improves `go` (see the table); no significant change on `--` or `g-`.

## MAP and MAP^u (folders without sampled documents)

Generated by `paper_analysis/umap_metric.py` → `paper_analysis/umap/umap.md` (sections "RQ2: query text"
and "RQ2 web gist vs topic gist"); first written 2026-12-20, cells and analysis updated 2026-12-22 from the run of
2026-12-21. Each cell is **MAP / MAP^u** at depth 20, MAP on the same (topic, seed) pairs as MAP^u (1,187 of 1,350
pairs, 43 topics). The sample-blind ALLFL rows (folder text `--` or `g-`) have MAP^u since 2026-12-21: their one
ranking is scored against each seed's seen/unseen split, as in RQ1 (before, they showed `–`). `W.TOFS.-.-` can only
return folders with sampled documents, so its MAP^u is 0 by construction. ▲/▼: significantly better/worse than the
same row's `-----` (randomization test, p < 0.05), on each metric separately. The rows and columns are those of the
nDCG@5 tables above.

### Cells

| Config             | Folder |     `-----` |         `-F---` |         `--G--` |         `--GI-` |
| ------------------ | ------ | ------------: | ----------------: | ----------------: | ----------------: |
| **T**        |        |               |                   |                   |                   |
| `-.----.-.b`     | `--` | 0.059 / 0.064 |   0.100▲ / 0.107 |     0.072 / 0.083 |     0.042 / 0.045 |
| `-.----.-.b`     | `g-` | 0.120 / 0.137 |   0.170 / 0.197▲ | 0.178▲ / 0.208▲ | 0.169▲ / 0.204▲ |
| `-.----.-.b`     | `go` | 0.145 / 0.133 | 0.198▲ / 0.204▲ | 0.205▲ / 0.215▲ | 0.188▲ / 0.197▲ |
| `-.----.-.c`     | `--` | 0.089 / 0.100 |     0.083 / 0.085 | 0.040▼ / 0.041▼ | 0.052▼ / 0.056▼ |
| `-.----.-.c`     | `g-` | 0.127 / 0.157 |     0.141 / 0.160 |     0.124 / 0.148 |     0.137 / 0.171 |
| `-.----.-.c`     | `go` | 0.159 / 0.145 |     0.146 / 0.156 |     0.143 / 0.149 |     0.166 / 0.165 |
| `-.----.-.e`     | `--` | 0.094 / 0.110 |     0.111 / 0.116 |     0.092 / 0.100 |     0.098 / 0.110 |
| `-.----.-.e`     | `g-` | 0.150 / 0.178 |     0.171 / 0.189 |     0.163 / 0.192 |     0.189 / 0.228 |
| `-.----.-.e`     | `go` | 0.192 / 0.169 |     0.201 / 0.183 |   0.197 / 0.208▲ |   0.219 / 0.236▲ |
| `W.TOFS.-.-`     | `--` | 0.093 / 0.000 |   0.108▲ / 0.000 |     0.103 / 0.000 |     0.100 / 0.000 |
| `W.TOFS.-.-`     | `g-` | 0.099 / 0.000 |     0.101 / 0.000 |     0.105 / 0.000 |     0.101 / 0.000 |
| `W.TOFS.-.-`     | `go` | 0.098 / 0.000 |   0.112▲ / 0.000 |   0.113▲ / 0.000 |   0.109▲ / 0.000 |
| `W.TOFS.s---2.c` | `--` | 0.123 / 0.062 |     0.128 / 0.054 |   0.113 / 0.036▼ |     0.116 / 0.045 |
| `W.TOFS.s---2.c` | `g-` | 0.149 / 0.101 |     0.146 / 0.096 |     0.151 / 0.096 |     0.152 / 0.106 |
| `W.TOFS.s---2.c` | `go` | 0.149 / 0.090 |     0.158 / 0.096 |     0.166 / 0.101 |     0.171 / 0.106 |
| **TD**       |        |               |                   |                   |                   |
| `-.----.-.b`     | `--` | 0.073 / 0.079 |     0.124 / 0.139 |     0.073 / 0.080 |     0.069 / 0.072 |
| `-.----.-.b`     | `g-` | 0.124 / 0.145 | 0.174▲ / 0.202▲ |     0.154 / 0.176 |     0.145 / 0.168 |
| `-.----.-.b`     | `go` | 0.156 / 0.144 |   0.197 / 0.200▲ |   0.191 / 0.198▲ |     0.182 / 0.183 |
| `-.----.-.c`     | `--` | 0.065 / 0.063 |     0.088 / 0.085 |     0.047 / 0.044 | 0.044▼ / 0.039▼ |
| `-.----.-.c`     | `g-` | 0.134 / 0.161 |     0.159 / 0.181 |     0.137 / 0.164 |     0.130 / 0.159 |
| `-.----.-.c`     | `go` | 0.164 / 0.150 |   0.182 / 0.177▲ |     0.157 / 0.154 |     0.153 / 0.154 |
| `-.----.-.e`     | `--` | 0.068 / 0.073 |     0.086 / 0.100 |     0.076 / 0.087 |     0.070 / 0.076 |
| `-.----.-.e`     | `g-` | 0.155 / 0.184 |     0.176 / 0.212 |     0.161 / 0.195 |     0.177 / 0.206 |
| `-.----.-.e`     | `go` | 0.184 / 0.192 |     0.201 / 0.214 |     0.193 / 0.212 |   0.209 / 0.221▲ |
| `W.TOFS.-.-`     | `--` | 0.087 / 0.000 |   0.109▲ / 0.000 |   0.102▲ / 0.000 |   0.096▲ / 0.000 |
| `W.TOFS.-.-`     | `g-` | 0.092 / 0.000 |     0.100 / 0.000 |     0.101 / 0.000 |     0.097 / 0.000 |
| `W.TOFS.-.-`     | `go` | 0.099 / 0.000 |   0.110▲ / 0.000 |   0.111▲ / 0.000 |     0.105 / 0.000 |
| `W.TOFS.s---2.c` | `--` | 0.110 / 0.043 |   0.138▲ / 0.058 |     0.116 / 0.038 |   0.109 / 0.033▼ |
| `W.TOFS.s---2.c` | `g-` | 0.143 / 0.098 |     0.156 / 0.106 |     0.152 / 0.106 |     0.146 / 0.098 |
| `W.TOFS.s---2.c` | `go` | 0.154 / 0.094 |   0.173▲ / 0.110 |     0.165 / 0.101 |     0.157 / 0.096 |

### Web gist vs topic gist: Δ MAP / Δ MAP^u (`--GI-` − `--G--`, same row)

| Config             | Folder |                     T |                TD |
| ------------------ | ------ | --------------------: | ----------------: |
| `-.----.-.b`     | `--` | −0.031▼ / −0.038▼ | −0.004 / −0.007 |
| `-.----.-.b`     | `g-` |     −0.009 / −0.004 | −0.008 / −0.008 |
| `-.----.-.b`     | `go` |     −0.016 / −0.018 | −0.009 / −0.015 |
| `-.----.-.c`     | `--` |       +0.011 / +0.015 | −0.003 / −0.005 |
| `-.----.-.c`     | `g-` |       +0.013 / +0.023 | −0.007 / −0.005 |
| `-.----.-.c`     | `go` |       +0.023 / +0.017 |  −0.003 / +0.000 |
| `-.----.-.e`     | `--` |       +0.007 / +0.010 | −0.007 / −0.011 |
| `-.----.-.e`     | `g-` |       +0.026 / +0.036 |   +0.016 / +0.011 |
| `-.----.-.e`     | `go` |       +0.022 / +0.028 |   +0.015 / +0.009 |
| `W.TOFS.-.-`     | `--` |      −0.003 / +0.000 |  −0.005 / +0.000 |
| `W.TOFS.-.-`     | `g-` |      −0.004 / +0.000 |  −0.003 / +0.000 |
| `W.TOFS.-.-`     | `go` |      −0.004 / +0.000 |  −0.006 / +0.000 |
| `W.TOFS.s---2.c` | `--` |       +0.003 / +0.009 | −0.007 / −0.004 |
| `W.TOFS.s---2.c` | `g-` |       +0.001 / +0.010 | −0.007 / −0.008 |
| `W.TOFS.s---2.c` | `go` |       +0.004 / +0.005 | −0.008 / −0.005 |

### Figure

`paper_analysis/rq2_mapu_figure.py` → `paper_analysis/figures/rq2_mapu.tex` (preview:
`paper_analysis/figures/rq2_mapu_preview.png`). Bars are MAP^u and black ticks are MAP on the same pairs, for the four query
texts, on ALLFL b/c/e and `W.TOFS.s---2.c`; four panels, top to bottom: T `g-`, T `go`, TD `g-`, TD `go` (`g-` added
2026-12-22). The plain query is gray. Same style as the RQ1 figure: no significance marks, legend with the codes only.
The script checks every value against the `g-`/`go` cells of `umap.md`.

### my analysis


T:

- following the trend for bm25, MAP and MAPu have better results when adding query values (significant)
- the results for embeddings are better when adding more values to a query (it brings more unseen folders up)
- on the other hand, for the doc. baseline, it doesn't help that much, bringing even worst result sometimes
- query alone is not that good, but when combined is nice.
  => report these good results, and comment in the lines of query alone, and query + folder

TD is similar, but have better results for the doc. baseline

### Analysis

1. **With LLM text on the folders (`g-` or `go`), the query text helps the folders without documents on ALLFL, and
   often more than MAP shows.**

   - BM25: every query text raises MAP^u significantly on T, with `g-` (0.137 → 0.197 / 0.208 / 0.204) and with `go`
     (0.133 → 0.204 / 0.215 / 0.197). With `g-`, Filing is significant on MAP^u only (MAP 0.120 → 0.170, not
     significant). On TD, Filing does for both (`g-` 0.145 → 0.202, `go` 0.144 → 0.200) and the gist for `go`
     (0.198); the `go` TD gains are not significant on MAP.
   - Embeddings: the gist and the web gist raise MAP^u significantly with `go` on T (0.169 → 0.208 / 0.236), and the web
     gist on TD (0.192 → 0.221). MAP is not significant in any of these cells. With `g-`, nothing is significant, but
     every query text raises MAP^u in both forms (T 0.178 → 0.189 / 0.192 / 0.228; TD 0.184 → 0.212 / 0.195 / 0.206),
     most with the web gist on T (+0.050).
   - ColBERT: only Filing with `go` on TD (0.150 → 0.177). With `g-`, small changes either way (T 0.157 → 0.160 /
     0.148 / 0.171; TD 0.161 → 0.181 / 0.164 / 0.159).
   - `g-` and `go` reach about the same MAP^u once a query text is added (BM25 T: 0.197 / 0.208 / 0.204 vs 0.204 /
     0.215 / 0.197; Embeddings T: 0.189 / 0.192 / 0.228 vs 0.183 / 0.208 / 0.236). Tested 2026-12-22 (`umap.md`, "RQ2
     contrasts"): with a query text, `go` − `g-` is ▲ on MAP in 17 of the 18 ALLFL cells, while on MAP^u it is −0.010 to
     +0.022 and never ▼ (▲ in 4 cells: BM25 `-F---` T, BM25 `--G--` TD, Embeddings `--G--` and `--GI-` TD).
     So the query text reaches the unseen folders without folder text grounded in the sample: on BM25 it works on
     the sample-blind gist as well as on `go`.
   - This qualifies the nDCG@5 reading "for Embeddings and ColBERT, all the gain comes from the folder side": with LLM
     folder text, the query text moves Embeddings' unseen relevant folders up the ranking, even where the top 5 does
     not show it (significantly only with `go`).
2. **Without LLM text on the folders, the query text does not help the unseen folders.** On the plain labels (`--`),
   no query text raises MAP^u significantly on any ALLFL ranker. BM25 Filing raises it most (T 0.064 → 0.107, TD
   0.079 → 0.139; MAP ▲ on T only). On ColBERT the gist and the web gist lower it significantly on T (0.100 → 0.041 /
   0.056), and the web gist on TD (0.063 → 0.039).
3. **On the document side, the query text does not reach the folders without documents.** On `W.TOFS.s---2.c`, no
   query text changes MAP^u significantly with `g-` or `go`. On the plain labels it even lowers MAP^u: `--G--` on T
   (0.062 → 0.036) and `--GI-` on TD (0.043 → 0.033). The TD gains of `go` with Filing are on MAP only
   (0.154 → 0.173 ▲; MAP^u 0.094 → 0.110, not significant), as is the plain-label Filing gain (0.110 → 0.138 ▲).
4. **The web adds nothing measurable to the query gist on unseen folders.** `--GI-` − `--G--` on MAP^u is
   significant in one cell only, and negative: BM25 on the plain labels, T (−0.038; MAP −0.031, also significant).
   The largest positive differences are not significant: Embeddings T with `g-` (+0.036) and `go` (+0.028).
5. **Against the document-side baseline** (`W.TOFS.s---2.c` `--` `-----`, MAP^u 0.062 T / 0.043 TD), every ALLFL
   `g-`/`go` run with a query text is ▲ on MAP^u (T +0.086 to +0.174, TD +0.110 to +0.178; `umap.md`, "RQ2
   contrasts"), also where MAP is not significant.

## Next Steps

- Is the interaction a lexical effect, BM25 matching words the LLM wrote on both sides, which embeddings do not need?
