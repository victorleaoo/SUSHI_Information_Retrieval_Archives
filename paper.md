# Introduction 

## Questions 

Given the folder ranking in sparsely digitized archives task, in which some folders have digitized documents and others not (but both can be relevant for a topic), we have the main question of **What can LLM evidence bring to folder ranking whe most folders have no digitized documents?**.

To answer that question, we are going to focus, at first, on three research questions:

- **RQ1 (Source):** How much do the model's own knowledge, the sampled documents and the Web (FL-web) each add, alone and combined?
    * This will explore the runs with the following naming:
        * **Main (folder side, plain query):** `U5.{T--,TD-,TDN}.-.----.-.{b,c,e}.<F>.-----.-`, with `<F>` set to:
            * `--`: no LLM text (baseline)
            * `g-`: model knowledge only (K)
            * `gv`: K + sampled documents (D)
            * `i-`: K + Web (W)
            * `iv`: K + D + W
            * `go`: K + the folder's *own* documents only (borrowed evidence replaced by `g-`)
        * **Contrasts:**
            * `g-` vs `--`: K alone
            * `gv` vs `g-`: what D adds
            * `i-` vs `g-`: what W adds
            * `iv` vs `gv` and `iv` vs `i-`: whether the two sources add up or overlap
            * `go` vs `g-`: own documents
            * `gv` vs `go`: borrowed documents. This is the contrast closest to the main question, because borrowed evidence only reaches folders that have *no* sampled documents of their own.
        * **Query-side source (secondary):** with the folder fixed to `--`, configs `-.----.-.{b,c,e}` and `W.TOFS.s---2.c`:
            * `--GI-` vs `--G--`: Web notes in the topic gist
            * `{-F-M-,HF-M-}` vs `{-F---,HF---}`: Classification Handbook entries in the filing prediction. These exist only for **T and TD**, so compare on those two only.
        * **Robustness (sample shape):** `K5.*.-.----.-.{b,c,e}.{gv,iv}.*` vs the same U5 runs. The `--`, `g-` and `i-` baselines need no K5 copy, because their ALLFL text and runs don't depend on the sample.
    * *Why these runs:*
        * "Alone" is K only (`g-` vs `--`). "Combined" is each source added on top of K: K+D (`gv`), K+W (`i-`) and K+D+W (`iv`). D and W never appear without K, because the LLM writes every text.
        * All six texts use the same output format (paragraph + concepts) and only change what goes into the prompt, so the differences are about the source, not the form.
        * Keeping the query plain (`-----`) means only the folder text changes.
        * Only ALLFL configs are used because `gv`, `go` and `iv` were run **only on ALLFL** (`running_experiments.py` header: "ALLFL rows only"). ALLFL is also the only index where folders without documents compete directly.
    * *Why not other runs:*
        * The TOFS configs have no `gv`, `go` or `iv` runs.
        * Query-side runs combined with folder text belong to RQ2, and GEPA or Doc2Query text belongs to RQ3. Mixing them in would confuse source with place or form.
        * The handbook (`M-`) is a fourth source (institutional documentation), not Web, so keep it as a separate secondary contrast.
- **RQ2 (Place):** Is the gain on the query side, the folder side, or both, and how do they interact?
    * This will explore the runs with the following naming:
        * **Main 2×2 (hand-written only):** `U5.{T--,TD-,TDN}.<config>.<F>.<Q>.-`, with `<F>` ∈ {`--`, `g-`} and `<Q>` ∈ {`-----`, `--G--`}:
            * `--.-----`: none
            * `--.--G--`: query side only
            * `g-.-----`: folder side only
            * `g-.--G--`: both sides
        * **Configs:** `-.----.-.{b,c,e}` and `W.TOFS.s---2.c`
        * **Same 2×2 with other texts:**
            * `<Q>` ∈ {`-F---`, `HF---`}
            * `<F>` ∈ {`gv`, `i-`, `iv`}, crossed with `-F---` and `--G--` only (these tables have no `HF` column), ALLFL configs only
        * **Interaction test:** for each topic, compute (both − folder only) − (query only − none) and test it against 0 with Wilcoxon. A negative value means the two sides overlap (the query gain shrinks once the folders already carry LLM text).
    * *Why these runs:*
        * `G` (query) and `g-` (folder) come from the same gist prompt family on both sides, so the 2×2 changes *where* the text goes while keeping the *kind* of text the same.
        * `W.TOFS.s---2.c` is included because it is the full system: there the folder text also enters the `folderlabel` field of the sampled documents, not just the ALLFL index. It is also the best doc-side config and the one GEPA and the reranker used.
    * *Why not other runs:*
        * `H----` (HyDE alone) exists only with `--` folders, so it can't be crossed. Use `HF---` for HyDE in the 2×2, and keep `H----` only as a query-only reference point.
        * `-P`, `-A`, `p-`, `a-` and Doc2Query would add a change of form (RQ3).
        * Web-query runs (`--GI-`) belong to RQ1. `i-.--GI-` can be an optional "Web on both sides" cell, but not part of the main 2×2.
- **RQ3 (Form):** Do other ways of writing the text (GEPA cross-validated prompts, Doc2Query) improve on the hand-written prompts?
    * This will explore the runs with the following naming:
        * **GEPA, query side** (folder `--`): `{H---P,-F--P,--G-P,HF--P}` vs `{H----,-F---,--G--,HF---}`
        * **GEPA, folder side** (query plain): `p-.-----` vs `g-.-----`
        * **GEPA, both sides:** `p-.{-F--P,--G-P,HF--P}` vs `g-.{-F---,--G--,HF---}`
        * **GEPA query on evidence folders:** `gv.{-F--P,--G-P}` vs `gv.{-F---,--G--}` (ALLFL only)
        * **Doc2Query** (query plain, then `-F---` and `--G--`): `{h-,k-,f-,q-}` vs `g-`. Choose `h-` (headings only, the pure Doc2Query form) as the primary contrast **before** looking at results. Treat `k-`, `f-` and `q-` as a field ablation, Holm-corrected.
        * **Configs:** `-.----.-.{b,c,e}` and `W.TOFS.s---2.c`
    * *Why these runs:*
        * Each contrast changes only how the text is written: same position, same input, same retrieval.
        * `-P` and `p-` are held out (2-fold CV), so the topic being evaluated never trained the prompt that wrote its text.
        * The query-side GEPA metric used `W.TOFS.s---2.c` and ALLFL BM25 (`b`), and the folder-side GEPA metric used only ALLFL BM25. So `c` and `e` show whether the gain carries over to rankers GEPA never scored.
        * Doc2Query's N was matched to the hand-written word count, so `h-` vs `g-` isn't simply "more text".
    * *Why not other runs:*
        * `-A` and `a-` were optimized on all 45 evaluation topics (in-sample). Report them only as an upper bound or overfitting gap (`-A` − `-P`), with no significance claims.
        * `FLEVOPTCV` and `FLEVOPTALL` (GEPA instructions applied to the evidence prompt) are left out of this study.
        * GEPA also changed output length (which is why the looser validators were needed), so form and length are confounded. Report mean word counts next to the scores.
- **Runs left out of all three RQs:**
    * `B.--F-.-.-`, `B.TOFS.-.-`, `C.TOFS.-.-`, `E.TOFS.-.-` and `W.TOFS.-.-` score a folder only from its sampled documents, so they can never return a folder without documents. Unseen Recall@5 is 0 by construction, so they can't answer the main question. They can go in an appendix as "effect on the sampled side".
    * `W.TOFS.-.c` differs from `W.TOFS.s---2.c` only by SNC propagation, a non-LLM component, so it is redundant.
    * The reranked runs (`.R`, `all_runs_luna_rerank/`): their families were chosen by nDCG@5 on the same 45 evaluation topics, and they answer a different question (reranking, not text). Present them in their own section.
- **Testing (web app, `web_app/utils_stats.py`):** a paired, two-sided randomization test over the 45 topics. It flips the sign of each topic's difference at random 100,000 times (fixed seed 2026), with α = 0.05.
    * Each topic's value is its nDCG@5 averaged over the seeds both runs share. A seed-independent run (e.g. `g-` on ALLFL) uses its single value. A topic with nothing relevant retrieved counts as 0.
    * Seeds are only described ("A better in k of n seeds"). They are not the unit of the test.
    * The web app tests one pair at a time and applies **no** multiple-comparison correction. Apply Holm by hand to the p-values of each RQ's set of contrasts, and report T, TD and TDN separately.

## How to Measure

From SUSHI, the main metric is **nDCG@5**.

**Suggestion to Doug for this paper:** create a metric that will measure **How many relevant folders without sampled documents a run finds (Unseen Recall@5)**. This seeks to understand if LLM-generated text is bringing information for folders without documents that could not be found in other experiments.

# Methodology

## Experiments Setup

### Overview

The LLM experiments add generated text to one or both sides of the folder-ranking pipeline:
- On the **query side** the text is appended to the topic's query; 
- On the **folder side** it is appended to each folder's label. 

The work has three stages: (1) generation (`generation/`,
`optimization/`), (2) retrieval and evaluation (`running_experiments.py`), and (3) reranking (`rerank.py`):
1. All text is generated once, offline, and stored as JSON under `data/llm_calls_luna/<set>/`, one directory per *set* of prompts (`hw/`, `opt_cv/`, `opt_all/`, `web/`, `handbook/`, `d2q*/`, `hw_ownonly/`). 
1. The retrieval runner then reads those files, builds the indexes, searches and evaluates. 
1. An optional third stage reranks the top 20 of selected runs with the LLM.

  *Source: `running_experiments.py:1-50`; `common.py:10`; `rerank.py:1-23`.*

### Language model and framework

- **Framework.** Every generation, optimization and reranking call goes through DSPy (version 3.4.0).
- **Model.** A single OpenAI model, `gpt-6-luna`, called as `openai/gpt-6-luna`. It is used in two configurations:
  - **Task LM:** `reasoning_effort="none"`, `num_retries=8`. It writes all query and folder text, runs the candidates during optimization, and is the default reranker.
  - **Reflection LM:** `reasoning_effort="high"`. GEPA uses it only to propose new instructions.

    *Source: `lm.py:19-20`; `common.py:12`; `optimization/optimize_query.py:90-92`;
    `optimization/optimize_folder.py:84-93`.*

- **Adapter.** `dspy.JSONAdapter`: every input and output is a named, typed JSON field, and token usage is tracked per prediction. 

  *Source: `lm.py:21`.*

- **Web search.** This is the only step outside DSPy. It calls the OpenAI Responses API directly, with the same model, the built-in `web_search` tool, `tool_choice="required"` and reasoning effort `low` by default (see [Web notes](#web-notes-shared-by-qweb-fw-and-fwev)). 
  
  *Source: `generation/web_notes.py:155-158, 201-207, 378`.*

### What the model receives

- **Collection context (`CTX`).** Every prompt includes the same fixed paragraph. It describes the collection (U.S. Department of State Subject-Numeric Files on Brazil, 1963-1973), the political period (Goulart, the 1964 coup and the military governments), and how folders are labelled with Subject-Numeric Codes (SNC: a primary subject, a country code and a numeric subdivision). 

  *Source: `collection_context.py:1-10`; `common.py:24`.*

- **Topics.** 45 topics, each in three formulations: T (title), TD (title + description) and TDN (title + description + narrative). The LLM gets the formulation's fields one per line. 

  *Source: `common.py:26-30, 37-44`; `running_experiments.py:13, 601-611`.*

- **Folder catalogue** (`data/folders_metadata/FoldersV1.3.json`, 1,336 folders). For each folder the model gets the label, the SNC, the code's meaning (`label_parent_expanded`), the scope note (`raw_scope`, else `scope_truncated`) and the date range `start to end`. Any missing value is written as the text `None`. 

  *Source: `common.py:9, 47-82`; `optimization/guard.py:29`.*

- **SNC code list.** The collection's 378 codes, one line each, as `CODE | MEANING`.
  - 320 codes take their most frequent `label_parent_expanded` as the meaning.
  - 58 codes have none. Their meaning is built from their folder labels, with the code, classification marks, dates, box numbers and similar noise removed.
  - Folders with SNC `Unknown` are left out.
  - The Filing prompt's output type restricts predicted codes to this list (a `Literal` over the 378 codes).
  
  *Source: `signatures.py:11-72, 104`.*

### Structured generation, validation and repair

1. **Prompts as DSPy signatures.** Each prompt is a `dspy.Signature`: its docstring is the instruction, and its typed input and output fields carry descriptions, such as the expected length and number of terms.
  
  *Source: `signatures.py:77-327`.*

2. **Refine.** Each signature runs inside `dspy.Refine(N=3, reward_fn=<validator>, threshold=1.0)`, so the model gets up to three attempts to produce an output that passes the validator. 

  *Source: `signatures.py:385-388`.*

3. **Batching and repair round.** Items run in batches on 10 threads. After the first pass, items that are still invalid get one repair round (`repair_rounds=1` by default). The repair round uses a fresh rollout id (`10 × round`), so it makes new calls instead of reading the cache.

  *Source: `signatures.py:390-404`; `generation/generate_query_side.py:97-105, 132-133`; `generation/generate_folder_side.py:80-93`.*

4. **Validators.** The hand-written ("Step 2") checks are:

   | Validator | Applies to | Passes when |
   |---|---|---|
   | `ok_docs` | HyDE | exactly 3 passages, each starting "This document is about", 40-120 words |
   | `ok_filing` | Filing | 3-7 codes, all in the code list; 5-20 subject terms |
   | `ok_core_themes` | query gist | paragraph of 60-150 words; 10-30 related concepts |
   | `ok_folder` | folder gist | paragraph starts "This folder contains", 70-185 words; 10-30 concepts |
   | `ok_d2q(N)` | Doc2Query | 3-5 facets; 8-12 keywords; exactly N distinct topics of 2-12 words, none phrased as a question or request; every topic mapped to a facet and every facet used |
   | `ok_permutation` | reranker | the ranking is a permutation of 1..n |

   *Source: `signatures.py:332-371`.*

5. **Looser checks for optimized prompts.** Text from GEPA-optimized prompts is checked only for being usable (`--checks structural`: parsed, no empty field, codes from the list). GEPA changed the output lengths, so the Step 2 length limits would reject most of it. 

  *Source: `optimization/generate_query_opt.py:14-20, 44-61`; `optimization/generate_folder_opt.py:24-29`; `generation/generate_folder_side.py:27-34`.*

6. **Fallback.** Retrieval drops any output that stays invalid. That topic uses the plain query, and that folder keeps its plain label. 

  *Source: `running_experiments.py:516-534`.*

7. **Stored record.** Each generation stores the raw response, the parsed fields, the `valid` flag, the program (prompt set) that wrote it, its token counts and a timestamp. 

  *Source: `generation/generate_query_side.py:56-66`; `generation/generate_folder_side.py:46-62`.*

### Document samples and seeds

- **Reporting seeds.** 30 seeds (`RANDOM_SEED_LIST`). 

  *Source: ⚠ outside `src/run_generator.py:42-44`.*

- **Uniform sample (U5).** 5 documents per box. Each seed's sample is pinned to
  `ecf/random_generated/ECF_UNIFORM_Random_Seed_<seed>.json` and always read from that file, never drawn again, because a fresh draw follows filesystem order (`os.listdir`) and differs between copies of `data/raw`.
    
    *Source: `pin_samples.py:1-10, 37-66`; `common.py:13-16, 116-131`.*

- **Uneven sample (K5).** The frozen files `ECF_UNEVEN_Random_Seed_<seed>.json`: 630 documents, with a Zipf-like number of documents per box taken from `RGdistribution.xlsx`. 

  *Source: `common.py:13-16, 112-113`; `running_experiments.py:58-62, 1063-1068`.*

- **Provenance.** Every evidence file records its sampling, its ECF path, a sha256 of its sorted training documents and its evidence rule. A resumed run refuses a file whose sample or rule differs. 
  
  *Source: `common.py:134-137`; `generation/generate_folder_grounded.py:97-102, 148-159`.*

- **Optimization seeds.** GEPA scores with seeds 7, 13, 21, 56 and 88. An assertion checks that none of them is a reporting seed. 

  *Source: `optimization/scorer.py:37-38`.*

### How the generated text enters retrieval

**Query side.** The searched string is `<base query>. <expansion>` (just the base query when the expansion is empty). The expansion for each query column is:

| Column | Expansion text |
|---|---|
| `BASE` | none (plain query) |
| `DOC` | the 3 HyDE passages joined by `". "` |
| `FL` | the catalogue meanings of the predicted codes (not the codes themselves), joined by spaces, then the subject terms joined by `", "` |
| `DOCFL` | `DOC` text + `". "` + `FL` text |
| `CT` | the core-themes paragraph, then the related concepts joined by `", "` |

*Source: `running_experiments.py:155-156, 601-619`; `optimization/query_programs.py:20-57`; `generation/generate_query_side.py:42-53`; ⚠ outside `src/augmentation_text.py:11-59`.*

**Folder side.** A folder's generated text is its core-themes paragraph followed by its related concepts. It is appended to the folder's label text as `<label>. <generated text>`, where the label text is `label_parent_expanded + " " + scope_truncated` (or the raw `label` when those are missing). That `folderlabel` field is used in two places:

- the **ALLFL index**, one entry per folder covering all folders, documents or not;
- the **`folderlabel` field of every sampled document** on the document side, so the text also reaches the rankers that search the sample.

  *Source: `running_experiments.py:5-9, 621-632`; `optimization/folder_scorer.py:6-7, 141-144`; ⚠ outside `src/augmentation_text.py:62-74`, `src/run_generator.py:318-332, 343-376`.*

**Retrieval configurations** (segments 3-6 of the run name). Every table runs these 10 configurations, except the evidence-based tables `FLEV` (`gv`), `FLEVOWN` (`go`) and `FWEV` (`iv`), which run only the three ALLFL configurations (`-.----.-.b` / `.c` / `.e`):

| Config | What it runs |
|---|---|
| `B.--F-.-.-` | BM25 over the `folderlabel` field of the sampled documents |
| `B.TOFS.-.-` | BM25 over title, OCR, folder label and summary of the sampled documents |
| `C.TOFS.-.-` | ColBERT over TOFS |
| `E.TOFS.-.-` | Embeddings over TOFS |
| `W.TOFS.-.-` | RRF of tuned BM25 + Embeddings + ColBERT over TOFS |
| `W.TOFS.-.c` | W, then hybrid fusion with the ALLFL ColBERT ranker |
| `W.TOFS.s---2.c` | W + similar-SNC score propagation (ceiling k = 2), then hybrid with ALLFL ColBERT |
| `-.----.-.b` / `.c` / `.e` | ALLFL only: BM25 / ColBERT / Embeddings over every folder's label text |

Implementation details:
- **ColBERT** (`lightonai/colbertv2.0`) is scored exactly, by MaxSim against every document (top 100), instead
  of through a PLAID index, whose build is random even with fixed seeds.
- **Embeddings:** `all-mpnet-base-v2`, cosine similarity.
- **BM25** runs on Terrier.
- **Folder score:** a folder's score is the maximum score of its documents, or comes from score propagation.
- **Hybrid fusion:** weighted RRF with k = 0 and weights 1.0 (document side) and 0.65 (ALLFL).

*Source: `running_experiments.py:68-73, 134-141, 202-231, 357-446, 683-719`; `optimization/scorer.py:55-59`; ⚠ outside `src/hybrid_models.py:6`.*

**Outputs.** Each run directory holds:
- `info.json` with the table, column, query set, folder text source and seeds;
- one `<Random<seed>|AllFolderLabel>_TopicsFolderMetrics.json` per seed, written last, which also serves as the resume marker;
- the top-20 ranking per seed under `runs/`;
- the evaluator's aggregate files.

*Source: `running_experiments.py:33-35, 723-764`.*

## LLM-Generated Run Name Notation

Every run of the LLM study has a **9-segment** name. The first six segments are the retrieval notation of the earlier (pre-LLM) runs; **the last three describe the LLM text**:

```text
[Sample].[Query type].[Sample ranker].[Sample fields].[Score propagation].[ALLFL ranker].[Folder text].[Query text].[Reranker]
```

The runner builds every name with one call to the shared codec, so this mapping is the single source of truth.

  *Source: `running_experiments.py:248-252`; ⚠ outside `src/run_names.py:1-19, 93-96`, `RUN_NOTATION.md` §5.*

**Convention for segments 7-8:** a lowercase letter marks a technique applied on the folder side, and the same letter in uppercase marks that technique on the query side (`g`/`G` gist, `h`/`H` hypothetical text, `i`/`I` internet notes, `p`/`P` held-out GEPA prompt, `a`/`A` GEPA prompt trained on all topics). 

*Source: `src/run_names.py:14`; `RUN_NOTATION.md` §5.*

### Segment 7: folder text (2 characters, `[generator][grounding]`)

| Code | Internal table | Folder text |
|---|---|---|
| `--` | `PLAIN` | plain folder label, no LLM text |
| `g-` | `FLAUG` | gist (core themes + related concepts) from the classification only, hand-written prompt |
| `gv` | `FLEV` | gist grounded in sampled-document evidence (own documents, else borrowed); one text set per seed |
| `go` | `FLEVOWN` | `gv` text where the evidence is the folder's own documents, `g-` text elsewhere (no new LLM call) |
| `i-` | `FW` | gist written with web notes on the folder's subject |
| `iv` | `FWEV` | `gv` with the same web notes |
| `p-` | `FLOPTCV` | gist from a GEPA-optimized folder prompt, 2-fold cross-validated (held-out) |
| `a-` | `FLOPTALL` | gist from the GEPA folder prompt optimized on all 45 topics (in-sample) |
| `h-` | `FDQ` | Doc2Query subject headings |
| `k-` / `f-` / `q-` | `FDQK` / `FDQF` / `FDQKF` | headings + keywords / + facets / + keywords and facets |

  *Source: ⚠ outside `src/run_names.py:23-37`; tables: `running_experiments.py:157-184`.*

### Segment 8: query text (5 characters, `[H][F][G]` + `[prompt source]`)

| Positions 1-3 | Column | Query text |
|---|---|---|
| `---` | `BASE` | plain query |
| `H--` | `DOC` | + 3 hypothetical documents (HyDE) |
| `-F-` | `FL` | + predicted filing (meanings of 3-5 predicted SNC codes + subject terms) |
| `HF-` | `DOCFL` | + both |
| `--G` | `CT` | + gist of the topic (core themes + related concepts) |

| Positions 4-5 | Query set | Who wrote the query text |
|---|---|---|
| `--` | `hw` | hand-written prompts |
| `I-` | `web` (QWEB) | hand-written Core Themes prompt + web notes (with `G` only) |
| `M-` | `handbook` (QHB) | hand-written Filing prompt + Records Classification Handbook entries (with `F` only) |
| `-P` | `opt_cv` (QCV) | GEPA-optimized prompt, 2-fold cross-validated (held-out) |
| `-A` | `opt_all` (QALL) | GEPA-optimized prompt trained on all 45 topics (in-sample) |

The `BASE` column searches the plain query, so it is identical for every query set and runs only with `hw`.

  *Source: ⚠ outside `src/run_names.py:39-55, 68-72`; `running_experiments.py:155-156, 188-195, 291`.*

### Segment 9: reranker

`-` means no reranking. `R` means an LLM listwise rerank of the first stage's top 20. 

  *Source: ⚠ outside  `src/run_names.py:57-58`; `rerank.py:1-23`.*

### Which combinations were defined

Not every folder table is crossed with every query column. Each table defines its own columns:

| Table (seg. 7) | Query columns (seg. 8, positions 1-3) |
|---|---|
| `PLAIN` (`--`) | `BASE`, `DOC`, `FL`, `DOCFL`, `CT` |
| `FLAUG` (`g-`), `FLOPTCV` (`p-`), `FLOPTALL` (`a-`) | `BASE`, `FL`, `DOCFL`, `CT` |
| `FLEV` (`gv`), `FLEVOWN` (`go`), `FW` (`i-`), `FWEV` (`iv`), `FDQ*` (`h-`, `k-`, `f-`, `q-`) | `BASE`, `FL`, `CT` |

The limited query sets are restricted further:
- `web` (QWEB) runs only the `CT` column, on `PLAIN`, `FLAUG`, `FLEV`, `FW` and `FWEV`.
- `handbook` (QHB) runs only `FL` and `DOCFL`, on `PLAIN`, `FLAUG` and `FLEV`, and has text for T and TD only.
- Neither runs on the K5 sample.

*Source: `running_experiments.py:157-177, 188-200, 483-507, 1067-1068`;
`generation/generate_query_side.py:13-16`.*

## Experiments: how each strategy was produced

### Where the full prompts are

Each prompt is a DSPy signature: the instruction is the class docstring, and the per-field descriptions (lengths, counts) are part of the prompt. The web-search prompts are plain format strings. The GEPA-optimized instructions are the text files GEPA wrote; they replace only the docstring, and the signature's fields stay the
same.

| Strategy | Run code | Full prompt |
|---|---|---|
| HyDE | `H` | [`signatures.py` L77-91 (`HypotheticalDocuments`)](src/dspy_experiments/signatures.py#L77-L91) |
| Filing | `F` | [`signatures.py` L94-107 (`PredictFiling`)](src/dspy_experiments/signatures.py#L94-L107); code list built at [L46-71](src/dspy_experiments/signatures.py#L46-L71) |
| Filing with handbook | `-F-M-` | [`signatures.py` L110-131 (`PredictFilingHandbook`)](src/dspy_experiments/signatures.py#L110-L131); code-list lines from [`handbook.py` L322-336](src/dspy_experiments/handbook.py#L322-L336) |
| Gist / Core Themes | `G` | [`signatures.py` L134-147 (`CoreThemes`)](src/dspy_experiments/signatures.py#L134-L147) |
| Core Themes with web notes | `--GI-` | [`signatures.py` L134-147](src/dspy_experiments/signatures.py#L134-L147) + paragraph [L239-245](src/dspy_experiments/signatures.py#L239-L245), assembled at [L255-258](src/dspy_experiments/signatures.py#L255-L258) |
| Folder gist | `g-` | [`signatures.py` L150-169 (`DescribeFolder`)](src/dspy_experiments/signatures.py#L150-L169) |
| Folder gist with evidence | `gv` | [`signatures.py` L171-197 (`DescribeFolderWithEvidence`)](src/dspy_experiments/signatures.py#L171-L197) |
| Folder gist with web notes | `i-` | [`signatures.py` L150-169](src/dspy_experiments/signatures.py#L150-L169) + paragraph [L246-254](src/dspy_experiments/signatures.py#L246-L254), assembled at [L259-260](src/dspy_experiments/signatures.py#L259-L260) |
| Folder gist with evidence and web notes | `iv` | [`signatures.py` L171-197](src/dspy_experiments/signatures.py#L171-L197) + paragraph [L246-254](src/dspy_experiments/signatures.py#L246-L254), assembled at [L261-264](src/dspy_experiments/signatures.py#L261-L264) |
| Doc2Query | `h-` `k-` `f-` `q-` | [`signatures.py` L200-234 (`Doc2QueryFolder`, `d2q_signature`)](src/dspy_experiments/signatures.py#L200-L234) |
| Web-search notes (topics, folders) | (input to `I`, `i`) | [`generation/web_notes.py` L61-93 (`TOPIC_PROMPT`, `FOLDER_PROMPT`)](src/dspy_experiments/generation/web_notes.py#L61-L93) |
| GEPA reflection, query side | `-P` `-A` | [`optimization/reflection.py` L12-32](src/dspy_experiments/optimization/reflection.py#L12-L32) |
| GEPA reflection, folder side | `p-` `a-` | [`optimization/optimize_folder.py` L50-73](src/dspy_experiments/optimization/optimize_folder.py#L50-L73) |
| GEPA-optimized query instructions | `-P` `-A` | [`data/llm_calls_luna/programs/`](data/llm_calls_luna/programs/): `{docs,filing,core_themes}_{A,B,ALL}.txt` (`*_hw.txt` = the hand-written starting point) |
| GEPA-optimized folder instructions | `p-` `a-` | [`data/llm_calls_luna/programs/`](data/llm_calls_luna/programs/): `folder_{A,B,ALL}.txt` |
| Reranker | `R` | [`signatures.py` L270-294 (`RerankFolders`, `RerankFoldersByLabel`)](src/dspy_experiments/signatures.py#L270-L294) |
| Collection context (in every prompt) | — | [`collection_context.py` L1-10](src/dspy_experiments/collection_context.py#L1-L10) |

### Query side (hand-written prompts, set `hw`, positions 4-5 = `--`)

Each prompt receives `CTX` and the topic's formulation (T, TD or TDN). One output is generated per topic and formulation (45 × 3). All three are generated by the same script.

  *Source: `generation/generate_query_side.py:1-5,34-39, 69-125`.*

- **HyDE (`H`, `HypotheticalDocuments`).**
  - Role: an expert historian writes exactly 3 passages of 60-90 words, each beginning "This document is about".
  - Each passage reads as an excerpt of a document in the collection, in the vocabulary of the records' creators: it names posts, officials, ministries, programs and places, and avoids hedging.
  - It must not invent telegram numbers, file references or document identifiers.

  *Source: `signatures.py:77-91, 334-337`.*

- **Filing (`F`, `PredictFiling`).**
  - Role: an expert archivist of the filing system receives the full 378-line code list.
  - Instruction: predict where such records would have been filed *at the time of creation*, under their routine administrative subject rather than their later historical interest.
  - Outputs: 3-5 codes from the list (most likely first) and 10-15 subject terms in the register of folder labels.
  - Only the codes' catalogue meanings and the terms go into the query, not the codes.

  *Source: `signatures.py:94-107, 339-341`; `generation/generate_query_side.py:42-53`.*

- **Gist / Core Themes (`G`, `CoreThemes`).**
  - The need is restated "in the language of the records themselves": one paragraph of 80-120 words describing the documents sought (not a question).
  - Plus 15-20 specific historical entities, institutions, programs, places and terms, in local-language forms where those were used.

  *Source: `signatures.py:134-147, 343-344`.*

- **`HF` (`DOCFL`)** combines the HyDE and Filing outputs above. It makes no extra call. 

  *Source: `running_experiments.py:29-31`; ⚠ outside `src/augmentation_text.py:20, 40-41`.*

### Query side: prompt variants

- **QHB, Filing with the Records Classification Handbook (`M-`).**
  - Task: the same as Filing (`PredictFilingHandbook`), plus one paragraph telling the model that each code comes with its entry in the Department of State's Records Classification Handbook.
  - Code lines: each line becomes `CODE | MEANING [edition]: entry`.
  - Edition: 1965 when the code's folders have a `label1965`, else 1963. The entry is found by that label's printed title within the code's category pages of the OCR'd handbook (title similarity ≥ 0.8), not by the code.
  - Category codes get the category's instructions paragraph. Entries are cut at 120 words.
  - The 58 codes without a label are looked up by code and used only after manual approval. Entries can also be rejected on review.
  - Coverage: T and TD only. Its `DOCFL` column reuses the `hw` HyDE passages, so only the filing differs. The query text is built exactly as for FL. Zero-shot.

  *Source: `signatures.py:110-131`; `handbook.py:1-27, 39-46, 237-336, 456-463`; `generation/generate_query_side.py:13-16, 113-120, 136-151`.*

- **QWEB, Core Themes with web notes (`I-`).**
  - The `CoreThemes` prompt with one added input (`web_notes`, 100-200 words) and one added paragraph: take names and terms from the notes, ignore anything unrelated or outside the period, and do not copy sentences.
  - A topic whose notes were dropped (see [Web notes](#web-notes-shared-by-qweb-fw-and-fwev)) keeps its `hw` text,
    marked `web_fallback`.

  *Source: `signatures.py:237-258`; `generation/generate_web.py:1-16, 87-114`.*

- **QCV / QALL, GEPA-optimized query prompts (`-P` / `-A`).** See [GEPA optimization](#gepa-prompt-optimization).

### Folder side

- **PLAIN (`--`).** The catalogue label text, with no LLM text. 

  *Source: `running_experiments.py:566-570`.*

- **FLAUG (`g-`, `DescribeFolder`).**
  - One call per folder (1,336), from the catalogue fields only. The prompt states that no documents are available.
  - Output: a 100-150-word paragraph beginning "This folder contains", plus 15-20 entities and terms "such records would plausibly name", in local-language forms where those were used.
  - The descriptions are the same for every seed.

  *Source: `signatures.py:150-169, 346-349`; `generation/generate_folder_side.py:1-12, 73-96`.*

- **FLEV (`gv`, `DescribeFolderWithEvidence`).**
  - One call per folder and per seed. The model gets the classification plus document evidence (`title - summary`) and merges them into one description with the same output format as FLAUG.
  - Evidence rule: all of the folder's own sampled documents; otherwise at most 5 documents from the first non-empty pool among same SNC, similar SNC and same box (never mixed).
  - Borrowed documents are sampled deterministically, with an RNG seeded by `seed:folder_id`.
  - The prompt says which kind of evidence it is (`own`, `same_snc`, `similar_snc`, `same_box`). For borrowed evidence it warns that the documents are **not** in this folder and must not be presented as if they were.
  - Folders with no evidence use the FLAUG prompt, so the cache returns the same answer as FLAUG.

  *Source: `signatures.py:171-197`; `common.py:17-22`; `generation/generate_folder_grounded.py:1-17, 58, 71-94, 148-197`.*

- **FLEVOWN (`go`).** Makes no LLM call. Per seed and folder it takes FLEV's description when the evidence is the folder's own documents and FLAUG's otherwise. It separates the effect of grounding in the folder's own documents from grounding in borrowed ones. 

  *Source: `generation/own_only.py:1-15, 29-46`.*

- **FW (`i-`, `DescribeFolderWeb`).**
  - The FLAUG prompt with an added `web_notes` input: notes on the folder label's subject, shared by all folders with that label.
  - Added paragraph: the notes describe the subject in general, not this folder. The model must never state or imply that their content is in the folder, must ignore anything outside the folder's date range, and must not copy sentences.

  *Source: `signatures.py:246-260`; `generation/generate_web.py:1-16, 117-144`.*

- **FWEV (`iv`, `DescribeFolderWithEvidenceWeb`).**
  - FLEV's prompt, evidence rule and seeds, plus the same per-label web notes FW used (no new search), so per seed the notes are the only difference from FLEV.
  - If a label's notes are searched again, every seed's description for that label is removed and regenerated.

  *Source: `signatures.py:261-264`; `generation/generate_web_grounded.py:1-24, 40-115`.*

- **Doc2Query (`h-`, `k-`, `f-`, `q-`, `Doc2QueryFolder`).**
  - One call per folder, from the catalogue fields only. The prompt is adapted from Doc2Query++ and frames the task as anticipating "the subjects that would lead a researcher to this folder".
  - Outputs: 3-5 broad facets; 10 keywords, both in the period's terms and in present-day terms; N search topics (noun-phrase subject headings of 3-10 words naming one specific matter each, never a question); and the facet of each topic, so that the topics cover every facet.
  - N matches the hand-written folder text in length: N = round(mean `hw` words / 7), kept within 6-25.
  - Text per variant: `h-` = topics only, `k-` = topics + keywords, `f-` = topics + facets, `q-` = all three. The
    topics are joined by `"; "`.

  *Source: `signatures.py:200-234, 351-367`; `generation/generate_d2q.py:1-18, 40-67, 83-99, 110-138`.*

- **FLOPTCV / FLOPTALL (`p-` / `a-`).** FLAUG with the GEPA-optimized folder instruction. See [GEPA optimization](#gepa-prompt-optimization).

### Web notes (shared by QWEB, FW and FWEV)

- **Calls.** One Responses-API call per item, with forced web search. The prompts are hand-written.
- **Topics.** One item per topic and formulation (135). Up to 2 tool calls, medium search context, 120-200 words of notes.
- **Folders.** One item per *distinct folder label*, with 1 tool call, low search context and 100-150 words. The search is about the subject in U.S.-Brazil relations and in Brazil, 1963-1973.
- **Note content.** Both prompts ask for English notes made of specifics in the forms used at the time (institutions, programs, laws, events with years, places, positions, commodities, technical terms, with Portuguese names or acronyms). They exclude general background, assessments and anything after the collection's period, and they forbid URLs and citations. Citations and links left in the answer are stripped.
- **Leakage control.**
  - The tool blocks the collection's publishers and mirrors (`archives.gov`, `brown.edu`, `cdo.comcap.uem.br`, `nara.getarchive.net`), FRUS (`history.state.gov`), the SUSHI/NTCIR pages (`research.nii.ac.jp`), `arxiv.org` and `github.com`.
  - Every answer is also checked afterwards: a blocked domain or NARA's S3 path among the sources or citations, or a mention of "SUSHI"/"NTCIR", counts as a leak.
  - An item that leaks, returns no notes, is incomplete or performed no search is retried once. If the retry fails too, the item is `dropped` and its consumers use the `hw` text.

  *Source: `generation/web_notes.py:1-34, 50-93, 101-123, 161-240`.*

### GEPA prompt optimization

**Folds.**

1. Topics are sorted by their unexpanded baseline score (mean over T, TD and TDN), hardest first.
2. Fold A takes every other topic and fold B the rest (23 and 22 topics).
3. Inside each split, every third topic in baseline order is used for validation (about 2/3 train, 1/3 validation).
4. Program A is applied to fold B's topics and program B to fold A's. Split ALL uses all 45 topics and is in-sample.

  *Source: `optimization/make_folds.py:1-40`.*

**Query side (QCV / QALL).**

- **Optimizer:** `dspy.GEPA`, started from the hand-written instruction of each arm (HyDE, Filing, Core Themes), on each split (A, B, ALL), for 9 runs. Settings: a budget of 800 metric calls, 8 threads, `seed=0`. The candidate with the best validation score is kept.
- **Metric:** `MultiSeedScorer` runs the expanded query through (i) `W.TOFS.s---2.c` on each of the 5 optimization seeds and (ii) ALLFL BM25, both on plain folder labels, and takes nDCG@10.
  - HyDE optimizes the document-side score W only.
  - Filing and Core Themes optimize (W + B) / 2.
- **Feedback to the reflection model:** the change from the plain query; relevant folders found and missed, and non-relevant folders in the top 5, each identified by its catalogue wording and decided by majority over the seeds; and, for Filing, the chosen codes against the codes of the relevant folders.
- **Reflection prompt:** GEPA's default prompt, modified to ask for strategies that generalize to unseen needs: no SNC codes, no wording copied from the topics or folder descriptions, and no rules that fit only the examples.

  *Source: `optimization/optimize_query.py:1-23, 58-142, 144-158`; `optimization/scorer.py:1-13, 37-40, 85-148`; `optimization/feedback.py:1-83`; `optimization/reflection.py:1-49`; `optimization/query_programs.py:20-63`.*

**Folder side (FLOPTCV / FLOPTALL).** A folder instruction cannot be scored one folder at a time, so each candidate instruction is scored in three steps:

1. Describe all 1,336 folders with it (plain `Predict`, no Refine; cached per instruction).
2. Index label + description for every folder in ALLFL BM25.
3. Average nDCG@10 over T, TD and TDN for each topic.

The rest of the setup:
- **Optimizer:** `gepa.optimize` with a custom adapter. Each run makes 10 proposals with a minibatch of 5 training topics.
- **Feedback:** for each topic, the relevant folders ranked too low (with their descriptions and the topic words those descriptions lack) and the non-relevant folders ranked above them.
- **Reflection prompt:** rewritten to ask for general guidance with no names, codes or copied wording. It also requires keeping the output format and the rule against invention.
- **Guard.** Every candidate goes through a guard afterwards. A candidate fails if it contains (i) a numeric SNC code from the collection, (ii) a word from the title of one of the split's topics, or (iii) a three-word phrase that also occurs in the split's topics or in the catalogue text of their relevant folders. Common collection vocabulary is exempt. The kept candidate is the best on validation that passes the guard (the hand-written instruction always passes).
- **Parity check:** scoring the `hw` descriptions must reproduce the reported `U5.*.-.----.-.b.g-.-----.-` runs (FLAUG, BASE).

  *Source: `optimization/folder_scorer.py:1-17, 89-165, 175-218, 222-242`; `optimization/optimize_folder.py:1-27, 50-73, 97-175, 178-191`; `optimization/guard.py:1-88`.*

**Generating the final text.**
- **`opt_cv` (held-out):** each topic's query text comes from the program trained on the *other* fold. Every folder is described twice, by `folder_A` and by `folder_B`, and each topic is searched on the index of the program that did not see it.
- **`opt_all` (in-sample):** a single program writes the text for every topic, and one set of folder descriptions is used by all topics.

  *Source: `optimization/generate_query_opt.py:1-20, 65-123, 126-149`; `optimization/generate_folder_opt.py:1-18, 52-57, 81-101`; `running_experiments.py:10-15, 185-187, 583-599`.*

### LLM listwise reranking (segment 9 = `R`)

- **Selection rule.** Fixed before any reranking: a *family* is a table × configuration × query column × query set, scored by the mean nDCG@5 of its T, TD and TDN runs. Only U5 runs count, and in-sample `opt_all` text is excluded. Seven families are picked: the best plain-query PLAIN family, and the best FLAUG, FW and FLEV families with the plain query and with an expansion. One extra stage (FWEV, `W.TOFS.s---2.c`, CT, `order` fix) comes from the plan.
- **Prompt and inputs.** The reranker sees the topic's plain text and the first stage's top 20. Each candidate is shown as `[n] LABEL | MEANING | SCOPE NOTE` (scope cut at 40 words).
  - First stages that searched the sampled documents (`*.TOFS`) use `RerankFolders`, which adds the title and summary of up to 3 of the folder's documents in that seed's sample and states that a folder without documents can still be the best match.
  - The others use `RerankFoldersByLabel`.
- **Validation and settings.** The output must be a permutation (`ok_permutation`, inside Refine). Anything else is repaired by dropping repeats and out-of-range numbers and appending the missing candidates in their first-stage order.

*Source: `rerank.py:1-23, 66-91, 199-223, 315-366, 380-420`; `signatures.py:267-294, 369-382`.*