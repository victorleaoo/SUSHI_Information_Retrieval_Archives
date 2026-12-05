# Other places the handbook entries could help (not done)

The handbook test (`reports/handbook_fl_commands.md`, results in `reports/handbook_fl.md`) covers the query side only:
FL with each code's entry (query set QHB), T and TD, U5, on PLAIN, FLAUG and FLEV. This list is for deciding what, if
anything, comes next.

Two facts shape it:

- **One base text for every table.** Every table's folder text starts with `label_parent_expanded + scope_truncated`
  (`run_generator.py:325`), and any generated text is appended after it. So the entries can change that base text,
  with no LLM, or the prompts that write the appended text.
- **The spreadsheet already comes from these handbooks.** Its `label1963`, `label1965` and `raw_scope` fields are the
  handbooks' titles and scope notes. What the full entries add is the "Includes…" lines, the SEE cross-references,
  the category instructions and the edition.

Costs are at standard prices. FL-ev's comes from `hw/usage/grounded.json`.

| # | Where | How the entries help | LLM cost | Retrieval |
|---|---|---|---|---|
| F1 | Base index text, all tables | Replace `scope_truncated` with the folder's full entry, from its edition | $0 | Every run shares it, so a subset (e.g. PLAIN + FLAUG); new folder-side code needed |
| F2 | FL-aug, `g-` (`DescribeFolder`) | The entry instead of the short scope note, so the gist is written from the real definition | ~$0.5 (1336 calls) | FLAUG table |
| F3 | Doc2Query, `h- k- f- q-` | Headings, keywords and facets from the full entry | ~$0.5–2 | The 4 FDQ tables |
| F4 | FL-ev, `gv` / `go` | The entry added to the sampled-docs prompt | ~$16 for U5 (was $14.8); K5 ~$24 | FLEV and FLEVOWN; over budget |
| F5 | FW, `i-` (gist text only, notes kept) | The entry next to the web notes | ~$0.3–0.5 | FW table |
| F6 | Web notes themselves | The entry to steer the web searches | ~$5+ | FW and FWEV; over budget |
| Q1 | QWEB's FL (a set with web notes and the handbook) | One Filing call with both | ~$0.3 | QWEB tables |
| Q2 | QHB on the other tables (FLEVOWN, FLOPTCV, FLOPTALL, FDQ*, FW, FWEV) | Reuses QHB's text | $0 | Add the tables to `SET_SCOPE["handbook"]` |
| Q3 | QHB on K5 (FLEV's FL column) | Reuses QHB's text | $0 | Allow `handbook` with `--sampling uneven` |
| Q4 | QHB for TDN | Out of scope for now (TDN is not analyzed) | ~$0.1 | 43 runs |
| R1 | Reranker | The entry instead of the first `SCOPE_WORDS` of scope | ~$1–3 per pick set | Reranks; already pending (`rerun_after_leak_fix.md` §3) |
| H1 | The handbooks' subject index (the last ~70 pages of each) | Subject term → code ("JAILS … SOC 11-4"): what a records clerk filed by | ~$0.2 as a QHB variant | Parsing the dotted index lines from OCR; not tried |
| X | GEPA Filing (QCV/QALL), CT, HyDE | GEPA is closed; CT and HyDE don't use codes | — | — |

My view: F1 (free) and F2 (cheap) are the best next steps if QHB helps. If QHB doesn't help, the folder-side ones are
unlikely to either, since the spreadsheet already carries the titles and scope notes. F4 and F6 don't fit the budget.
