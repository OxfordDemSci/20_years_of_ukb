# 03 — Dimensions API search for UK Biobank name variants (upstream)

`BMRC_stage1_string_match_API.py` searches the full text of Dimensions publications, per
year 2013–2025, for 11 UK Biobank name variants (no acronym-only terms), keeping records
that have an abstract. Its de-duplicated output (`matched_ukb_full_api_with_abstract_1.csv`:
id, title, abstract, year) is the input of `04_llm_tagging`, whose combined labels are
`P.LLM_LABELS` (`data/validation/three_model_combined_labels.csv.gz`). Data-creation stage
10 accepts the three-model TRUE agreement (3/3) and unions it with the showcase list.

The former stage 2 (`BMRC_stage2_local_parquet_match.py`, keep only hits present in the
BMRC corpus copy) and the BMRC de-duplication (`02_deduplication`) are retired (D58): stage
2 could only drop API hits, and de-duplication is replaced by version linking in stage 11,
which links records into works and never deletes one. Both remain in git history.

```bash
DIMENSIONS_API_KEY=... UKB_SEARCH_OUTPUT_DIR=/path/to/out \
    python src/data_creation/03_candidate_string_matching/BMRC_stage1_string_match_API.py
```

The script still runs where it was written (BMRC, `module load Miniforge3`, a venv with
`dimcli pandas`), but it needs only the API, not the cluster. A term-year cache under
`$UKB_SEARCH_OUTPUT_DIR/ukb_term_year_cache_no_acronym/` makes a rerun resume.
