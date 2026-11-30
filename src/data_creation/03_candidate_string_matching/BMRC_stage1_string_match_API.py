#!/usr/bin/env python3
"""Upstream 03 — the Dimensions API full-text search for UK Biobank name variants.

Its de-duplicated hits (id, title, abstract, year; abstract required) are what the three
models of 04_llm_tagging label; 04's `three_model_combined_labels.csv` is `P.LLM_LABELS`,
which data-creation stage 10 unions with the showcase list. The former stage 2 (keep only
hits found in the BMRC corpus copy) is retired: it could only drop hits, never add one.

The key is read from the environment (DIMENSIONS_API_KEY, or the repository secret's name
DIMENSION_KEY), never from this file.

YEARS. Data creation keeps every year; the 2013–2025 window belongs to the analyses only.
The 2026-11 labels cover 2013–2025. A later search adds years without touching them:

    # e.g. 2026 only -> matched_ukb_full_api_with_abstract_2026-2026.csv; label it with 04
    # and save the labels as data/validation/three_model_combined_labels_2026.csv.gz —
    # stage 10 unions every three_model_combined_labels*.csv* file (P.LLM_LABEL_FILES).
    DIMENSIONS_API_KEY=... UKB_SEARCH_OUTPUT_DIR=<dir> python BMRC_stage1_string_match_API.py \
        --start-year 2026 --end-year 2026

The term-year cache is keyed by term and year, so re-searching a year re-uses its cached
hits; delete that year's cache files to pick up records Dimensions added since (e.g. the
last, still-growing year).
"""
from __future__ import annotations

import argparse
import datetime
import io
import os
import re
import time
from contextlib import redirect_stdout, redirect_stderr

import dimcli
import pandas as pd

OUTPUT_DIR = os.environ.get("UKB_SEARCH_OUTPUT_DIR", "/well/mills/projects/scientometric/data_copy_script")
CACHE_DIR = f"{OUTPUT_DIR}/ukb_term_year_cache_no_acronym"

# The 2013–2025 search wrote these names; other year spans add "_<start>-<end>".
API_RAW_CSV = f"{OUTPUT_DIR}/matched_ukb_full_api_raw_1.csv"
API_MATCHED_CSV = f"{OUTPUT_DIR}/matched_ukb_full_api_with_abstract_1.csv"

LIMIT = 1000
SLEEP_SECONDS = 0.25
MAX_RETRIES = 8

# Defaults: from 2013 (the first search year) to the current calendar year.
START_YEAR = 2013
END_YEAR = datetime.date.today().year


def output_paths(start: int, end: int) -> tuple[str, str]:
    """(raw, de-duplicated) CSV paths for a year span; 2013–2025 keeps its original names."""
    if (start, end) == (2013, 2025):
        return API_RAW_CSV, API_MATCHED_CSV
    tag = f"{start}-{end}"
    return (f"{OUTPUT_DIR}/matched_ukb_full_api_raw_{tag}.csv",
            f"{OUTPUT_DIR}/matched_ukb_full_api_with_abstract_{tag}.csv")

SEARCH_TERMS = [
    '"UK Biobank"',
    '"UK Bio Bank"',
    '"United Kingdom Biobank"',
    '"United Kingdom Bio-bank"',
    '"United Kingdom Bio Bank"',
    '"biobank" AND "United Kingdom"',
    '"bio-bank" AND "united kingdom"',
    '"Bio Bank" AND "United Kingdom"',
    '"biobank" AND "UK"',
    '"bio-bank" AND "UK"',
    '"bio bank" AND "UK"',
]


def p(msg: str):
    print(msg, flush=True)


def safe_name(term: str) -> str:
    s = re.sub(r'[^A-Za-z0-9]+', '_', term).strip('_')
    return s[:100] if s else "term"


def dimensions_login(api_key: str):
    dimcli.login(key=api_key, endpoint="https://app.dimensions.ai/api/dsl/v2")
    return dimcli.Dsl()


def build_query(term: str, year: int, skip: int) -> str:
    return f'''
    search publications for """ {term} """
    where year={year} and abstract is not empty
    return publications[id + title + abstract + year] limit {LIMIT} skip {skip}
    '''


def run_query(dsl, query: str):
    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(buf):
        result = dsl.query(query)
    captured = buf.getvalue()

    df = result.as_dataframe()
    if df is None or len(df) == 0:
        df = pd.DataFrame(columns=["id", "title", "abstract", "year"])

    for col in ["id", "title", "abstract", "year"]:
        if col not in df.columns:
            df[col] = None

    return df[["id", "title", "abstract", "year"]].copy(), captured, result


def scrape_term_year(dsl, term: str, year: int) -> pd.DataFrame:
    cache_path = f"{CACHE_DIR}/{safe_name(term)}_{year}.csv"

    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path)
        p(f"[CACHE] term={term} | year={year} | rows={len(df)}")
        return df

    parts = []
    skip = 0
    total_count = None
    page = 0

    while True:
        page += 1
        query = build_query(term, year, skip)

        part = None
        result = None
        last_err = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                part, captured, result = run_query(dsl, query)
                if captured.strip():
                    p(f"[DSL] term={term} | year={year} | page={page} | {captured.strip()[:300]}")
                break
            except Exception as e:
                last_err = e
                wait = min(120, SLEEP_SECONDS * (2 ** (attempt - 1)))
                p(f"[RETRY] term={term} | year={year} | page={page} | attempt={attempt}/{MAX_RETRIES} | error={e} | sleep={wait:.1f}s")
                time.sleep(wait)

        if part is None:
            p(f"[FAILED] term={term} | year={year} | error={last_err}")
            break

        if total_count is None:
            try:
                total_count = result["_stats"]["total_count"]
            except Exception:
                total_count = None
            p(f"[TERM-YEAR START] term={term} | year={year} | total_count={total_count}")

        n = len(part)
        p(f"[PAGE] term={term} | year={year} | page={page} | skip={skip} | rows={n}")

        if n == 0:
            break

        part["search_term"] = term
        parts.append(part)
        skip += n

        if total_count is not None and skip >= total_count:
            break
        if n < LIMIT:
            break
        if skip >= 50000:
            p(f"[WARNING] term={term} | year={year} reached 50,000 pagination cap. Consider splitting further.")
            break

        time.sleep(SLEEP_SECONDS)

    if len(parts) == 0:
        out = pd.DataFrame(columns=["id", "title", "abstract", "year", "search_term"])
    else:
        out = pd.concat(parts, ignore_index=True)

    out.to_csv(cache_path, index=False)
    p(f"[TERM-YEAR DONE] term={term} | year={year} | rows={len(out)} | saved={cache_path}")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Dimensions full-text search for UK Biobank name variants")
    parser.add_argument("--start-year", type=int, default=START_YEAR)
    parser.add_argument("--end-year", type=int, default=END_YEAR)
    args = parser.parse_args(argv)
    start_year, end_year = args.start_year, args.end_year
    if start_year > end_year:
        raise SystemExit("--start-year is after --end-year")
    raw_csv, matched_csv = output_paths(start_year, end_year)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

    p("=" * 100)
    p("Stage 1: notebook-style UKB Dimensions scrape, without UKB/UKBB acronym-only terms")
    p(f"Years: {start_year}-{end_year}")
    p(f"Number of terms: {len(SEARCH_TERMS)}")
    p(f"Cache dir: {CACHE_DIR}")
    p("=" * 100)

    api_key = os.environ.get("DIMENSIONS_API_KEY") or os.environ.get("DIMENSION_KEY")
    if not api_key:
        raise SystemExit("set DIMENSIONS_API_KEY (or DIMENSION_KEY) in the environment")
    dsl = dimensions_login(api_key)
    p("[API] Logged into Dimensions.")

    all_parts = []
    start_all = time.time()
    total_iters = len(SEARCH_TERMS) * (end_year - start_year + 1)
    done = 0

    for term in SEARCH_TERMS:
        for year in range(start_year, end_year + 1):
            done += 1
            t0 = time.time()

            p("\n" + "-" * 100)
            p(f"[PROGRESS] {done}/{total_iters} | term={term} | year={year}")

            df = scrape_term_year(dsl, term, year)
            if len(df) > 0:
                all_parts.append(df)

            elapsed = time.time() - t0
            total_elapsed = (time.time() - start_all) / 60

            current_raw = sum(len(x) for x in all_parts)
            if len(all_parts) > 0:
                current_unique = pd.concat(all_parts, ignore_index=True)["id"].astype(str).nunique()
            else:
                current_unique = 0

            p(f"[PROGRESS] term-year raw rows={len(df)} | cumulative_raw={current_raw} | cumulative_unique_ids={current_unique}")
            p(f"[TIME] this term-year={elapsed:.2f}s | total_runtime={total_elapsed:.2f} min")

    if len(all_parts) == 0:
        raw_df = pd.DataFrame(columns=["id", "title", "abstract", "year", "search_term"])
        dedup_df = pd.DataFrame(columns=["id", "title", "abstract", "year"])
    else:
        raw_df = pd.concat(all_parts, ignore_index=True)
        raw_df["id"] = raw_df["id"].astype(str).str.strip()
        raw_df = raw_df[raw_df["id"] != ""].copy()

        dedup_df = (
            raw_df
            .sort_values(["id", "year"])
            .drop_duplicates(subset=["id"], keep="first")
            [["id", "title", "abstract", "year"]]
            .sort_values("id")
            .reset_index(drop=True)
        )

    raw_df.to_csv(raw_csv, index=False)
    dedup_df.to_csv(matched_csv, index=False)

    total_elapsed = (time.time() - start_all) / 60
    p("=" * 100)
    p("[STAGE 1 DONE]")
    p(f"Raw rows across term-year searches : {len(raw_df)}")
    p(f"Unique matched publication ids     : {len(dedup_df)}")
    p(f"Raw API CSV                        : {raw_csv}")
    p(f"Deduplicated API CSV               : {matched_csv}")
    p(f"Total runtime                      : {total_elapsed:.2f} min")
    p("=" * 100)


if __name__ == "__main__":
    main()
