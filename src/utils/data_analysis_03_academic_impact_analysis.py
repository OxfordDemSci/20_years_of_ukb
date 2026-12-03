"""Data layer for the consolidated 03_academic_impact notebook.

WHY THIS MODULE EXISTS
----------------------
The academic-impact analysis is run over the same count tables once per classification
system. The active workflow lives in:

    src/data_analysis/03_academic_impact.ipynb, Part I   ANZSRC Fields of Research

The archived RCDC workflow remains supported by this data layer:

    archived 03_academic_impact_02_rcdc_analysis.ipynb   NIH Research/Condition/Disease

The RCDC notebook was archived on 2026-08-26 and is no longer run, but the RCDC arm is
still fully supported here (see CATEGORY_SPECS) — which is the point: everything below is
written for two callers, so the archived one can be brought back without touching it.

Only the charts differ between them. Everything up to the charts — resolving which
partials belong to which arm, dropping unusable years, building the whole-database
denominator, the activity index, the citation windows and the impact table — is
identical, and was identical in two notebooks for exactly as long as it took someone
to fix a guard in one of them. It lives here instead, so a fix lands in both.

The notebooks keep what a reader wants to edit: the parameter block at the top and
the plotting code at the bottom. This module keeps what they must agree on.

USAGE (both notebooks do exactly this)

    from utils import data_analysis_03_academic_impact_analysis as AI
    CTX = AI.build(COUNTS_DIR, COL_TYPE, level=..., ...)
    globals().update(CTX)          # ukbb, whole, TOP_CODES, IMPACT, ...

`globals().update` is deliberate: it keeps the chart code reading `whole_ts` rather
than `CTX["whole_ts"]`, so a chart can be moved between the two notebooks unchanged.
Everything it injects is listed in `build`'s docstring and nothing else is added.

WHAT IT DOES NOT DO
-------------------
No plotting, and no matplotlib import. Charts belong to the notebook that draws them;
this module hands over frames and the guards that say what those frames can support.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .shared_analysis_window import ANALYSIS_START_YEAR, ANALYSIS_END_YEAR, filter_analysis_window
from .shared_paths import raw_path

# The measure columns the count job writes. Everything is derived from these two plus
# whichever citation weights the partials happen to carry.
BASE_MEASURES = ("n_papers", "n_frac")
CITATION_WEIGHTS = ("n_cit", "n_fcr", "n_top10", "n_top10f", "n_top50f", "n_mncs")

# `n_top10p` — the API proxy that called a paper top-decile when mncs cleared a K
# calibrated per (year, type) — is DELIBERATELY ABSENT from that list. The `deciles` mode
# now measures the real cut-off per (year, field) by counting, so the proxy is no longer
# the best available answer, only the cheapest; and while it was in the list it did
# damage, because it is the weight with the shortest usable window and the impact window
# was the intersection over every weight (it alone held the window at 2022 while the
# measured decile reached 2023). The API script no longer writes the column either, so
# putting it back here is not enough on its own — the counts would have to be rebuilt
# with a run that emits it.
#
# Top-decile measures, best first. Charts that want "the share of the most-cited tenth"
# take the best one a given run has rather than naming one and breaking without it.
TOP_DECILE_WEIGHTS = ("n_top10f", "n_top10")

# The same idea at the coarser cut: papers at or above their own field-year MEDIAN. Only
# the API pathway carries it (the median falls out of the whole-database facet for free,
# where the decile has to be searched for cell by cell), so charts take it if it is there
# and draw one band fewer if it is not.
TOP_HALF_WEIGHTS = ("n_top50f",)

WEIGHT_NAMES = {
    "n_cit": "raw citations",
    "n_fcr": "field-normalised citation ratio (FCR, from the corpus)",
    "n_top10": "top-decile rate (decile of the whole corpus)",
    "n_top10f": "top-decile rate (decile of the field itself)",
    "n_top50f": "above the field's own median (the better-cited half of the field)",
    "n_mncs": "mean-normalised citation score (field reference built by the count job)",
}

# Weights that are already normalised by publication year, and so cannot be biased by
# citations still accruing — only made noisier. The recency lag is not applied to these,
# which is what lets them reach a year that the raw-citation weights cannot.
#
# top10f/top50f belong here for the same reason mncs does, and used not to be listed:
# both are scored against a cut-off MEASURED WITHIN THEIR OWN (year, field), so a young
# year is compared against a young year's bar. The lag exists to stop a paper being
# judged on citations it has not had time to collect; a per-year cut-off has already
# done that. Leaving them out cost the whole impact window its last year for nothing —
# the former window was the intersection over every weight, so the two dragged 2024 off
# every chart while the cut-offs for 2024 sat measured in field_thresholds.csv.
YEAR_NORMALISED = ("n_fcr", "n_mncs", "n_top10f", "n_top50f")

# =============================================================================
# WHICH WEIGHTS MAY BECOME A RATIO
# =============================================================================
# `rci_<w>` divides UK Biobank's mean weight in a field by the whole database's, pooled
# over the impact window. That pooling is only safe when each paper has ALREADY been
# normalised against its own publication year, because the two arms' papers are not
# spread over the window the same way: UK Biobank's output is still ramping, so over
# 2015-2025 between 64% and 78% of its papers in its top fields are from the last four
# years, against 40-49% of the world's. A weight that accrues with age therefore enters
# the numerator's mean with a far younger population than the denominator's, and the
# ratio comes out too low — pooled 1.48 against a year-controlled 1.73 for Epidemiology,
# and 1.54 against 2.13 for Biological Psychology.
#
# So `n_cit` (and `n_recent`) get NO rci_/act_ column. They stay in the frames, because
# a SHARE of a field's citations is a perfectly good measure — the numerator and the
# denominator are then the same set of papers, and the composition cancels — but they
# are not turned into a mean-over-mean ratio. Everything below is per-year normalised
# before it is aggregated: mncs against the field-year mean, top10f/top50f against a
# field-year cut-off, fcr and top10 against a year (or year-type) reference. That is also
# why all three sit in YEAR_NORMALISED above and so escape the recency lag.
RCI_WEIGHTS = ("n_fcr", "n_mncs", "n_top10", "n_top10f", "n_top50f")

# =============================================================================
# WHAT THE ACTIVITY INDEX IS MEASURED AGAINST
# =============================================================================
# The index is a ratio of shares — UK Biobank's share of its own output that sits in X,
# over the database's share of ITS output that sits in X — so the answer depends
# entirely on what "the database" is taken to mean. Three choices, and they are not
# variations on a theme:
#
#   "global"         every paper Dimensions indexes, art history included. The reference
#                    is "all published research". Every biomedical field therefore comes
#                    out high, because the comparison includes a world of research UK
#                    Biobank was never going to be part of.
#
#   "universe"       the same, restricted to divisions named as relevant. This is the
#                    obvious fix and it is worth knowing that it does LESS than it looks:
#                    dropping categories rescales every field's index by ONE constant
#                    (UK Biobank's share of its mass inside the universe, over the
#                    database's). Measured on FOR 2015-2025 with divisions 31/32/42/52
#                    that constant is 2.70 — identical to four decimals for every field.
#                    Nothing is re-ranked. What moves is where parity sits, which is not
#                    nothing: it makes "1.0" mean "as concentrated as HEALTH research".
#
#   "within_parent"  each L4 field against its own L2 division, both arms:
#
#                        (UKBB's L4 / UKBB's L2) / (world's L4 / world's L2)
#
#                    This is the one that removes "UK Biobank is a biomedical resource"
#                    from the comparison, because it divides that out per field instead
#                    of once globally — and it genuinely re-ranks (Spearman 0.45 against
#                    global over the top 40 fields). Public Health reads 3.3x globally
#                    and 0.9x within Health Sciences: against all research it looks like
#                    a speciality, against health research UK Biobank is slightly under-
#                    represented in it. Needs a hierarchy, so FOR only.
#
# Flat systems (RCDC) have no parent to normalise within. Their equivalent of the
# universe restriction is RCDC_VIEW, which selects a slice of the vocabulary — and by
# the same argument that too rescales the index rather than re-ranking it.
ACTIVITY_BASES = ("global", "universe", "within_parent")

# ANZSRC 2020 divisions that a UK Biobank paper could plausibly compete in. Used only
# by the "universe" base; edit in the notebook rather than here if you disagree.
HEALTH_DIVISIONS = ("31", "32", "42", "52")


# =============================================================================
# WHICH SYSTEM, WHICH FILES
# =============================================================================
# "{p}" is the file prefix, so counts / totals / coverage all resolve through one
# entry. The FOR arm predates the --category flag, so its legacy filenames carry no
# category token; each arm lists its patterns most-specific first and the first
# pattern that matches anything wins.
CATEGORY_SPECS = {
    "for": {
        "label": "Fields of Research (ANZSRC 2020)",
        "unit": "field",
        "levels": ("L2", "L4"),
        "patterns": {"ukbb": ("{p}.for.ukbb*.parquet", "{p}.ukbb*.parquet"),
                     "background": ("{p}.for.background*.parquet",
                                    "{p}.background*.parquet")},
    },
    "rcdc": {
        "label": "NIH Research, Condition and Disease Categories",
        "unit": "topic",
        "levels": ("L1",),
        "patterns": {"ukbb": ("{p}.rcdc.ukbb*.parquet",),
                     "background": ("{p}.rcdc.background*.parquet",)},
    },
}


def resolve_counts_dir(default) -> Path:
    """Use an explicitly supplied cache directory, otherwise the repository default."""
    return Path(os.environ.get("UKB_FOR_COUNTS_DIR", default)).expanduser()


def reference_window(counts_dir, *, first_year=2015):
    """Whole calendar years measured by the reference extract and requested for analysis."""
    from .shared_analysis_window import FIRST_FULL_YEAR, LAST_FULL_YEAR

    lo, hi = max(first_year, FIRST_FULL_YEAR), LAST_FULL_YEAR
    totals = Path(counts_dir) / "api_year_totals.for.csv"
    if totals.is_file():
        years = pd.read_csv(totals, usecols=["year"]).year.dropna()
        lo, hi = max(lo, int(years.min())), min(hi, int(years.max()))
    if lo > hi:
        raise ValueError(f"The selected dates contain no complete reference years from {first_year} onward.")
    return lo, hi


def citation_basis() -> str:
    """How 03 scores a UK Biobank paper's citations (A4 option A): `own` by default — the
    canonical record's own times_cited, the unit the field baselines count (one Dimensions
    record per version) — or `union` (UKB_CITATIONS=union), its work's distinct citing
    publications across versions (D60), the sensitivity."""
    from .shared_showcase import citation_basis as basis
    return basis(default="own")


def variant_dir(path) -> Path:
    """Where 03 writes: the headline (own citations) keeps its directories; the
    union-citation sensitivity writes beside them under `<name>_union_citations`, so the
    two runs can be compared and neither overwrites the other."""
    path = Path(path)
    return path if citation_basis() == "own" else path.with_name(f"{path.name}_union_citations")


def require_author_impact_window(table_dir, year_min=ANALYSIS_START_YEAR,
                                year_max=ANALYSIS_END_YEAR) -> None:
    """Reject retained author aggregates calculated for a different study cohort."""
    manifest_path = Path(table_dir) / "input_manifest_author_impact_notebook.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            "The retained author-impact tables have no analysis-window manifest. "
            "Rerun 03_academic_impact.ipynb (Part II) to rebuild them.")
    manifest = pd.read_csv(manifest_path)
    windows = manifest.loc[manifest["role"].eq("analysis window"), "value"].astype(str)
    expected = f"{year_min}-{year_max}"
    if windows.tolist() != [expected]:
        actual = ", ".join(windows) or "unknown"
        raise ValueError(
            f"Retained author-impact tables cover {actual}; {expected} is required. "
            "Rerun 03_academic_impact.ipynb (Part II) with the original citation cache.")


def unit_prefix(prefix: str, arm: str) -> str:
    """UK Biobank's arm in the unit of analysis lives in `<prefix>_<unit>.*` — `_papers`
    by default, `_preprints`, `_works` (and `_papers_unfiltered` / `_works_unfiltered` under
    UKB_PUBLICATION_FILTER=off) — written by data-creation stage 12 from the canonical
    records; the background (the whole database minus EVERY UK Biobank
    record) and the records unit read `<prefix>.*`. The unit files carry their own prefix
    so that no `<prefix>.*ukbb*` glob can ever pick them up beside the record level."""
    from .shared_showcase import unit_base
    base = unit_base()
    if arm != "ukbb" or base == "records":
        return prefix
    return f"{prefix}_{base}" + ("_own" if citation_basis() == "own" else "")


def arm_files(counts_dir, col_type: str, arm: str, prefix: str = "counts") -> List:
    """Partials for one arm: the first filename pattern that matches anything."""
    prefix = unit_prefix(prefix, arm)
    patterns = [p.format(p=prefix) for p in CATEGORY_SPECS[col_type]["patterns"][arm]]
    for pattern in patterns:
        hits = sorted(counts_dir.glob(pattern))
        if hits:
            return hits
    raise FileNotFoundError(
        f"Missing {col_type} {arm} {prefix} cache in {counts_dir} "
        f"(expected {', '.join(patterns)}). Restore the original counts cache or set "
        "UKB_FOR_COUNTS_DIR to it; Showcase+ alone lacks the whole-database reference."
        + (" The per-unit files are written by data-creation stage 11; set "
           "UKB_ANALYSIS_UNIT=records to read the record-level arm." if prefix != "counts" else ""))


def short(label: str, n: int = 42) -> str:
    """Truncate a long category name for an axis. RCDC spells some tags out in full
    ("Alzheimer's Disease including Alzheimer's Disease Related Dementias")."""
    label = str(label)
    return label if len(label) <= n else label[:n - 1].rstrip() + "…"


def pct(value, nd: int = 1) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.{nd}f}%"


# =============================================================================
# LOADING THE TWO ARMS
# =============================================================================
def load_arm(counts_dir, col_type, arm, level, year_min, year_max, verbose=True):
    """(counts, label-quality) for one arm. Blank-named categories are dropped here
    and reported back so the caller's guard can act on them.

    EVERY measure column the partials carry is summed, not a fixed pair, so the
    citation weights ride along without this function knowing their names — and a run
    whose partials predate --weights still works."""
    files = arm_files(counts_dir, col_type, arm)
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    raw = filter_analysis_window(raw)
    raw = raw[(raw.level == level) & raw.year.between(year_min, year_max)].copy()
    raw["code"] = raw.code.fillna("").str.strip()
    blank = raw.code == ""
    measures = [c for c in raw.columns if c.startswith("n_")]

    # min_count=1: a plain .sum() turns an all-NaN column into zeros, which would make
    # a measure this arm does not have look like a measure whose value is nothing.
    counts = (raw[~blank].groupby(["year", "code", "for_label"], as_index=False)
              [measures].sum(min_count=1))
    quality = pd.DataFrame({"tagged": raw.groupby("year").n_papers.sum(),
                            "blank": raw[blank].groupby("year").n_papers.sum()})
    quality = quality.fillna({"blank": 0.0})
    quality["blank_share"] = quality.blank / quality.tagged.where(quality.tagged > 0)
    if verbose:
        unit = CATEGORY_SPECS[col_type]["unit"]
        print(f"  {arm:<10s} {len(files)} partial(s), {len(counts):,} rows, "
              f"{counts.code.nunique():,} {unit}s, "
              f"blank labels {quality.blank.sum() / max(quality.tagged.sum(), 1):.1%}")
    return counts, quality


def load_side_table(counts_dir, col_type, arm, prefix, keys, year_min, year_max):
    """Sum one of the side tables (totals / coverage) over its shards."""
    raw = pd.concat([pd.read_parquet(f)
                     for f in arm_files(counts_dir, col_type, arm, prefix)],
                    ignore_index=True)
    raw = filter_analysis_window(raw)
    raw = raw[raw.year.between(year_min, year_max)]
    return raw.groupby(keys, as_index=False).sum(numeric_only=True)


# =============================================================================
# THE SAME WEIGHTS, ONE ROW PER PAPER
# =============================================================================
# Everything above is CELL-level: one row per (year, field), which is all a share or a
# ratio of means ever needs. The author-level notebook needs the same quantities one row
# per PAPER, because a paper is what an author has — and it must not compute them its own
# way, which is exactly what it used to do:
#
#   it read `times_cited` and `field_citation_ratio` off the frozen parquet (a different
#   snapshot from the one every other 03 number comes from), and it called a paper
#   top-decile when its FCR cleared `nanpercentile(FCR, 90)` POOLED OVER EVERY YEAR AND
#   FIELD AT ONCE. That cut-off is mostly an age variable: it made 30.8% of 2014's papers
#   top-decile and 5.4% of 2024's. It is the artefact D9/D10/D20 exist to prevent, and it
#   biased an entry-cohort figure towards whoever published earliest.
#
# So the definitions live here, next to the cell-level ones they have to match, and the
# arithmetic below is deliberately the same as the count job's per-record loop in
# data_analysis_03_academic_impact_dimensions_api.py (see `cmd_count`):
#
#   mncs    = times_cited / the facet's mean for this (year, field)
#   top10f  = 1.0 if times_cited >= the MEASURED cut-off for this (year, field)
#   top50f  = the same against that cell's measured median
#
# TWO THINGS THAT LOOK LIKE DETAILS AND ARE NOT
#
#   1. A paper carries several fields, and the count job scores it once PER FIELD with
#      weight 1/len(fields). Collapsed to one number per paper that is the MEAN over the
#      paper's fields — not the max, and not `any()`. `any()` would say a paper is
#      top-decile if it cleared the bar in any one of its fields, which inflates
#      multi-field papers against the cell-level figures the rest of 03 reports.
#   2. A cell whose cut-off was never MEASURED is NaN, never 0. The API measures a cell
#      only where UK Biobank has >= API_MIN_UKBB papers in it, so "not measured" and
#      "measured, did not clear it" are different facts and a zero would merge them.
#      mncs has no such hole: the facet's mean exists for every cell.
def unit_records(counts_dir: Path, records: list) -> list:
    """The cached per-paper records in the unit of analysis. Under papers (the default),
    preprints or works: only that unit's canonical records (`ukbb_<unit>_ids.txt`, by
    corpus id or the live id 07 remapped it to). Under UKB_CITATIONS=union each carries
    its WORK's distinct citing publications as `times_cited` where stage 11 pulled them
    (`work_times_cited.csv`, D60); by default (`own`, A4) it keeps its own count."""
    from .shared_showcase import unit_base
    base = unit_base()
    if base == "records":
        return records
    ids_path = counts_dir / f"ukbb_{base}_ids.txt"
    if not ids_path.is_file():
        raise FileNotFoundError(
            f"{ids_path} is missing: it is written by data-creation stage 12. Set "
            "UKB_ANALYSIS_UNIT=records to read the record-level arm.")
    canonical = {line.strip() for line in ids_path.read_text().splitlines() if line.strip()}
    remap = {}
    if (counts_dir / "id_remap.csv").is_file():
        r = pd.read_csv(counts_dir / "id_remap.csv", dtype=str)
        remap = dict(zip(r["live_id"], r["corpus_id"]))
    union = {}
    if citation_basis() == "union" and (counts_dir / "work_times_cited.csv").is_file():
        u = pd.read_csv(counts_dir / "work_times_cited.csv", dtype={"id": str})
        union = dict(zip(u["id"], u["times_cited_union"]))
    out = []
    for rec in records:
        corpus_id = remap.get(rec.get("id"), rec.get("id"))
        if corpus_id not in canonical:
            continue
        value = union.get(corpus_id)
        if value is not None and value == value:
            rec = {**rec, "times_cited": int(value)}
        out.append(rec)
    return out


def paper_impact(counts_dir, col_type: str = "for", *, level: str = "L4",
                 year_min: int, year_max: int, verbose: bool = True) -> pd.DataFrame:
    """One row per UK Biobank paper, carrying the 03 pathway's citation weights.

    API pathway only — it is the one that keeps a per-paper record cache. Reads three
    files, all written by data_analysis_03_academic_impact_dimensions_api.py:

        api_ukbb_records.json         the papers, with the citation snapshot on them
        api_whole.{col_type}.parquet  `mean_cit`, the reference mncs divides by
        field_thresholds.{col_type}.csv  the measured decile / median cut-offs

    Returns papers published in [year_min, year_max] that carry >= 1 code at `level`,
    with columns: id, year, type, times_cited, field_citation_ratio, recent_citations,
    codes, n_codes, n_mncs, n_top10f, n_top50f.

    Raises FileNotFoundError if any required cache is absent, rather than falling back
    to the parquet — a silent fallback is the whole defect this function replaces.
    """
    counts_dir = Path(counts_dir)
    year_min = max(year_min, ANALYSIS_START_YEAR)
    year_max = min(year_max, ANALYSIS_END_YEAR)
    recs_path = counts_dir / "api_ukbb_records.json"
    required = (recs_path, counts_dir / f"api_whole.{col_type}.parquet",
                counts_dir / f"field_thresholds.{col_type}.csv")
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing citation cache in {counts_dir}: {', '.join(missing)}. "
            "Restore the original API cache or set UKB_FOR_COUNTS_DIR to it; "
            "Showcase+ cannot replace its citation snapshot and field-year references.")

    cat_col = f"category_{'for_2020' if col_type == 'for' else col_type}"
    width = {"L2": 2, "L4": 4, "L1": None}.get(level)

    def codes_of(rec) -> list:
        """The codes at `level` on one record. Dimensions writes the category name as
        '4202 Epidemiology', so the code is the leading token — and a record may carry
        only its 2-digit division, which is not an L4 code."""
        out = set()
        for c in (rec.get(cat_col) or []):
            head = str(c.get("name", "")).split()
            if not head:
                continue
            if width is None:                      # flat vocabulary (RCDC): the whole name
                out.add(str(c.get("name", "")).strip())
            elif len(head[0]) == width and head[0].isdigit():
                out.add(head[0])
        return sorted(out)

    # -- the two reference tables, keyed the way the count job keys them --------------
    whole = pd.read_parquet(counts_dir / f"api_whole.{col_type}.parquet",
                            columns=["year", "level", "code", "mean_cit"])
    whole = filter_analysis_window(whole)
    mean_cit = (whole[whole.level == level]
                .set_index(["year", "code"])["mean_cit"].to_dict())

    thr = pd.read_csv(counts_dir / f"field_thresholds.{col_type}.csv", dtype={"code": str})
    thr = filter_analysis_window(thr)
    if "percentile" not in thr.columns:            # a file from before the percentiles mode
        thr["percentile"] = 10.0
    thr = thr[thr.level == level]
    cut = {p: (thr.loc[thr.percentile == p]
               .set_index(["year", "code"])["threshold"].to_dict())
           for p in (10.0, 50.0)}

    def _band(cit, year, codes, table):
        """Fractional share of this paper's MEASURED cells whose cut-off it clears."""
        hits = [1.0 if cit >= t else 0.0
                for t in (table.get((year, c)) for c in codes) if t is not None]
        return float(np.mean(hits)) if hits else np.nan

    rows = []
    records = unit_records(counts_dir, json.loads(recs_path.read_text()))
    eligible_records = filter_analysis_window(pd.DataFrame(records)).index
    for index in eligible_records:
        rec = records[index]
        year = rec.get("year")
        if not year or not (year_min <= year <= year_max):
            continue
        codes = codes_of(rec)
        if not codes:
            continue
        cit = rec.get("times_cited")
        cit = float(cit) if cit is not None else np.nan
        refs = [m for m in (mean_cit.get((year, c)) for c in codes) if m]
        rows.append({
            "id": rec["id"],
            "year": int(year),
            "type": rec.get("type") or "",
            "times_cited": cit,
            "field_citation_ratio": rec.get("field_citation_ratio"),
            "recent_citations": rec.get("recent_citations"),
            "codes": codes,
            "n_codes": len(codes),
            "n_mncs": float(np.mean([cit / m for m in refs])) if (refs and cit == cit)
                      else np.nan,
            "n_top10f": _band(cit, year, codes, cut[10.0]) if cit == cit else np.nan,
            "n_top50f": _band(cit, year, codes, cut[50.0]) if cit == cit else np.nan,
        })

    papers = pd.DataFrame(rows, columns=[
        "id", "year", "type", "times_cited", "field_citation_ratio", "recent_citations",
        "codes", "n_codes", "n_mncs", "n_top10f", "n_top50f",
    ])
    if verbose:
        unit = CATEGORY_SPECS[col_type]["unit"]
        print(f"  paper_impact  {len(papers):,} papers {year_min}-{year_max} carrying "
              f">=1 {level} {unit} ({papers.n_codes.mean():.2f} {unit}s/paper, "
              f"{papers.explode('codes').codes.nunique()} distinct)")
        for w in ("n_mncs", "n_top10f", "n_top50f"):
            missing_years = sorted(papers.loc[papers[w].isna(), "year"].unique())
            missing_note = f"; unmeasured records in years {missing_years}" if missing_years else ""
            print(f"    {w:<10s} measured for {papers[w].notna().mean():6.1%} of them{missing_note}")
    return papers


# =============================================================================
# CITATION WINDOWS — which years can carry a citation claim
# =============================================================================
# Paper counts are complete the moment a paper is indexed; citation numbers are not,
# and two different things go wrong at the recent end:
#
#   COVERAGE  the column is simply absent. Dimensions computes field_citation_ratio
#             only once a publication year has settled, so FCR is missing outright for
#             the newest years — not low, ABSENT.
#   ACCRUAL   the column is there but the papers have not been cited yet. A 2025 paper
#             averages ~2 citations against ~18 for 2015, so a citation-mass comparison
#             in the last year or two measures indexing lag, not impact.
#
#             WHICH WEIGHTS THIS REACHES is narrower than it looks, and YEAR_NORMALISED
#             is the list that decides: mncs, top10f and top50f are each scored against
#             a reference measured inside their OWN (year, field), so a young paper is
#             judged against a young year's bar and accrual cancels. Only n_cit is
#             exposed, and n_cit never becomes a ratio (see RCI_WEIGHTS) — as a share
#             or a mean its numerator and denominator are the same year's papers. That
#             is why the notebooks run with lag=0 and still reach the newest year.
#
# Coverage decides which years EXIST for a weight; `lag` then trims whatever is not in
# YEAR_NORMALISED. Both are read off the totals tables, so a fresher snapshot moves the
# windows by itself.
def citation_windows(totals: Dict[str, pd.DataFrame], weights: Sequence[str],
                     ukbb_year: int, year_max: int, cov_min: float, lag: int,
                     verbose: bool = True):
    """-> (cite_years, cite_win, cite_ok, coverage_frames)."""
    ukbb_year = max(ukbb_year, ANALYSIS_START_YEAR)
    year_max = min(year_max, ANALYSIS_END_YEAR)
    def coverage(weight):
        out = {}
        for arm, t in totals.items():
            t = t.set_index("year")
            out[arm] = t[f"{weight}_docs_total"] / t.n_papers.where(t.n_papers > 0)
        return pd.DataFrame(out)

    covs = {w: coverage(w) for w in weights}
    cite_years = {}
    for w in weights:
        cov = covs[w]
        ok = cov[(cov.ukbb >= cov_min) & (cov.background >= cov_min)].index
        ok = [int(y) for y in ok if ukbb_year <= y <= year_max]
        if w not in YEAR_NORMALISED and ok and lag:
            ok = [y for y in ok if y <= max(ok) - lag]
        cite_years[w] = ok

    common = (set.intersection(*[set(v) for v in cite_years.values()])
              if cite_years else set())
    cite_ok = bool(common)
    # Missing early percentile references must not silently move the study start.
    # Each metric still carries its own usable years and measured-paper denominator.
    cite_win = (ukbb_year, year_max)

    if verbose and weights:
        print(f"citation weight coverage (share of papers carrying a value):\n")
        for w in weights:
            cov = covs[w].reindex(range(ukbb_year, year_max + 1))
            lost = [str(y) for y in cov.index if y not in cite_years[w]]
            span = (f"{min(cite_years[w])}-{max(cite_years[w])}" if cite_years[w]
                    else "no usable year")
            print(f"  {w:8s} ukbb {cov.ukbb.min():.0%}-{cov.ukbb.max():.0%}   "
                  f"background {cov.background.min():.0%}-{cov.background.max():.0%}   "
                  f"usable {span}"
                  + (f"   dropped {', '.join(lost)}" if lost else ""))
        print(f"\nimpact study window {cite_win[0]}-{cite_win[1]}. "
              "Metrics use measured records only; unavailable reference years are listed above.")
        # The arms are measured to different depths — FCR especially — and that gap is
        # a property of the corpus, not of UK Biobank. It biases a SUM comparison (one
        # arm's total is more complete) but not a MEAN, which is why every impact
        # measure below is a mean over the papers that carried a value.
        print("\nmean coverage inside the impact window (ukbb vs background):")
        for w in weights:
            s = covs[w].loc[cite_win[0]:cite_win[1]].mean()
            flag = ("  <- arms differ by >10pp; read means, not sums"
                    if abs(s.ukbb - s.background) > 0.10 else "")
            print(f"  {w:8s} {s.ukbb:.0%} vs {s.background:.0%}{flag}")
    return cite_years, cite_win, cite_ok, covs


# =============================================================================
# THE BUILD — one call, everything the charts need
# =============================================================================
def build(counts_dir, col_type, *, level, rcdc_view="all", year_min, year_max,
          ukbb_year, top_n, weight, palette, blank_max=0.05, mask_bad_denom=True,
          skew_max_share=5.0, cite_headline="n_fcr", cite_min_docs=50,
          cite_cov_min=0.5, cite_lag=1, activity_base="global",
          universe_divisions=HEALTH_DIVISIONS, verbose=True) -> dict:
    """Load, guard and derive everything downstream of the count job.

    Returns a dict meant for `globals().update(...)`, containing:

      frames      ukbb, background, whole            per (year, code) counts
                  whole_ts, ukbb_ts, share_ts        year x top-category pivots
                  IMPACT                             per-category volume + impact
      vocabulary  TOP_CODES, TOP_LABELS, FIELD_COLORS, CODE_LABEL, label_of
      guards      GOOD_YEARS, BAD_YEARS, DENOM_OK, WHOLE_DB_OK, DENOM_NOTE, SKEWED
                  CITE_YEARS, CITE_WIN, CITE_OK
      measures    MEASURES, WEIGHTS_PRESENT, RCI_WEIGHTS, VALUE, ACTIVITY, OVERALL, MEAN
      labels      SYSTEM, UNIT, LEVEL, VIEW_NOTE, FILE_TAG
      helpers     share_at, pct, short, impact_table, rci_timeseries
    """
    year_min = max(year_min, ANALYSIS_START_YEAR)
    ukbb_year = max(ukbb_year, ANALYSIS_START_YEAR)
    year_max = min(year_max, ANALYSIS_END_YEAR)
    spec = CATEGORY_SPECS[col_type]
    unit = spec["unit"]
    value = weight
    if col_type == "rcdc" and rcdc_view == "disease":
        unit = "disease"

    if verbose:
        print(f"loading {col_type} partials from {raw_path(counts_dir)}")
    ukbb, q_ukbb = load_arm(counts_dir, col_type, "ukbb", level, year_min, year_max,
                            verbose)
    background, q_background = load_arm(counts_dir, col_type, "background", level,
                                        year_min, year_max, verbose)

    # A MEASURE COUNTS ONLY IF BOTH ARMS CARRY IT.
    # The whole-database frame is the two arms summed, and a sum treats a missing column
    # as zero — so a measure present in one arm and absent from the other comes out of
    # the concat looking like a real whole-database total when it is only that one arm's.
    # On the Dimensions API pathway this is the normal case rather than an edge case: the
    # API returns aggregates, so its background arm has no fractional column and no
    # citation weights at all, while the UK Biobank arm beside it (still counted off the
    # VM) has both. Dropping them here is what stops the analysis from quietly comparing
    # UK Biobank with itself.
    def _carries(frame, col):
        return col in frame.columns and frame[col].notna().any()

    all_measures = [c for c in ukbb.columns if c.startswith("n_")]
    measures = [c for c in all_measures if _carries(ukbb, c) and _carries(background, c)]
    one_armed = [c for c in all_measures if c not in measures]
    weights_present = [w for w in CITATION_WEIGHTS if w in measures]
    # The subset that may become an rci_/act_ ratio — see RCI_WEIGHTS above. The rest
    # stay available as shares and as descriptive means.
    rci_weights = [w for w in weights_present if w in RCI_WEIGHTS]

    # The notebook's CITE_HEADLINE is a REQUEST, not a fact: which weights exist depends
    # on how the counts were built, and the API pathway has no FCR at all. Honour it when
    # it is there, substitute the nearest field-normalised measure when it is not, and
    # hand the answer back so every chart downstream leads with the same one.
    if weights_present and cite_headline not in weights_present:
        substitute = next((w for w in ("n_mncs", "n_fcr", "n_cit", "n_top10f", "n_top10")
                           if w in weights_present), weights_present[0])
        if verbose:
            print(f"  !! CITE_HEADLINE={cite_headline} is not in these partials; "
                  f"leading with {substitute} instead\n     ({WEIGHT_NAMES.get(substitute, substitute)})")
        cite_headline = substitute

    # The classic activity index is defined on whole counts, so falling back to n_papers
    # is legitimate rather than a degradation — but it has to be said out loud.
    frac_ok = "n_frac" in measures
    frac_col = "n_frac" if frac_ok else "n_papers"
    # Every citation weight has an absolute and a fractional flavour; when there are no
    # fractional columns the impact measures use the absolute ones. They are means over
    # the same papers either way — whole counting just lets a multi-category paper into
    # each of its categories' means, which is the same convention the counts use.
    frac_sfx = "_frac" if frac_ok else ""
    if one_armed and verbose:
        print(f"  !! only one arm carries {', '.join(one_armed)} — dropped, because the "
              f"whole-database\n     total for a one-armed measure is just that arm "
              f"again. Everything below uses\n     {frac_col} where it would have used "
              f"n_frac.")
    if verbose:
        print(f"  measures: {', '.join(measures)}")
        print(f"  citation weights: {', '.join(weights_present) or 'none — re-run the '
              'count job with --weights cit,fcr,top10'}")
        _no_ratio = [w for w in weights_present if w not in rci_weights]
        if _no_ratio:
            print(f"  no relative ratio for {', '.join(_no_ratio)} — not normalised by "
                  f"publication year, and the two arms'\n     papers are not spread over "
                  f"the window alike. Shares and means only (see RCI_WEIGHTS).")

    # -- RCDC only: keep one slice of the mixed vocabulary --------------------------
    # Applied to BOTH arms, so numerator and denominator describe the same slice.
    view_note, file_tag = "", ""
    if col_type == "rcdc" and rcdc_view != "all":
        from utils.shared_rcdc import is_disease
        want = rcdc_view == "disease"
        before = ukbb.code.nunique()
        keep = lambda f: f[f.code.map(is_disease) == want]
        dropped = 1 - keep(ukbb)[value].sum() / ukbb[value].sum()
        ukbb, background = keep(ukbb), keep(background)
        view_note = f", {rcdc_view.replace('_', '-')} tags only"
        file_tag = f"_{rcdc_view}"
        if verbose:
            print(f"\nRCDC_VIEW={rcdc_view}: kept {ukbb.code.nunique():,} of {before:,}"
                  f" tags ({dropped:.0%} of UK Biobank's tag mass dropped — the "
                  f"cross-cutting tags are\n  the most-applied ones, which is exactly "
                  f"why they hide the disease signal). Stop list:\n"
                  f"  src/utils/shared_rcdc.py")

    # -- which years have a whole-database denominator worth dividing by ------------
    usable = q_background.blank_share.fillna(1.0) <= blank_max
    good_years = [y for y in range(year_min, year_max + 1) if bool(usable.get(y, False))]
    bad_years = [y for y in range(year_min, year_max + 1) if y not in good_years]
    denom_ok = not bad_years
    whole_db_ok = len(good_years) >= 3
    denom_note = "" if denom_ok else f"  —  denominator unusable in {len(bad_years)} year(s)"
    whole_db_msg = (f"no usable whole-database denominator for '{col_type}'\n"
                    "the background arm's labels are blank — see the check above")

    if not denom_ok and verbose:
        worst = q_background.blank_share.reindex(bad_years)
        print(f"\n!! BACKGROUND LABELS ARE BLANK IN {len(bad_years)} OF "
              f"{year_max - year_min + 1} YEARS ({bad_years[0]}-{bad_years[-1]})")
        print(f"   {worst.min():.0%}-{worst.max():.0%} of the background arm's tagged "
              f"papers come back with an empty\n   '{col_type}' name in those years, so "
              f"every share derived from them is meaningless.\n   The fix is upstream — "
              f"flat-category parsing in the count job, then a re-run of\n   the "
              f"background arm; the UK Biobank arm itself is unaffected.")
        print(f"   Those years are {'MASKED OUT' if mask_bad_denom else 'STILL PLOTTED'}"
              f" (MASK_BAD_DENOM={mask_bad_denom}).")
        print(f"   Usable years: {good_years if good_years else 'none'}\n")

    # -- drop tags the two snapshots disagree about ---------------------------------
    # A vocabulary revision between two snapshots leaves a tag with a real numerator
    # and a near-empty denominator. Inert when both arms come from one snapshot, which
    # is how the count job is meant to be run — kept as a tripwire.
    skewed = []
    if skew_max_share is not None:
        _u = ukbb.groupby("code")[value].sum()
        _w = pd.concat([ukbb, background]).groupby("code")[value].sum()
        share = (_u / _w * 100).dropna()
        skewed = sorted(share[share > skew_max_share].index)
        if skewed:
            if verbose:
                print(f"\n!! {len(skewed)} tag(s) where UK Biobank exceeds "
                      f"{skew_max_share}% of the whole database — the two snapshots use "
                      f"different vocabulary here,\n   so the denominator is missing, "
                      f"not small. Dropped (set SKEW_MAX_SHARE=None to keep them):")
                for t in skewed:
                    print(f"     {short(t, 66):66s} UKBB {int(_u[t]):>7,} / whole "
                          f"{int(_w[t]):>9,}  = {share[t]:5.1f}%")
            ukbb = ukbb[~ukbb.code.isin(skewed)]
            background = background[~background.code.isin(skewed)]

    # -- the whole database = both arms summed --------------------------------------
    whole = (pd.concat([ukbb, background])
             .groupby(["year", "code", "for_label"], as_index=False)[measures].sum())
    if mask_bad_denom:
        whole = whole[whole.year.isin(good_years)]
    # A dropped measure is blanked in the per-arm frames too, so a chart that reaches
    # past `measures` for it gets NaN rather than one arm's number.
    for _c in one_armed:
        for _f in (ukbb, background):
            if _c in _f.columns:
                _f[_c] = np.nan

    # code -> label for the WHOLE vocabulary. FOR codes are numeric ("3215"), so a
    # chart that falls back to the code prints a number at the reader; RCDC hides the
    # same bug because there the code IS the label.
    code_label = (pd.concat([ukbb, background]).drop_duplicates("code")
                  .set_index("code")["for_label"].to_dict())

    def label_of(code):
        return code_label.get(code) or code

    # UK Biobank's own top categories, ranked over the after-window where it has mass.
    # Ranked on the UK Biobank arm alone, so the masking above never touches this list.
    rank = (ukbb[ukbb.year >= ukbb_year].groupby(["code", "for_label"])[value].sum()
            .sort_values(ascending=False).head(top_n))
    top_codes = [c for c, _ in rank.index]
    top_labels = [l for _, l in rank.index]
    field_colors = dict(zip(top_labels, palette(top_n)))

    def _pivot(frame, val):
        return (frame[frame.code.isin(top_codes)]
                .pivot_table(index="year", columns="for_label", values=val,
                             aggfunc="sum")
                .reindex(columns=top_labels))

    whole_ts = _pivot(whole, value)
    ukbb_ts = _pivot(ukbb, value)
    share_ts = (ukbb_ts.reindex(whole_ts.index) / whole_ts * 100).clip(lower=0)

    # -- ACTIVITY INDEX — the scale-free companion to the share ---------------------
    # A raw share can only ever be tiny, so "0.5% of Obesity" reads as no impact when
    # it is 3x what a random slice of the database that size would produce:
    #
    #     AI = (UKBB's papers in X / all UKBB papers)
    #          / (the database's papers in X / all its papers)
    #
    # Computed on n_frac whatever WEIGHT says, because a ratio of shares is only
    # meaningful when both arms' papers carry the same total weight. What "all papers"
    # means is set by activity_base — see ACTIVITY_BASES at the top of this file, and
    # read it before quoting a number, because the three answer different questions.
    after_win = (ukbb_year, year_max)
    if activity_base not in ACTIVITY_BASES:
        raise ValueError(f"activity_base={activity_base!r}; choose from {ACTIVITY_BASES}")

    hierarchical = len(spec["levels"]) > 1
    parent_level = spec["levels"][0] if hierarchical and level != spec["levels"][0] else None
    if activity_base == "within_parent" and parent_level is None:
        raise ValueError(
            f"activity_base='within_parent' needs a hierarchy: '{col_type}' at level "
            f"'{level}' has no parent level to normalise within. Use 'global' or "
            f"'universe' (for RCDC, RCDC_VIEW already restricts the vocabulary).")

    # The parent level is loaded whenever one exists, not only when it is the chosen
    # base, so the report below can put the two side by side — the difference between
    # them is the substantive choice, and it should not be invisible.
    ukbb_p = whole_p = None
    if parent_level:
        _up, _ = load_arm(counts_dir, col_type, "ukbb", parent_level, year_min,
                          year_max, verbose=False)
        _bp, _ = load_arm(counts_dir, col_type, "background", parent_level, year_min,
                          year_max, verbose=False)
        ukbb_p = _up
        whole_p = (pd.concat([_up, _bp])
                   .groupby(["year", "code", "for_label"], as_index=False)
                   [[c for c in _up.columns if c.startswith("n_")]].sum())
        if mask_bad_denom:
            whole_p = whole_p[whole_p.year.isin(good_years)]

    def parent_of(code):
        """The 2-digit ANZSRC division a 4-digit field belongs to."""
        return str(code)[:2]

    def activity_index(win=None, base=None, col=None):
        """The activity index over `win`, measured against `base`."""
        win = win or after_win
        base = base or activity_base
        col = col or frac_col
        u = ukbb[ukbb.year.between(*win)].groupby("code")[col].sum()
        w = whole[whole.year.between(*win)].groupby("code")[col].sum()
        u = u.reindex(w.index).fillna(0.0)

        if base == "within_parent":
            up = ukbb_p[ukbb_p.year.between(*win)].groupby("code")[col].sum()
            wp = whole_p[whole_p.year.between(*win)].groupby("code")[col].sum()
            parents = [parent_of(c) for c in w.index]
            u_den = pd.Series(up.reindex(parents).to_numpy(), index=w.index)
            w_den = pd.Series(wp.reindex(parents).to_numpy(), index=w.index)
            ai = (u / u_den.where(u_den > 0)) / (w / w_den.where(w_den > 0))
        else:
            if base == "universe":
                if not hierarchical:
                    raise ValueError("activity_base='universe' needs the division codes "
                                     "of a hierarchy; use 'global' for a flat system")
                keep = [c for c in w.index if parent_of(c) in set(universe_divisions)]
                u, w = u[keep], w[keep]
            ai = (u / u.sum()) / (w / w.sum())
        return ai.replace([np.inf, -np.inf], np.nan)

    activity = activity_index()
    activity_global = activity_index(base="global")
    activity_within = activity_index(base="within_parent") if parent_level else None
    activity_label = {
        "global": "against all published research",
        "universe": f"against divisions {'/'.join(universe_divisions)}",
        "within_parent": f"within its own {parent_level} division",
    }[activity_base]

    if verbose and parent_level:
        # Print both, because a reader who has seen "51x" needs to know the same field
        # is 14x once the biomedical skew is divided out per field rather than globally.
        _rank = (ukbb[ukbb.year.between(*after_win)].groupby("code")[frac_col].sum()
                 .sort_values(ascending=False).head(top_n))
        print(f"\nactivity index, {after_win[0]}-{after_win[1]} — base={activity_base} "
              f"({activity_label}):")
        print(f"  {'field':38s} {'global':>8s} {'within ' + parent_level:>10s}")
        for c in _rank.index:
            print(f"  {short(code_label.get(c, c), 38):38s} "
                  f"{activity_global.get(c, np.nan):8.1f} "
                  f"{activity_within.get(c, np.nan):10.1f}")

    def share_at(label, year=year_max):
        """UK Biobank's share of one category in one year; NaN when that year is masked."""
        if year not in share_ts.index or label not in share_ts.columns:
            return float("nan")
        return float(share_ts.loc[year, label])

    # -- citation windows and the impact table --------------------------------------
    totals = {arm: load_side_table(counts_dir, col_type, arm, "totals", ["year"],
                                   year_min, year_max)
              for arm in ("ukbb", "background")} if weights_present else {}
    if weights_present:
        if verbose:
            print()
        cite_years, cite_win, cite_ok, _ = citation_windows(
            totals, weights_present, ukbb_year, year_max, cite_cov_min, cite_lag,
            verbose)
    else:
        cite_years, cite_win, cite_ok = {}, after_win, False

    def impact_table(win=None, min_docs=None):
        """Per-category volume and impact over `win`. Thin categories come back NaN.

        rci_<w>  RELATIVE CITATION IMPACT — the mean weight of UK Biobank's papers in
                 X over the mean weight of the whole database's papers in X. 1.0 =
                 cited exactly like everyone else's work in the same category. A mean
                 over the papers that carried a value, which is what makes it survive
                 the two arms being measured to different depths.
        act_<w>  CITATION ACTIVITY INDEX — the activity index with citation mass in
                 place of paper counts. Folds volume and impact together, so read it
                 beside activity_x, not instead of it.
        activity_x  the volume activity index RECOMPUTED on `win`, so the columns
                 describe the same years.
        """
        win = win or cite_win
        min_docs = cite_min_docs if min_docs is None else min_docs
        u = ukbb[ukbb.year.between(*win)].groupby("code")[measures].sum()
        w = whole[whole.year.between(*win)].groupby("code")[measures].sum()
        u = u.reindex(w.index).fillna(0.0)

        out = pd.DataFrame(index=w.index)
        out["ukbb_papers"] = u.n_papers
        # Same base as everywhere else, recomputed on the impact window so the volume
        # and impact columns describe the same years.
        out["activity_x"] = activity_index(win).reindex(w.index)
        for wt in rci_weights:
            key = wt[2:]
            u_docs, w_docs = u[f"{wt}_docs{frac_sfx}"], w[f"{wt}_docs{frac_sfx}"]
            u_mean = u[f"{wt}{frac_sfx}"] / u_docs.where(u_docs > 0)
            w_mean = w[f"{wt}{frac_sfx}"] / w_docs.where(w_docs > 0)
            out[f"rci_{key}"] = (u_mean / w_mean).where(u_docs >= min_docs)
            out[f"act_{key}"] = ((u[f"{wt}{frac_sfx}"] / u[f"{wt}{frac_sfx}"].sum())
                                 / (w[f"{wt}{frac_sfx}"] / w[f"{wt}{frac_sfx}"].sum()))
            out[f"docs_{key}"] = u_docs
        return out.replace([np.inf, -np.inf], np.nan)

    def rci_timeseries(weight, min_docs=20):
        """Per-year relative citation impact, category by category."""
        def piv(frame, col):
            return frame.pivot_table(index="year", columns="code", values=col,
                                     aggfunc="sum")
        u_w, u_d = piv(ukbb, f"{weight}{frac_sfx}"), piv(ukbb, f"{weight}_docs{frac_sfx}")
        w_w, w_d = piv(whole, f"{weight}{frac_sfx}"), piv(whole, f"{weight}_docs{frac_sfx}")
        u_w, u_d = u_w.reindex_like(w_w), u_d.reindex_like(w_d)
        ts = (u_w / u_d.where(u_d > 0)) / (w_w / w_d.where(w_d > 0))
        ts = ts.where(u_d >= min_docs).replace([np.inf, -np.inf], np.nan)
        return ts.loc[ts.index.isin(cite_years.get(weight, ts.index))]

    def share_timeseries(column, codes=None, denominator=None):
        """UK Biobank's share (%) of the whole database, per year, per category, for any
        measure column: n_papers, n_cit, n_top10, ...

        `denominator` names the whole-database column to divide by, defaulting to the
        same one. Passing a different one asks a different question:

            share_timeseries("n_top10")                      UK Biobank's share of the
                                                             field's TOP-DECILE papers
            share_timeseries("n_top10", denominator="n_papers")
                                                             UK Biobank's top-decile
                                                             papers as a share of ALL
                                                             the field's papers

        The second is a piece of the first's numerator measured against the whole field,
        which is what lets a chart decompose UK Biobank's footprint into the part that
        landed in the top decile and the part that did not.
        """
        codes = top_codes if codes is None else codes
        denominator = denominator or column
        def piv(frame, col):
            return (frame[frame.code.isin(codes)]
                    .pivot_table(index="year", columns="code", values=col,
                                 aggfunc="sum").reindex(columns=codes))
        u, w = piv(ukbb, column), piv(whole, denominator)
        return (u.reindex(w.index) / w.where(w > 0) * 100).clip(lower=0)

    impact = impact_table() if cite_ok else None
    overall, mean = {}, {}
    if cite_ok:
        _u = ukbb[ukbb.year.between(*cite_win)]
        _w = whole[whole.year.between(*cite_win)]
        for wt in rci_weights:
            overall[wt[2:]] = ((_u[f"{wt}{frac_sfx}"].sum() / _u[f"{wt}_docs{frac_sfx}"].sum())
                               / (_w[f"{wt}{frac_sfx}"].sum() / _w[f"{wt}_docs{frac_sfx}"].sum()))
        # The descriptive means for every weight, ratio or not: a chart that wants to
        # SHOW raw citations per paper still needs them, it just must not divide them.
        for wt in weights_present:
            mean[wt] = (_u[f"{wt}{frac_sfx}"].sum() / _u[f"{wt}_docs{frac_sfx}"].sum(),
                        _w[f"{wt}{frac_sfx}"].sum() / _w[f"{wt}_docs{frac_sfx}"].sum())

    return dict(
        ukbb=ukbb, background=background, whole=whole,
        whole_ts=whole_ts, ukbb_ts=ukbb_ts, share_ts=share_ts,
        q_ukbb=q_ukbb, q_background=q_background,
        TOP_CODES=top_codes, TOP_LABELS=top_labels, FIELD_COLORS=field_colors,
        CODE_LABEL=code_label, label_of=label_of,
        GOOD_YEARS=good_years, BAD_YEARS=bad_years, DENOM_OK=denom_ok,
        WHOLE_DB_OK=whole_db_ok, DENOM_NOTE=denom_note, WHOLE_DB_MSG=whole_db_msg,
        SKEWED=skewed,
        MEASURES=measures, WEIGHTS_PRESENT=weights_present, WEIGHT_NAMES=WEIGHT_NAMES,
        # The weights that carry an rci_/act_ column, and the pooled (ukbb, whole) means
        # of every weight whether it does or not.
        RCI_WEIGHTS=rci_weights, MEAN=mean,
        VALUE=value, ACTIVITY=activity, AFTER_WIN=after_win,
        FRAC_OK=frac_ok, FRAC_COL=frac_col, FRAC_SFX=frac_sfx,
        CITE_HEADLINE=cite_headline,
        # Which top-decile column this run actually has, if any: n_top10f measured per
        # field, n_top10 measured against the whole corpus, n_top10p the API proxy.
        TOP10_COL=next((w for w in TOP_DECILE_WEIGHTS if w in weights_present), None),
        # Its coarser sibling: at or above the field-year median. None on the VM path.
        TOP50_COL=next((w for w in TOP_HALF_WEIGHTS if w in weights_present), None),
        ACTIVITY_GLOBAL=activity_global, ACTIVITY_WITHIN=activity_within,
        ACTIVITY_BASE=activity_base, ACTIVITY_LABEL=activity_label,
        PARENT_LEVEL=parent_level, activity_index=activity_index,
        ukbb_parent=ukbb_p, whole_parent=whole_p,
        CITE_YEARS=cite_years, CITE_WIN=cite_win, CITE_OK=cite_ok,
        IMPACT=impact, OVERALL=overall,
        SYSTEM=spec["label"], UNIT=unit, LEVEL=level,
        VIEW_NOTE=view_note, FILE_TAG=file_tag,
        share_at=share_at, pct=pct, short=short,
        impact_table=impact_table, rci_timeseries=rci_timeseries,
        share_timeseries=share_timeseries,
    )


def denominator_flagger(style, whole_db_ok, message):
    """A `flag_denominator(target)` bound to one run's guards — stamps a figure or
    axes that has no whole-database series left to draw."""
    def flag_denominator(target):
        if whole_db_ok:
            return
        kwargs = dict(ha="center", va="center", fontsize=style["label_fs"],
                      color=style["colors"][0],
                      bbox=dict(boxstyle="round", fc="white", ec=style["colors"][0]))
        if hasattr(target, "transAxes"):
            target.text(0.5, 0.5, message, transform=target.transAxes, **kwargs)
        else:
            target.text(0.5, 0.5, message, **kwargs)
    return flag_denominator
