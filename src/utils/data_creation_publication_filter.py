"""Stage 12 — which works are publications (D61), written as `pub__*` columns.

WHY
---
The authors count peer-reviewed works only: conference abstracts, retracted articles and
correction notices are not publications (D61, 2026-11-29). The decision is made AFTER
version linking (stage 11), on works, for two reasons:

- an abstract or a preprint linked to its paper belongs to the paper's work; the work
  counts, and keeps every version's links and citations (D60). Only works with no published
  research version are excluded;
- a retracted paper takes its whole work out — its preprint and abstracts with it — instead
  of leaving them behind as a work of their own.

NOTHING IS DROPPED from the corpus: the parquet stays the full, un-deduplicated union of
stage 10. This stage adds four columns, and `shared_showcase.apply_unit` applies them when
an analysis reads the corpus. Changing a rule, or refreshing the Retraction Watch file,
re-runs this stage only.

    pub__record_class   every row: preprint | retracted | retraction_notice |
                        correction_notice | conference_abstract | correspondence |
                        non_research | research
    pub__record_reason  every row: why (the rule and its evidence)
    pub__exclusion      canonical rows: "" (a publication) | preprint_only | retracted |
                        retraction_notice | correction_notice | conference_abstract |
                        correspondence | non_research;
                        "" on other rows
    pub__is_publication every row: True only on the canonical row of a publication

THE WORK RULE, in order, on the work's canonical record and its versions:
    canonical is a preprint                      -> preprint_only (the `preprints` unit)
    any non-preprint version is retracted        -> retracted (the whole work)
    canonical is a retraction notice             -> retraction_notice
    canonical is a correction notice             -> correction_notice
    canonical is a conference abstract           -> conference_abstract
    canonical is non-research (hand override)    -> non_research
    (correspondence is labelled in pub__record_class but stays a publication)
    otherwise                                    -> a publication

RECORD CLASSES are set per record (`data_creation_publication_types.record_class`), then two
stage-12 steps refine them (added 2026-11-30, after the paper-pair review):
- `follow_up_items`: a non-preprint record Dimensions types LETTER_TO_EDITOR or leaves
  untyped, whose title equals that of an earlier research or review article in the same
  journal and in ANOTHER work, is correspondence — a letter, reply or notice printed under
  the paper's title (review pairs 8, 19, 24, 35). A label only: it is counted;
- `apply_overrides`: a reviewed `P.PUBLICATION_OVERRIDES` row (id, record_class, reason)
  replaces the class — for items no rule can see (news columns), or to rescue a record a
  rule misfiles.
A withdrawn PREPRINT does not retract its paper. Stage 11 ranks research versions above
abstracts as the canonical record, so a work whose canonical record is an abstract has no
research version; `check_consistency` fails if one does (stage 11 ran with older rules).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from utils import data_creation_publication_types as T
from utils.data_creation_version_linking import norm_doi, norm_pmid, server_name

PUB_COLUMNS = ("pub__record_class", "pub__record_reason", "pub__exclusion", "pub__is_publication")
#: Corpus columns this stage reads.
READ_COLUMNS = ("id", "type", "document_type", "doi", "pmid", "title", "issue", "source_title",
                "year", "date", "work__id", "work__is_canonical", "work__version_role",
                "work__times_cited_union")
PREPRINT_ONLY = "preprint_only"
EXCLUSIONS = (PREPRINT_ONLY, T.RETRACTED, *T.NOT_PUBLICATION)
#: Document types a follow-up item can carry (None = untyped).
FOLLOW_UP_TYPES = ("LETTER_TO_EDITOR",)
#: Document types of the paper it follows.
FOLLOWED_TYPES = ("RESEARCH_ARTICLE", "REVIEW_ARTICLE")


def classify_records(frame: pd.DataFrame, rw: T.RetractionWatch | None) -> pd.DataFrame:
    """`frame` holds the READ_COLUMNS publication fields (issue optional). Returns
    pub__record_class and pub__record_reason aligned to it."""
    classes, reasons = [], []
    issue = frame["issue"] if "issue" in frame else pd.Series(None, index=frame.index)
    for typ, doc, doi, pmid, title, iss, source in zip(
            frame["type"], frame["document_type"], frame["doi"], frame["pmid"], frame["title"],
            issue, frame["source_title"]):
        cls, why = T.record_class(type=typ, document_type=doc, doi_n=norm_doi(doi),
                                  pmid_n=norm_pmid(pmid), title=title, issue=iss,
                                  venue=server_name(source), rw=rw)
        classes.append(cls)
        reasons.append(why)
    return pd.DataFrame({"pub__record_class": classes, "pub__record_reason": reasons}, index=frame.index)


def follow_up_items(frame: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    """Reclassify as correspondence each research-class, non-preprint record typed
    LETTER_TO_EDITOR or untyped whose normalised title and journal equal those of a
    RESEARCH_ARTICLE/REVIEW_ARTICLE record in another work dated no later. Returns a copy of
    `records` (pub__record_class, pub__record_reason)."""
    from utils.data_creation_version_linking import norm_title

    out = records.copy()
    doc = frame["document_type"]
    title = frame["title"].map(norm_title)
    venue = frame["source_title"].map(server_name).str.lower()
    date = pd.to_datetime(frame["date"], errors="coerce") if "date" in frame else pd.Series(pd.NaT, index=frame.index)
    work = frame["work__id"].astype(str)
    usable = title.str.len().gt(0) & venue.str.len().gt(0)
    papers = usable & doc.isin(FOLLOWED_TYPES) & frame["type"].ne("preprint")
    followers = (usable & (doc.isin(FOLLOW_UP_TYPES) | doc.isna()) & frame["type"].ne("preprint")
                 & records["pub__record_class"].eq(T.RESEARCH))
    earliest: dict = {}
    for key, d, w, rid in zip(zip(title[papers], venue[papers]), date[papers], work[papers], frame.loc[papers, "id"]):
        earliest.setdefault(key, []).append((d, w, rid))
    for idx in frame.index[followers]:
        for d, w, rid in earliest.get((title.at[idx], venue.at[idx]), []):
            if w != work.at[idx] and (pd.isna(d) or pd.isna(date.at[idx]) or d <= date.at[idx]):
                out.at[idx, "pub__record_class"] = T.CORRESPONDENCE
                out.at[idx, "pub__record_reason"] = f"repeats the title of {rid} in the same journal"
                break
    return out


def read_overrides(path) -> pd.DataFrame | None:
    """The reviewed overrides (id, record_class, reason), or None when there is no file."""
    path = Path(path)
    if not path.is_file():
        return None
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"id", "record_class", "reason"} - set(table.columns)
    if missing:
        raise KeyError(f"{path.name} needs columns {sorted(missing)}")
    bad = sorted(set(table["record_class"]) - set(T.RECORD_CLASSES))
    if bad:
        raise ValueError(f"{path.name}: unknown record_class {bad}; use one of {T.RECORD_CLASSES}")
    if table["id"].duplicated().any():
        raise ValueError(f"{path.name}: duplicate ids {sorted(table.loc[table['id'].duplicated(), 'id'])[:5]}")
    return table


def apply_overrides(frame: pd.DataFrame, records: pd.DataFrame, overrides: pd.DataFrame | None):
    """(records with the override classes, ids in the file but not in the corpus)."""
    out = records.copy()
    if overrides is None or overrides.empty:
        return out, []
    position = {rid: idx for idx, rid in zip(frame.index, frame["id"])}
    unknown = []
    for rid, cls, why in overrides[["id", "record_class", "reason"]].itertuples(index=False):
        idx = position.get(rid)
        if idx is None:
            unknown.append(rid)
            continue
        out.at[idx, "pub__record_class"] = cls
        out.at[idx, "pub__record_reason"] = f"override: {why}" if why else "override"
    return out, unknown


def decide_works(frame: pd.DataFrame, classes: pd.Series) -> pd.DataFrame:
    """pub__exclusion and pub__is_publication for every row, from the work__ columns and
    each record's class. Non-canonical rows get "" / False."""
    work = frame["work__id"].astype(str)
    canonical = frame["work__is_canonical"].fillna(False).astype(bool)
    retracted_works = set(work[classes.eq(T.RETRACTED) & classes.ne(T.PREPRINT)
                               & frame["type"].ne("preprint")])
    exclusion = pd.Series("", index=frame.index, dtype=object)
    for idx in frame.index[canonical]:
        cls = classes.at[idx]
        if cls == T.PREPRINT or frame.at[idx, "work__version_role"] == "preprint":
            exclusion.at[idx] = PREPRINT_ONLY
        elif work.at[idx] in retracted_works:
            exclusion.at[idx] = T.RETRACTED
        elif cls in T.NOT_PUBLICATION:
            exclusion.at[idx] = cls
    return pd.DataFrame({"pub__exclusion": exclusion,
                         "pub__is_publication": canonical & exclusion.eq("")}, index=frame.index)


def check_consistency(frame: pd.DataFrame, classes: pd.Series) -> list:
    """Works whose canonical record is an abstract or a preprint although a research
    version exists: stage 11 chose the canonical record with different rules. Returns the
    offending work ids (empty = consistent)."""
    work = frame["work__id"].astype(str)
    canonical = frame["work__is_canonical"].fillna(False).astype(bool)
    has_research = set(work[classes.eq(T.RESEARCH)])
    weak = canonical & classes.isin([T.ABSTRACT, T.PREPRINT])
    return sorted(set(work[weak]) & has_research)


def mixed_works(frame: pd.DataFrame, classes: pd.Series) -> list:
    """Works whose canonical record is a notice or non-research item while
    another version is research — stage 11 does not rank those classes, so the work would be
    excluded with its paper inside. Returns the work ids (reported; empty expected)."""
    work = frame["work__id"].astype(str)
    canonical = frame["work__is_canonical"].fillna(False).astype(bool)
    has_research = set(work[classes.eq(T.RESEARCH)])
    weak = canonical & classes.isin([c for c in T.NOT_PUBLICATION if c != T.ABSTRACT])
    return sorted(set(work[weak]) & has_research)


# =============================================================================
# REPORT
# =============================================================================
def report(frame: pd.DataFrame, pub: pd.DataFrame, rw: T.RetractionWatch | None,
           window=None) -> pd.DataFrame:
    """Counts per record class and per exclusion, for all years and (reporting only) for
    the analyses' window (default `shared_analysis_window`); nothing is cut by year."""
    if window is None:
        from utils.shared_analysis_window import ANALYSIS_END_YEAR, ANALYSIS_START_YEAR
        window = (ANALYSIS_START_YEAR, ANALYSIS_END_YEAR)
    rows = [{"metric": "records", "value": len(frame)}]
    for cls, n in pub["pub__record_class"].value_counts().items():
        rows.append({"metric": f"records of class {cls}", "value": int(n)})
    canonical = frame["work__is_canonical"].fillna(False).astype(bool)
    rows.append({"metric": "works", "value": int(canonical.sum())})
    for exc, n in pub.loc[canonical, "pub__exclusion"].replace("", "publication").value_counts().items():
        rows.append({"metric": f"works: {exc}", "value": int(n)})
    if "year" in frame:
        lo, hi = window
        inside = canonical & pd.to_numeric(frame["year"], errors="coerce").between(lo, hi)
        rows.append({"metric": f"works {lo}-{hi}", "value": int(inside.sum())})
        for exc, n in pub.loc[inside, "pub__exclusion"].replace("", "publication").value_counts().items():
            rows.append({"metric": f"works {lo}-{hi}: {exc}", "value": int(n)})
    rows.append({"metric": "Retraction Watch entries read", "value": rw.rows if rw else 0})
    return pd.DataFrame(rows)


def exclusions_table(frame: pd.DataFrame, pub: pd.DataFrame) -> pd.DataFrame:
    """Every excluded work but the preprint-only ones, for a hand check: the canonical row,
    why, and what its versions are."""
    canonical = frame["work__is_canonical"].fillna(False).astype(bool)
    excluded = canonical & pub["pub__exclusion"].ne("") & pub["pub__exclusion"].ne(PREPRINT_ONLY)
    by_work = pd.DataFrame({"work__id": frame["work__id"], "id": frame["id"],
                            "cls": pub["pub__record_class"], "why": pub["pub__record_reason"]})
    versions = by_work.groupby("work__id").apply(
        lambda g: "; ".join(f"{i} {c}" + (f" ({w})" if w else "") for i, c, w in zip(g["id"], g["cls"], g["why"])),
        include_groups=False)
    out = frame.loc[excluded, ["id", "work__id", "year", "type", "document_type", "doi", "title"]].copy()
    out.insert(2, "exclusion", pub.loc[excluded, "pub__exclusion"])
    out["versions"] = out["work__id"].map(versions)
    return out.sort_values(["exclusion", "year", "id"])


# =============================================================================
# 03's UK BIOBANK ARM PER UNIT (moved here from stage 11: the paper set is known only now)
# =============================================================================
def units(frame: pd.DataFrame, pub: pd.DataFrame) -> dict[str, list[str]]:
    """Canonical ids per unit: papers (publications), preprints (preprint-only works),
    works (both), and the unfiltered D60 sets for the `UKB_PUBLICATION_FILTER=off`
    sensitivity."""
    canonical = frame["work__is_canonical"].fillna(False).astype(bool)
    preprint_only = canonical & frame["work__version_role"].eq("preprint")
    papers = canonical & pub["pub__is_publication"]
    return {
        "papers": list(frame.loc[papers, "id"]),
        "preprints": list(frame.loc[preprint_only, "id"]),
        "works": list(frame.loc[papers | preprint_only, "id"]),
        "papers_unfiltered": list(frame.loc[canonical & ~preprint_only, "id"]),
        "works_unfiltered": list(frame.loc[canonical, "id"]),
    }


def unit_counts(units: dict[str, list[str]], union: dict, out: Path, log=print) -> list[str]:
    """UK Biobank's 03 arm in each unit of analysis (`units`: unit -> canonical ids):
    ukbb_<unit>_ids.txt and counts_<unit>/totals_<unit>.<category>.ukbb.parquet for every
    category 07 counted, plus work_times_cited.csv — each canonical record scored on its
    work's distinct citing publications where they were pulled (else its own times_cited).
    The same tables scored on each canonical record's OWN times_cited go to
    counts_<unit>_own / totals_<unit>_own (A4 option A, 03's headline; the union files are
    its sensitivity — `UKB_CITATIONS` picks). The record-level files are untouched: the
    background is the whole database minus EVERY UK Biobank record."""
    from utils import shared_paths as P

    records_path = out / "api_ukbb_records.json"
    written = []
    out.mkdir(parents=True, exist_ok=True)
    every = sorted({i for ids in units.values() for i in ids})
    pd.DataFrame({"id": every, "times_cited_union": [union.get(i) for i in every]}) \
        .astype({"times_cited_union": "Int64"}).to_csv(out / "work_times_cited.csv", index=False)
    written.append("work_times_cited.csv")
    for unit, ids in units.items():
        (out / f"ukbb_{unit}_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        written.append(f"ukbb_{unit}_ids.txt")
    if not records_path.is_file():
        log(f"  no {P.raw_path(records_path)}: per-unit counts not built")
        return written
    from utils import data_analysis_03_academic_impact_dimensions_api as API

    remap = {}
    if (out / "id_remap.csv").is_file():
        r = pd.read_csv(out / "id_remap.csv", dtype=str)
        remap = dict(zip(r["corpus_id"], r["live_id"]))
    to_corpus = {live: corpus for corpus, live in remap.items()}
    cached = json.loads(records_path.read_text())
    codes = API.load_codes(P.ROOT / API.DEFAULT_CODES_CSV)
    for unit, ids in units.items():
        keep = set(ids)
        own = [r for r in cached if to_corpus.get(r.get("id"), r.get("id")) in keep]
        combined = []
        for r in own:
            value = union.get(to_corpus.get(r.get("id"), r.get("id")))
            combined.append({**r, "times_cited": int(value)} if value is not None and value == value else r)
        for name, records in ((unit, combined), (f"{unit}_own", own)):
            for path in sorted(out.glob("counts.*.ukbb.parquet")):
                category = path.name.split(".")[1]
                counts, totals = API.ukbb_counts(records, out, codes, category,
                                                 API.ANALYSIS_START_YEAR, API.DEFAULT_YEAR_MAX)
                counts.to_parquet(out / f"counts_{name}.{category}.ukbb.parquet", index=False)
                totals.to_parquet(out / f"totals_{name}.{category}.ukbb.parquet", index=False)
                written += [f"counts_{name}.{category}.ukbb.parquet", f"totals_{name}.{category}.ukbb.parquet"]
        log(f"  UK Biobank arm, {unit}: {len(own):,} canonical records (work-union and own citations)")
    return written


@dataclass
class Provenance:
    retraction_watch: str
    retraction_watch_sha256: str
    retraction_watch_rows: int


def file_sha256(path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
