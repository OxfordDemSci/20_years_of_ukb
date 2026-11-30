"""Stage 10 — collect everything before linking anything (U1–U3).

WHY
---
The corpus has two upstream routes: the UK Biobank showcase list matched to Dimensions
(00) and a Dimensions API search tagged by three LLMs (03 → 04). They used to be combined
outside the repo, on Dimensions id only, with no record of which route found what. This
stage does it in the repo, in the order the authors set (requirement R2: merge first):

    U1  union the two id lists; every row says who found it (`source__*`); nothing dropped
    U3  fetch every record's full publication fields from Dimensions, dated by the run
    U2  follow version links, OUTWARD (a preprint's `resulting_publication_doi` that is not
        in the union is fetched) and INWARD (a preprint whose resulting DOI is a union
        record's DOI is fetched), repeated for chains; such records are marked
        `source__version_link` = "outward" / "inward" and join their work in stage 11
    then the showcase list's pub_ids are attached to the records on PMID, then DOI — the
    order 00 matches in — so no keyed call is needed for them, and showcase rows that join
    nothing are written aside with a reason (F4)

The product is the publication parquet stage 01 takes as `--publications`: the 72
publication columns the corpus has always had, plus the `source__*` columns, which the
endpoint pipeline carries through untouched.

U3 runs before U2 because U2 needs the fetched `resulting_publication_doi`.
"""

from __future__ import annotations

import csv
import html
import io
import json
import re
from typing import Iterable, Mapping, Protocol, Sequence

from pathlib import Path

import pandas as pd

from utils.data_creation_version_linking import norm_doi, norm_pmid

#: The publication columns of the corpus, in its order — stage 01's input shape. A test
#: checks this against the archived corpus.
PUBLICATION_FIELDS = (
    "abstract", "acknowledgements", "altmetric", "altmetric_id", "arxiv_id", "authors",
    "authors_count", "book_doi", "book_series_title", "book_title", "category_bra",
    "category_for", "category_for_2020", "category_hra", "category_hrcs_hc",
    "category_hrcs_rac", "category_icrp_cso", "category_icrp_ct", "category_rcdc",
    "category_sdg", "category_uoa", "clinical_trial_ids", "concepts", "concepts_relevant",
    "concepts_scores", "date", "date_inserted", "date_online", "date_print",
    "dimensions_url", "document_type", "doi", "editors", "field_citation_ratio",
    "funder_countries", "funders", "funding_section", "id", "isbn", "issn", "issue",
    "journal", "journal_lists", "journal_title_raw", "linkout", "mesh_terms", "open_access",
    "pages", "pmcid", "pmid", "proceedings_title", "publisher", "recent_citations",
    "reference_ids", "referenced_pubs", "relative_citation_ratio", "research_org_cities",
    "research_org_countries", "research_org_names", "research_org_state_codes",
    "research_org_types", "research_orgs", "researchers", "resulting_publication_doi",
    "source_title", "subtitles", "supporting_grant_ids", "times_cited", "title", "type",
    "volume", "year",
)
INT_FIELDS = frozenset({"authors_count", "recent_citations", "times_cited", "year"})
FLOAT_FIELDS = frozenset({"altmetric", "altmetric_id", "field_citation_ratio",
                          "relative_citation_ratio"})

SOURCE_COLUMNS = ("source__showcase", "source__showcase_pub_ids", "source__search_llm",
                  "source__llm_votes", "source__version_link", "source__version_round")
#: The search route's accept rule: all three models say TRUE (consensus.py's only split).
ACCEPT_VOTES = 3
SHOWCASE_URL = "https://biobank.ndph.ox.ac.uk/ukb/scdown.cgi?fmt=txt&id=19"
_ID = re.compile(r"pub\.\d+")


# =============================================================================
# U1 — THE UNION
# =============================================================================
def read_showcase_ids(path) -> pd.DataFrame:
    """00's main output: `id,title`, one row per matched Dimensions record."""
    frame = pd.read_csv(path, dtype=str)
    if "id" not in frame:
        raise KeyError(f"{path}: no id column")
    frame["id"] = frame["id"].str.strip()
    bad = ~frame["id"].fillna("").str.fullmatch(_ID)
    if bad.any():
        raise ValueError(f"{path}: {int(bad.sum())} ids are not Dimensions publication ids")
    return frame.drop_duplicates("id")


def read_llm_labels(paths) -> pd.DataFrame:
    """04's combined labels: one row per search candidate with its TRUE-vote count. `paths`
    is one file or several (one per search, e.g. 2013–2025 and 2026), read in the order
    given. An id labelled in more than one file keeps the LAST file's label (a later search
    re-labels it); how many did is in `frame.attrs["relabelled"]`."""
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    parts = []
    for order, path in enumerate(paths):
        frame = pd.read_csv(path, usecols=["id", "year", "n_true_votes"], dtype={"id": str})
        if frame["id"].duplicated().any():
            raise ValueError(f"{path}: duplicate candidate ids")
        parts.append(frame.assign(_order=order))
    frame = pd.concat(parts, ignore_index=True)
    relabelled = int(frame["id"].duplicated().sum())
    frame = (frame.sort_values("_order", kind="stable").drop_duplicates("id", keep="last")
             .drop(columns="_order").reset_index(drop=True))
    frame.attrs["relabelled"] = relabelled
    return frame


def union_sources(showcase: pd.DataFrame, labels: pd.DataFrame,
                  accept_votes: int = ACCEPT_VOTES) -> pd.DataFrame:
    """One row per id found by either route, with who found it. `source__llm_votes` is the
    TRUE-vote count of ANY id that was a search candidate — including showcase papers the
    models rejected, which is validation evidence, not a reason to drop them."""
    votes = labels.set_index("id")["n_true_votes"]
    accepted = set(labels.loc[labels["n_true_votes"] >= accept_votes, "id"])
    on_showcase = set(showcase["id"])
    ids = sorted(on_showcase | accepted)
    return pd.DataFrame({
        "id": ids,
        "source__showcase": [i in on_showcase for i in ids],
        "source__search_llm": [i in accepted for i in ids],
        "source__llm_votes": pd.array([votes.get(i) for i in ids], dtype="Int64"),
        "source__version_link": "",
        "source__version_round": pd.array([0] * len(ids), dtype="Int64"),
    })


# =============================================================================
# U3 — FULL RECORDS
# =============================================================================
def compact(value):
    """The corpus's encoding of a nested value: compact JSON (D2), as the pipeline writes."""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value


def records_frame(records: Iterable[Mapping], fields: Sequence[str] = PUBLICATION_FIELDS) -> pd.DataFrame:
    """API records -> a frame with the corpus's publication columns and types."""
    records = list(records)
    data = {}
    for name in fields:
        values = [compact(r.get(name)) for r in records]
        if name in INT_FIELDS:
            data[name] = pd.array([None if v is None or v == "" else int(float(v)) for v in values],
                                  dtype="Int64")
        elif name in FLOAT_FIELDS:
            data[name] = pd.array([None if v is None or v == "" else float(v) for v in values],
                                  dtype="Float64")
        else:
            data[name] = pd.array([None if v is None else str(v) for v in values], dtype="object")
    return pd.DataFrame(data, columns=list(fields))


class PublicationSource(Protocol):
    def by_ids(self, ids: Sequence[str]) -> list[dict]: ...
    def by_field(self, field: str, values: Sequence[str]) -> list[dict]: ...
    def filterable(self, field: str) -> bool: ...
    def missing_fields(self) -> list[str]: ...


class ApiPublications:
    """Full publication records from the Dimensions DSL, through the client that retries
    transient 400s, re-authenticates on 401 and paces itself
    (`data_analysis_03_academic_impact_dimensions_api.Dimensions`)."""

    def __init__(self, api, fields: Sequence[str] = PUBLICATION_FIELDS, id_batch: int = 400,
                 value_batch: int = 200, verbose: bool = True) -> None:
        self.api = api
        self.id_batch = id_batch
        self.value_batch = value_batch
        self.verbose = verbose
        self._describe = None
        self.fields = [f for f in fields if f in self._available()] or list(fields)

    def _meta(self) -> dict:
        if self._describe is None:
            response = self.api.query("describe source publications")
            meta = response.get("fields") or {}
            if isinstance(meta, list):
                meta = {m.get("name"): m for m in meta if isinstance(m, dict) and m.get("name")}
            self._describe = meta
        return self._describe

    def _available(self) -> set:
        meta = self._meta()
        return {name for name, d in meta.items()
                if not (isinstance(d, dict) and (d.get("deprecated") or d.get("is_deprecated")))}

    def missing_fields(self) -> list[str]:
        return [f for f in PUBLICATION_FIELDS if f not in self._available()]

    def filterable(self, field: str) -> bool:
        details = self._meta().get(field)
        return isinstance(details, dict) and bool(details.get("is_filter"))

    def _search(self, field: str, values: Sequence[str], page: int) -> list[dict]:
        quoted = ",".join(json.dumps(v) for v in values)
        returned = "+".join(self.fields)
        out, skip = [], 0
        while True:
            response = self.api.query(
                f"search publications where {field} in [{quoted}] "
                f"return publications[{returned}] limit {page} skip {skip}")
            warnings = response.get("_warnings") or response.get("warnings") or []
            if warnings and page > 1:
                return self._search(field, values, max(1, page // 2))
            got = response.get("publications") or []
            out.extend(got)
            total = (response.get("_stats") or {}).get("total_count")
            skip += page
            if len(got) < page or (total is not None and skip >= total):
                return out

    def by_ids(self, ids: Sequence[str]) -> list[dict]:
        ids = sorted(set(ids))
        out = []
        for start in range(0, len(ids), self.id_batch):
            chunk = ids[start:start + self.id_batch]
            out.extend(self._search("id", chunk, page=len(chunk)))
            if self.verbose:
                print(f"  fetched {min(start + self.id_batch, len(ids)):,}/{len(ids):,} ids, "
                      f"{len(out):,} records", flush=True)
        return out

    def by_field(self, field: str, values: Sequence[str]) -> list[dict]:
        values = sorted(set(v for v in values if v))
        out = []
        for start in range(0, len(values), self.value_batch):
            out.extend(self._search(field, values[start:start + self.value_batch], page=1000))
        return out


class ArchivePublications:
    """The offline stand-in: records read from a corpus parquet already on disk (the
    archived corpus). Same interface, no network. Ids it does not hold are 'unresolved'."""

    def __init__(self, path) -> None:
        import pyarrow.parquet as pq

        names = pq.read_schema(path).names
        self.columns = [c for c in PUBLICATION_FIELDS if c in names]
        frame = pd.read_parquet(path, columns=self.columns)
        self.frame = frame.set_index("id", drop=False)
        self._doi = frame["doi"].map(norm_doi) if "doi" in frame else pd.Series(dtype=object)
        self._rdoi = (frame["resulting_publication_doi"].map(norm_doi)
                      if "resulting_publication_doi" in frame else pd.Series(dtype=object))

    def missing_fields(self) -> list[str]:
        return [f for f in PUBLICATION_FIELDS if f not in self.columns]

    def filterable(self, field: str) -> bool:
        return field in self.columns

    def _records(self, mask) -> list[dict]:
        rows = self.frame.loc[mask.to_numpy()] if hasattr(mask, "to_numpy") else self.frame.loc[mask]
        return [{k: (None if (isinstance(v, float) and v != v) else v) for k, v in r.items()}
                for r in rows.to_dict("records")]

    def by_ids(self, ids: Sequence[str]) -> list[dict]:
        return self._records(self.frame.index.isin(set(ids)))

    def by_field(self, field: str, values: Sequence[str]) -> list[dict]:
        wanted = {norm_doi(v) for v in values} - {None}
        column = {"doi": self._doi, "resulting_publication_doi": self._rdoi}[field]
        return self._records(column.isin(wanted))


# =============================================================================
# U2 — VERSION LINKS, OUTWARD AND INWARD
# =============================================================================
def collect(union: pd.DataFrame, source: PublicationSource, labels: pd.DataFrame | None = None,
            *, inward: bool = True, max_rounds: int = 3, log=print) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fetch the union's records, then follow version links until nothing new appears.

    Returns (publications, unresolved, report): the publication frame with the source
    columns, the union ids Dimensions did not return (with a reason), and counts.
    """
    report: dict = {"union ids": len(union)}
    missing = source.missing_fields()
    if missing:
        report["fields the source does not offer (left empty)"] = missing
        log(f"  ! fields not offered, left empty: {', '.join(missing)}")
    records = {r["id"]: r for r in source.by_ids(list(union["id"])) if r.get("id")}
    unresolved = pd.DataFrame({"id": sorted(set(union["id"]) - set(records)),
                               "reason": "not returned by Dimensions for this id (retracted, "
                                         "merged or re-identified since the id list was made)"})
    report["union ids fetched"] = len(records)
    report["union ids unresolved"] = len(unresolved)
    log(f"U3 fetched {len(records):,} of {len(union):,} union ids; {len(unresolved):,} unresolved")

    inward_ok = inward and source.filterable("resulting_publication_doi")
    if inward and not inward_ok:
        report["inward version links"] = ("unavailable: resulting_publication_doi is not a "
                                          "filter field of the publications source")
        log("  ! inward links unavailable: resulting_publication_doi is not filterable")
    link_kind: dict[str, tuple[str, int]] = {}
    frontier = set(records)
    for rnd in range(1, max_rounds + 1):
        known = {norm_doi(r.get("doi")) for r in records.values()} - {None}
        out_want = sorted({norm_doi(records[i].get("resulting_publication_doi")) for i in frontier
                           if records[i].get("type") == "preprint"} - {None} - known)
        found: dict[str, str] = {}
        wanted = set(out_want)
        for r in source.by_field("doi", out_want) if out_want else []:
            if r.get("id") and r["id"] not in records and norm_doi(r.get("doi")) in wanted:
                found.setdefault(r["id"], "outward")
                records[r["id"]] = r
        if inward_ok:
            dois = sorted({norm_doi(records[i].get("doi")) for i in frontier} - {None})
            targets = set(dois)
            for r in source.by_field("resulting_publication_doi", dois) if dois else []:
                if (r.get("id") and r["id"] not in records
                        and norm_doi(r.get("resulting_publication_doi")) in targets):
                    found.setdefault(r["id"], "inward")
                    records[r["id"]] = r
        for rid, kind in found.items():
            link_kind[rid] = (kind, rnd)
        report[f"round {rnd} outward"] = sum(k == "outward" for k in found.values())
        report[f"round {rnd} inward"] = sum(k == "inward" for k in found.values())
        log(f"U2 round {rnd}: {report[f'round {rnd} outward']:,} outward, "
            f"{report[f'round {rnd} inward']:,} inward")
        if not found:
            break
        frontier = set(found)
    else:
        report["stopped at max rounds"] = max_rounds

    pubs = records_frame(records.values()).sort_values("id").reset_index(drop=True)
    base = union.set_index("id")
    votes = labels.set_index("id")["n_true_votes"] if labels is not None else pd.Series(dtype="Int64")
    in_union = pubs["id"].isin(base.index)
    pubs["source__showcase"] = pubs["id"].isin(set(base.index[base["source__showcase"]]))
    pubs["source__showcase_pub_ids"] = ""
    pubs["source__search_llm"] = pubs["id"].isin(set(base.index[base["source__search_llm"]]))
    pubs["source__llm_votes"] = pd.array([None if pd.isna(v) else int(v)
                                          for v in pubs["id"].map(votes)], dtype="Int64")
    pubs["source__version_link"] = [link_kind.get(i, ("", 0))[0] for i in pubs["id"]]
    pubs["source__version_round"] = pd.array([link_kind.get(i, ("", 0))[1] for i in pubs["id"]],
                                             dtype="Int64")
    report["records"] = len(pubs)
    report["records from the union"] = int(in_union.sum())
    report["records added by version links"] = int((~in_union).sum())
    return pubs, unresolved, report


def to_arrow(pubs: pd.DataFrame):
    """The publication frame as an Arrow table with the corpus's types spelled out, so a
    field the API leaves empty for every record is still a string column, not `null`."""
    import pyarrow as pa

    def kind(name):
        if name in INT_FIELDS or name in {"source__llm_votes", "source__version_round"}:
            return pa.int64()
        if name in FLOAT_FIELDS:
            return pa.float64()
        if name in {"source__showcase", "source__search_llm"}:
            return pa.bool_()
        return pa.string()

    # Numbers go to the plain numpy types the corpus has always had (float64 with NaN;
    # int64 when nothing is missing): pandas records the frame's dtypes in the file, so a
    # nullable Float64/Int64 here would come back as pd.NA in stage 01's corpus and in
    # every reader after it, where `x != x` and `bool(x)` raise on NA.
    pubs = pubs.copy()
    for name in pubs.columns:
        if name in FLOAT_FIELDS:
            pubs[name] = pubs[name].to_numpy(dtype="float64", na_value=float("nan"))
        elif name in INT_FIELDS and not pubs[name].isna().any():
            pubs[name] = pubs[name].to_numpy(dtype="int64")
    schema = pa.schema([pa.field(c, kind(c)) for c in pubs.columns])
    return pa.Table.from_pandas(pubs, schema=schema, preserve_index=False)


def write_publications(pubs: pd.DataFrame, path) -> None:
    import pyarrow.parquet as pq

    pq.write_table(to_arrow(pubs), path, compression="zstd")


# =============================================================================
# SHOWCASE pub_ids
# =============================================================================
def _clean_title(value) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", value or ""))).strip()


def parse_showcase_list(text: str) -> pd.DataFrame:
    """The public showcase TSV, EVERY row kept (repeats included): pub_id, PMID, DOI,
    title, year — the same normalisation 00 applies."""
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    required = {"pub_id", "pubmed_id", "doi", "title"}
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise RuntimeError(f"showcase list is missing columns: {sorted(missing)}")
    rows = [{"pub_id": (r.get("pub_id") or "").strip(),
             "pmid": norm_pmid(r.get("pubmed_id")) or "",
             "doi": norm_doi(r.get("doi")) or "",
             "title": _clean_title(r.get("title")),
             "year_pub": (r.get("year_pub") or "").strip()} for r in reader]
    return pd.DataFrame(rows, columns=["pub_id", "pmid", "doi", "title", "year_pub"])


def attach_showcase_pub_ids(pubs: pd.DataFrame, showcase: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """Each record's showcase pub_ids (JSON list, "" when none), matched PMID first, then
    DOI; a DOI that two records share gives the row to both. Rows matching nothing are
    returned with a reason."""
    by_pmid: dict[str, list] = {}
    by_doi: dict[str, list] = {}
    for rid, pmid, doi in zip(pubs["id"], pubs["pmid"].map(norm_pmid), pubs["doi"].map(norm_doi)):
        if pmid:
            by_pmid.setdefault(pmid, []).append(rid)
        if doi:
            by_doi.setdefault(doi, []).append(rid)
    pub_ids: dict[str, list] = {}
    unmatched = []
    for row in showcase.itertuples(index=False):
        hits = by_pmid.get(row.pmid, []) if row.pmid else []
        if not hits and row.doi:
            hits = by_doi.get(row.doi, [])
        if not hits:
            unmatched.append({**row._asdict(),
                              "reason": "no corpus record with this PMID or DOI (not matched by 00, "
                                        "or listed after the 00 pull)"})
            continue
        for rid in hits:
            if row.pub_id and row.pub_id not in pub_ids.setdefault(rid, []):
                pub_ids[rid].append(row.pub_id)
    column = [json.dumps(sorted(pub_ids[i], key=lambda x: (len(x), x)), separators=(",", ":"))
              if pub_ids.get(i) else "" for i in pubs["id"]]
    return column, pd.DataFrame(unmatched, columns=[*showcase.columns, "reason"])
