"""Loader for the UK Biobank all-endpoints-wide publication corpus.

This replaces the old `data/df_dimensions.xlsx`. Two differences matter to every
downstream notebook, and both are handled here rather than in each notebook:

1. NESTED COLUMNS ARE **JSON**, NOT PYTHON REPRs.
   The xlsx export wrote Python reprs, so the notebooks parsed them with
   `ast.literal_eval`. The parquet export writes JSON, which uses `null` / `true` /
   `false` — tokens `ast.literal_eval` rejects. Because the notebooks' parsers
   swallow exceptions and return `[]`, an unported notebook does not crash: it
   silently drops most of its data (e.g. every author whose affiliation has a
   `"state": null`). `parse_listcol` / `parse_dictcol` below try JSON first and fall
   back to `ast.literal_eval`, so they read both the parquet and any legacy pickle.

2. `research_org_country_names` NO LONGER EXISTS.
   It is now `research_org_countries`, a list of `{"id": "GB", "name": "United
   Kingdom"}` dicts rather than a list of bare name strings. `load_showcase()`
   rebuilds the old column from the new one so the paper-level geography code keeps
   working unchanged.

Typical use:

    from utils.shared_showcase import load_showcase
    from utils.shared_analysis_window import filter_analysis_window
    df = filter_analysis_window(load_showcase(
        columns=["id", "date", "year", "times_cited", "authors"], parse=["authors"]))

This loader preserves the raw source for provenance and collection workflows. Analyses
must apply the shared date cutoff before computing results or training models.
"""

from __future__ import annotations

import ast
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional, Sequence

import pandas as pd

from utils import shared_paths as P

# Columns whose values are JSON blobs in the parquet. Anything listed in `parse=`
# must appear here (or be a real column of the file) or the load raises.
NESTED_COLUMNS = {
    "authors", "researchers", "research_orgs", "research_org_countries",
    "research_org_names", "research_org_cities", "research_org_types",
    "research_org_state_codes", "funders", "funder_countries", "concepts",
    "concepts_scores", "concepts_relevant", "mesh_terms", "clinical_trial_ids",
    "reference_ids", "referenced_pubs", "journal_lists", "open_access",
    "supporting_grant_ids", "editors", "journal",
} | {c for c in (
    "category_for", "category_for_2020", "category_rcdc", "category_hrcs_hc",
    "category_hrcs_rac", "category_bra", "category_hra", "category_icrp_cso",
    "category_icrp_ct", "category_sdg", "category_uoa",
)}


def parse_listcol(x):
    """Stringified list -> Python list. Already-a-list is kept; NaN/garbage -> [].

    Tries JSON first (the parquet's format), then Python-literal (legacy pickles).
    Never raises.
    """
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return []
        try:
            v = json.loads(s)
        except Exception:
            try:
                v = ast.literal_eval(s)
            except Exception:
                return []
        return v if isinstance(v, list) else []
    return []


def parse_dictcol(x):
    """Stringified single dict -> Python dict; NaN/garbage -> {}. Never raises."""
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return {}
        try:
            v = json.loads(s)
        except Exception:
            try:
                v = ast.literal_eval(s)
            except Exception:
                return {}
        return v if isinstance(v, dict) else {}
    return {}


def item_names(cell) -> list:
    """Names from a list cell: handles list-of-dicts ({'name': ...}) and list-of-str."""
    out = []
    for el in parse_listcol(cell):
        if isinstance(el, dict):
            nm = el.get("name")
            if nm:
                out.append(nm)
        elif isinstance(el, str) and el.strip():
            out.append(el.strip())
    return out


def count_items(series, dedup_within_row=True, top=None):
    """Frequency of items across a list-valued column, counting each item at most
    once per row (dedup_within_row=True) so the number is 'documents containing X'."""
    c = Counter()
    for cell in series:
        items = item_names(cell)
        if dedup_within_row:
            items = set(items)
        c.update(items)
    # Alphabetical insertion order plus a stable value sort gives tied counts a
    # deterministic order instead of inheriting Python's process-randomised set order.
    s = pd.Series(dict(sorted(c.items())), dtype="int64").sort_values(
        ascending=False, kind="stable"
    )
    return s.head(top) if top else s


def count_items_frac(series):
    """FRACTIONAL frequency: each row spreads a total weight of 1 equally across its unique
    items, so a trial listing many diseases does not dominate a trial listing one. The
    column sum then equals the number of rows carrying >=1 item (a paper/trial count)."""
    w = defaultdict(float)
    for cell in series:
        items = set(item_names(cell))
        if not items:
            continue
        f = 1.0 / len(items)
        for it in items:
            w[it] += f
    return pd.Series(dict(sorted(w.items())), dtype="float64").sort_values(
        ascending=False, kind="stable"
    )


def load_showcase(columns: Optional[Sequence[str]] = None,
                  parse: Iterable[str] = (),
                  path: Path = P.SHOWCASE_PLUS,
                  cache: Optional[Path] = None,
                  unit: Optional[str] = None) -> pd.DataFrame:
    """Read the showcase-plus parquet.

    columns : subset to read (None = all). `research_org_country_names` may be
              requested; it is synthesised from `research_org_countries`.
    parse   : nested columns to convert from JSON strings to Python objects.
    cache   : optional .pkl holding the already-parsed frame. It is reused only when
              newer than the parquet, so editing the source invalidates it.
    unit    : None (default) returns every row as stored — what data creation and
              provenance checks need. An analysis passes its unit of analysis
              (`analysis_unit()`): the columns that unit needs are added to `columns`
              and the frame is reduced by `apply_unit` after parsing.
    """
    path = Path(path)
    parse = list(parse)

    if not path.exists():
        raise FileNotFoundError(f"showcase-plus parquet not found: {P.raw_path(path)}")
    if unit is not None and columns is not None:
        columns = unit_columns(columns, unit, path)

    if cache is not None:
        cache = Path(cache)
        if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
            df = pd.read_pickle(cache)
            return apply_unit(df, unit) if unit is not None else df

    # The legacy name is an alias, not a column of the file.
    want_country_names = columns is not None and "research_org_country_names" in columns
    read_cols = None
    if columns is not None:
        read_cols = [c for c in columns if c != "research_org_country_names"]
        if want_country_names and "research_org_countries" not in read_cols:
            read_cols.append("research_org_countries")

    df = pd.read_parquet(path, columns=read_cols)

    if (want_country_names or columns is None) and "research_org_countries" in df.columns:
        df["research_org_country_names"] = df["research_org_countries"].apply(item_names)

    for c in parse:
        if c not in df.columns:
            raise KeyError(f"cannot parse {c!r}: not a column of {path.name}. "
                           f"Available: {sorted(df.columns)[:12]}...")
        df[c] = df[c].apply(parse_listcol)

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache)
    return apply_unit(df, unit) if unit is not None else df


def endpoint_records(prefix: str,
                     fields: Optional[Sequence[str]] = None,
                     path=None) -> pd.DataFrame:
    """One row per distinct linked ENDPOINT record, out of the corpus's `<prefix>__*` block.

    The wide export stores each endpoint as a parallel block on the publication row:
    `<prefix>__id` is a JSON array of the endpoint ids linked to that publication, and every
    other `<prefix>__<field>` is an array of the same length whose k-th element belongs to the
    k-th id. List-valued fields are stored DOUBLE-encoded — the element is itself a JSON
    string — so they are parsed twice on the way out.

    One endpoint record can hang off many publications (a patent citing forty papers appears
    on forty rows), so records are de-duplicated on their own id, **first occurrence winning**.
    An array whose length does not match the id array is treated as absent rather than being
    positionally guessed at.

    `prefix` is one of `patents`, `clinical_trials`, `policy_documents`, `grants`, `datasets`,
    `source_titles`. `fields` defaults to every `<prefix>__*` column that is an endpoint FIELD;
    pass a subset to read less.

    The three LINKAGE columns the wide export adds — `__linked_ids`, `__n_links`,
    `__n_records` — are excluded from that default, because they describe the publication row's
    relationship to the endpoint and mean nothing on a per-record frame: `linked_ids` merely
    repeats `id`, and the two counts are publication-level scalars that this function's
    length check correctly reads as absent. Ask for them by name if you want them.

    WHY THIS EXISTS. These records come from the SAME extraction as the publication records
    (one run of the endpoint pipeline), so reading them here keeps artefact metadata and
    publication metadata on one index date. A separate artefact pull is a second retrieval and
    will drift — for patents it already had, by 254 records and 24 legal statuses (D43).
    """
    import pyarrow.parquet as pq

    path = path or P.SHOWCASE_PLUS
    available = [c for c in pq.read_schema(path).names if c.startswith(f"{prefix}__")]
    if not available:
        raise KeyError(
            f"{P.raw_path(path)} carries no `{prefix}__*` columns. This is the NARROW "
            f"export; endpoint records exist only in the all-endpoints-wide one."
        )
    LINK_META = {f"{prefix}__linked_ids", f"{prefix}__n_links", f"{prefix}__n_records"}
    if fields is None:
        columns = [c for c in available if c not in LINK_META]
    else:
        columns = [f"{prefix}__{f}" for f in fields]
        missing = [c for c in columns if c not in available]
        if missing:
            raise KeyError(f"{prefix}: no such endpoint column(s): {missing}")

    id_col = f"{prefix}__id"
    if id_col not in columns:
        columns = [id_col] + columns

    frame = pd.read_parquet(path, columns=columns)
    out: dict[str, dict] = {}
    for row in frame.itertuples(index=False):
        values = dict(zip(columns, row))
        ids = parse_listcol(values[id_col])
        if not ids:
            continue
        parsed = {c: parse_listcol(values[c]) for c in columns}
        for k, record_id in enumerate(ids):
            if record_id in out:
                continue
            record = {}
            for column in columns:
                block = parsed.get(column)
                cell = block[k] if isinstance(block, list) and len(block) == len(ids) else None
                # Nested fields arrive as a JSON string inside the array. A field can be
                # list-valued (`assignee_countries`) or DICT-valued (`publisher_org`), and
                # `parse_listcol` returns [] for an object — which silently emptied every
                # `policy_documents__publisher_org*` column until 2026-09-22. Branch on the
                # opening brace so each shape is parsed by the reader that handles it.
                if isinstance(cell, str) and cell.lstrip()[:1] in "[{":
                    cell = (parse_listcol(cell) if cell.lstrip()[0] == "["
                            else parse_dictcol(cell))
                record[column[len(prefix) + 2:]] = cell
            out[record_id] = record
    return pd.DataFrame.from_dict(out, orient="index").reset_index(drop=True)


def write_corpus_columns(values: dict, path=None, *, drop: Sequence[str] = (),
                         check=None) -> None:
    """Replace (or add) whole columns of the corpus parquet, atomically, in place.

    `drop` names columns removed first (stage 11 rewrites its own `work__*` block whole, so
    a column it no longer produces does not linger). `check`, if given, is called with the
    table as WRITTEN — re-read from the temporary file — and may raise to abort; the corpus
    is then left exactly as it was.

    `values` maps a column name to a sequence ALIGNED TO THE FILE'S ROW ORDER — read `id`
    with `pd.read_parquet(path, columns=["id", ...])` first, which preserves that order,
    and build each new column against it. An existing column keeps its Arrow type (the
    new values are cast to it); a new one takes the type its values infer to.

    This is how the data-creation stages put what they fetch INTO the corpus — trial MeSH
    columns into the `clinical_trials__` block, refreshed citation counts into the
    publication columns — so that every analysis input stays on one file and one loader
    (D44) rather than drifting into side CSVs. The write goes to a temporary file beside
    the corpus and replaces it with `os.replace` only after the row count and the id
    column have been checked against the original, so a failure leaves the corpus as it
    was.
    """
    import os

    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path or P.SHOWCASE_PLUS)
    table = pq.read_table(path)
    ids = table.column("id")
    if "id" in drop:
        raise ValueError("the id column is the join key and is never dropped")
    table = table.drop_columns([c for c in drop if c in table.column_names])
    for name, column in values.items():
        column = list(column)
        if len(column) != table.num_rows:
            raise ValueError(f"{name}: {len(column):,} values for {table.num_rows:,} rows")
        if name == "id":
            raise ValueError("the id column is the join key and is never rewritten")
        if name in table.column_names:
            index = table.column_names.index(name)
            array = pa.array(column, from_pandas=True).cast(table.schema.field(index).type)
            table = table.set_column(index, name, array)
        else:
            table = table.append_column(name, pa.array(column, from_pandas=True))

    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    pq.write_table(table, temporary, compression="zstd")
    written = pq.read_table(temporary, columns=["id"])
    if written.num_rows != ids.length() or not written.column("id").equals(ids):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"rewrite of {P.raw_path(path)} changed its rows; left unchanged")
    if check is not None:
        try:
            check(pq.read_table(temporary))
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)



# =============================================================================
# THE UNIT OF ANALYSIS — papers by default (D60, amended 2026-11-25)
# =============================================================================
# The corpus keeps every version of a work as its own row: a preprint, its journal
# article, a conference abstract, a second Dimensions record under one DOI (stage 10
# collects them all; stage 11 links them, `work__*`). A WORK is read as one row — its
# canonical record — carrying the union of every version's endpoint links (the whole
# `<endpoint>__*` block is rebuilt for the union, so date filters still find each link's
# event date) and the work's distinct citing publications as `times_cited` where stage 11
# pulled them; every other field is the canonical record's own.
#
#   papers                the default: works that have a published (non-preprint)
#                         version, at the paper level — a paper carries its preprints'
#                         links and citations. Works that are only a preprint are NOT here
#   preprints             the separate pipeline: works that are only a preprint (no
#                         published version found), one row each
#   works                 papers + preprints, every work once
#   records               every record a source route found (showcase or search) — the old
#                         corpus definition, kept as a sensitivity; records added only as
#                         version links are excluded. On a corpus without `source__`
#                         columns (built before stage 10) that is every row
#   papers_first_version  papers dated by their earliest version (often the preprint)
#
# Set it per process with UKB_ANALYSIS_UNIT, or per call with `unit=`. On a corpus that has
# no `work__` columns, every unit but records raises rather than quietly counting records.
#
# PUBLICATIONS ONLY (D61, 2026-11-29). A paper is a work that is a PUBLICATION: stage 12
# marks it `pub__is_publication` — not an abstract-only work, not retracted, not a
# correction or retraction notice (`utils.data_creation_publication_filter`). So `papers`
# (and `papers_first_version`) keep the publications, and `works` = publications +
# preprint-only works. The corpus itself keeps every record; the filter is applied here, at
# read time. UKB_PUBLICATION_FILTER=off is the sensitivity: the D60 definition (every work
# with a non-preprint version), files named `<unit>_unfiltered`. With the filter on, a
# corpus without `pub__` columns raises: run data-creation stage 12.
ANALYSIS_UNITS = ("papers", "preprints", "works", "records", "papers_first_version")
DEFAULT_ANALYSIS_UNIT = "papers"
#: The units that keep only works with a published version.
PAPER_UNITS = ("papers", "papers_first_version")
UNIT_ENV = "UKB_ANALYSIS_UNIT"
PUBLICATION_FILTER_ENV = "UKB_PUBLICATION_FILTER"
#: Which citation count a paper carries (A4): `union`, its work's distinct citing
#: publications across versions (D60), or `own`, the canonical record's own times_cited.
CITATIONS_ENV = "UKB_CITATIONS"
CITATION_BASES = ("own", "union")
LINK_ENDPOINTS = ("clinical_trials", "patents", "policy_documents", "grants", "datasets")
_LINK_META = ("linked_ids", "n_links", "n_records")


def analysis_unit(unit: Optional[str] = None) -> str:
    """The unit in force: the argument, else UKB_ANALYSIS_UNIT, else papers."""
    import os

    chosen = unit or os.environ.get(UNIT_ENV) or DEFAULT_ANALYSIS_UNIT
    if chosen not in ANALYSIS_UNITS:
        raise ValueError(f"unknown analysis unit {chosen!r}; one of {', '.join(ANALYSIS_UNITS)}")
    return chosen


def publication_filter() -> bool:
    """Whether papers are restricted to publications (D61): on unless
    UKB_PUBLICATION_FILTER is off / 0 / false / no."""
    import os

    return os.environ.get(PUBLICATION_FILTER_ENV, "on").strip().lower() not in {"off", "0", "false", "no"}


def citation_basis(default: str = "union") -> str:
    """`own` or `union`, from UKB_CITATIONS, else `default`. Corpus reads default to the
    work union (D60); 03's field comparison defaults to `own` (A4 option A), because the
    field baselines it divides by count one Dimensions record per version."""
    import os

    value = os.environ.get(CITATIONS_ENV, "").strip().lower() or default
    if value not in CITATION_BASES:
        raise ValueError(f"{CITATIONS_ENV}={value!r}: expected one of {CITATION_BASES}")
    return value


def _filtered_works(frame: pd.DataFrame, unit: str) -> pd.Series:
    """Of canonical rows, which the unit keeps (papers / papers_first_version / works /
    preprints), as a boolean Series aligned to `frame`."""
    preprint_only = frame["work__version_role"].eq("preprint")
    if unit == "preprints":
        return preprint_only
    if publication_filter():
        if "pub__is_publication" not in frame:
            raise KeyError(
                "the corpus has no pub__ columns, so publications cannot be told from "
                "conference abstracts, retracted works and correction notices (D61): run "
                f"data-creation stage 12, or set {PUBLICATION_FILTER_ENV}=off for the "
                "unfiltered sensitivity")
        papers = frame["pub__is_publication"].fillna(False).astype(bool)
    else:
        papers = ~preprint_only
    return papers | preprint_only if unit == "works" else papers


def unit_columns(columns: Sequence[str], unit: Optional[str] = None, path=None) -> list:
    """`columns` plus what `apply_unit` needs for `unit`, limited to columns the file has."""
    import pyarrow.parquet as pq

    unit = analysis_unit(unit)
    names = set(pq.read_schema(path or P.SHOWCASE_PLUS).names)
    extra = []
    if unit == "records":
        extra += ["source__showcase", "source__search_llm"]
    else:
        extra += ["work__id", "work__is_canonical", "work__version_role"]
        if unit != "preprints" and publication_filter():
            extra.append("pub__is_publication")
        if unit == "papers_first_version":
            extra.append("work__first_version_date")
        if "times_cited" in columns:
            extra.append("work__times_cited_union")
        for e in LINK_ENDPOINTS:
            if any(str(c).startswith(f"{e}__") for c in columns):
                extra.append(f"work__{e}__linked_ids")
                if f"{e}__id" not in columns:
                    extra.append(f"{e}__id")
    out = list(dict.fromkeys([*columns, *[c for c in extra if c in names]]))
    return out


def _as_list(cell) -> list:
    return cell if isinstance(cell, list) else parse_listcol(cell)


def _rebuild_block(frame: pd.DataFrame, canonical, endpoint: str) -> None:
    """On canonical rows, replace `<endpoint>__*` with the block for the work's union of
    links: every per-record field is looked up by entity id across ALL rows (versions)."""
    union_col = f"work__{endpoint}__linked_ids"
    id_col = f"{endpoint}__id"
    block = [c for c in frame.columns if c.startswith(f"{endpoint}__")
             and c[len(endpoint) + 2:] not in _LINK_META]
    as_text = {c: next((isinstance(v, str) for v in frame[c] if v not in ("", None) and not
                        (isinstance(v, float) and v != v)), True) for c in [*block, f"{endpoint}__linked_ids"]
               if c in frame}
    lookup: dict = {}
    if id_col in frame:
        for values in frame[block].itertuples(index=False, name=None):
            parsed = dict(zip(block, (_as_list(v) for v in values)))
            ids = parsed[id_col]
            for k, eid in enumerate(ids):
                if eid not in lookup:
                    lookup[eid] = {c: (parsed[c][k] if len(parsed[c]) == len(ids) else None) for c in block}

    def encode(column, values):
        if not as_text.get(column, True):
            return values
        return json.dumps(values, ensure_ascii=False, separators=(",", ":")) if values else ""

    rows = frame.index[canonical]
    unions = [_as_list(v) for v in frame.loc[rows, union_col]]
    frame.loc[rows, f"{endpoint}__linked_ids"] = pd.Series(
        [encode(f"{endpoint}__linked_ids", u) for u in unions], index=rows, dtype=object)
    if f"{endpoint}__n_links" in frame:
        frame.loc[rows, f"{endpoint}__n_links"] = [len(u) for u in unions]
    have = [[eid for eid in u if eid in lookup] for u in unions]
    if f"{endpoint}__n_records" in frame:
        frame.loc[rows, f"{endpoint}__n_records"] = [len(h) for h in have]
    for c in block:
        frame[c] = frame[c].astype(object)
        frame.loc[rows, c] = pd.Series([encode(c, [lookup[eid][c] for eid in h]) for h in have],
                                       index=rows, dtype=object)


def apply_unit(frame: pd.DataFrame, unit: Optional[str] = None) -> pd.DataFrame:
    """Reduce a corpus frame (every row, as read) to the unit of analysis. See the block
    comment above for what each unit means. Returns a new frame; `attrs["analysis_unit"]`
    records the unit and `attrs["unit_source_rows"]` the rows it started from."""
    unit = analysis_unit(unit)
    frame = frame.copy()
    source_rows = len(frame)
    if unit == "records":
        flags = [c for c in ("source__showcase", "source__search_llm") if c in frame]
        if flags:
            found = frame[flags].fillna(False).astype(bool).any(axis=1)
            frame = frame[found]
    else:
        if "work__is_canonical" not in frame:
            raise KeyError(
                "the corpus has no work__ columns, so it cannot be read as works: build it with "
                "data-creation stages 10 and 11 (run_data_creation.py), or set "
                f"{UNIT_ENV}=records to read records")
        canonical = frame["work__is_canonical"].fillna(False).astype(bool).to_numpy()
        for e in LINK_ENDPOINTS:
            if f"work__{e}__linked_ids" in frame and f"{e}__linked_ids" in frame:
                _rebuild_block(frame, canonical, e)
        if ("work__times_cited_union" in frame and "times_cited" in frame
                and citation_basis() == "union"):
            union = pd.to_numeric(frame["work__times_cited_union"], errors="coerce")
            frame.attrs["times_cited_from_work_union"] = int(union[canonical].notna().sum())
            frame["times_cited"] = union.where(union.notna(), frame["times_cited"])
        frame = frame[canonical]
        frame = frame[_filtered_works(frame, unit)]
        if unit == "papers_first_version":
            first = frame["work__first_version_date"].replace("", None)
            frame["date"] = first.where(first.notna(), frame["date"])
            if "year" in frame:
                years = pd.to_datetime(frame["date"], errors="coerce").dt.year
                frame["year"] = years.where(years.notna(), frame["year"]).astype(frame["year"].dtype)
    frame.attrs["analysis_unit"] = unit
    frame.attrs["publication_filter"] = unit != "records" and publication_filter()
    frame.attrs["unit_source_rows"] = source_rows
    return frame


def unit_base(unit: Optional[str] = None) -> str:
    """The id set a unit counts, for files named after it: papers · preprints · works ·
    records (`papers_first_version` counts the papers, re-dated); `papers_unfiltered` /
    `works_unfiltered` when UKB_PUBLICATION_FILTER is off."""
    unit = analysis_unit(unit)
    base = "papers" if unit in PAPER_UNITS else unit
    if base in ("papers", "works") and not publication_filter():
        base += "_unfiltered"
    return base


def unit_ids(unit: Optional[str] = None, path=None):
    """The record ids a unit counts — canonical records of its works — or None under
    records (every record counts)."""
    import pyarrow.parquet as pq

    unit = analysis_unit(unit)
    if unit == "records":
        return None
    path = path or P.SHOWCASE_PLUS
    if "work__is_canonical" not in pq.read_schema(path).names:
        raise KeyError(f"{P.raw_path(path)} has no work__ columns; set {UNIT_ENV}=records")
    names = pq.read_schema(path).names
    wanted = ["id", "work__is_canonical", "work__version_role"]
    frame = pd.read_parquet(path, columns=wanted + [c for c in ("pub__is_publication",) if c in names])
    frame = frame[frame["work__is_canonical"].fillna(False).astype(bool)]
    return set(frame.loc[_filtered_works(frame, unit), "id"])


def work_id_map(path=None) -> dict:
    """record id -> work id, for mapping an endpoint's `publication_ids` onto works. On a
    corpus without work__ columns every record is its own work."""
    import pyarrow.parquet as pq

    path = path or P.SHOWCASE_PLUS
    if "work__id" not in pq.read_schema(path).names:
        ids = pd.read_parquet(path, columns=["id"])["id"]
        return dict(zip(ids, ids))
    frame = pd.read_parquet(path, columns=["id", "work__id"])
    return dict(zip(frame["id"], frame["work__id"]))
