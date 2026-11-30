#!/usr/bin/env python3
"""Stage 12 — which works are publications (D61), as `pub__*` columns in the corpus.

Runs after 11 (it reads the `work__*` columns) and before 08. Keyless and offline: the only
outside input is Crossref's Retraction Watch CSV, already on disk (`P.RETRACTION_WATCH`).
Every record stays a row; nothing in a column that is not `pub__*` changes — checked by hash
on the file as written, before it replaces the corpus. The rules are in
`utils.data_creation_publication_types` (records) and `utils.data_creation_publication_filter`
(works).

    python src/data_creation/12_publication_filter/publication_filter.py
    python src/data_creation/12_publication_filter/publication_filter.py --no-write   # report only

Refreshing Retraction Watch (keyless; a new dated folder, then point --retraction-watch or
P.RETRACTION_WATCH at it):

    curl -L -o data/external/retraction_watch_<date>/retraction_watch.csv \
        https://gitlab.com/crossref/retraction-watch-data/-/raw/main/retraction_watch.csv

Writes, besides the corpus columns: in `P.CORPUS_BUILD` publication_filter_report.csv,
publication_exclusions.csv (every excluded work, for a hand check) and
publication_filter_checks.json; in `P.FOR_COUNTS_API` ukbb_<unit>_ids.txt,
work_times_cited.csv and counts_<unit>/totals_<unit>.<category>.ukbb.parquet for
unit = papers, preprints, works and their unfiltered (D60) sensitivities — 03's UK Biobank
arm, built from 07's cached records with no second pull.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from utils import data_creation_publication_filter as F  # noqa: E402
from utils import data_creation_publication_types as T  # noqa: E402
from utils import shared_paths as P  # noqa: E402
from utils.data_creation_runtime import install_keyed_api_guard  # noqa: E402
from utils.data_creation_version_linking import column_digest  # noqa: E402
from utils.shared_showcase import write_corpus_columns  # noqa: E402

CHECKS = "publication_filter_checks.json"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--corpus", type=Path, default=P.SHOWCASE_PLUS)
    parser.add_argument("--build-dir", type=Path, default=P.CORPUS_BUILD)
    parser.add_argument("--counts-dir", type=Path, default=P.FOR_COUNTS_API)
    parser.add_argument("--research-counts-dir", type=Path, default=P.FOR_COUNTS_API_RESEARCH,
                        help="stage 07's research background (A4); its per-unit arm is "
                             "written too when the directory holds records")
    parser.add_argument("--retraction-watch", type=Path, default=P.RETRACTION_WATCH)
    parser.add_argument("--overrides", type=Path, default=P.PUBLICATION_OVERRIDES,
                        help="reviewed record classes (id, record_class, reason); optional")
    parser.add_argument("--no-retraction-watch", action="store_true",
                        help="title rules only for retractions (recorded in the report)")
    parser.add_argument("--no-write", action="store_true", help="report only; leave the corpus alone")
    args = parser.parse_args(argv)
    install_keyed_api_guard()

    import pyarrow.parquet as pq

    names = pq.read_schema(args.corpus).names
    if "work__is_canonical" not in names:
        print("the corpus has no work__ columns: run stage 11 first", file=sys.stderr)
        return 1
    corpus = pd.read_parquet(args.corpus, columns=[c for c in F.READ_COLUMNS if c in names])

    rw, provenance = None, {"retraction_watch": None}
    if not args.no_retraction_watch:
        if not args.retraction_watch.is_file():
            print(f"no Retraction Watch file at {P.raw_path(args.retraction_watch)}; download it "
                  "(see this script's docstring) or pass --no-retraction-watch", file=sys.stderr)
            return 1
        rw = T.load_retraction_watch(args.retraction_watch)
        provenance = {"retraction_watch": P.raw_path(args.retraction_watch),
                      "retraction_watch_sha256": F.file_sha256(args.retraction_watch),
                      "retraction_watch_rows": rw.rows}
    print(f"Retraction Watch: {provenance['retraction_watch'] or 'NOT USED (title rules only)'}"
          + (f", {rw.rows:,} entries" if rw else ""))

    records = F.classify_records(corpus, rw)
    records = F.follow_up_items(corpus, records)
    overrides = F.read_overrides(args.overrides)
    records, unknown = F.apply_overrides(corpus, records, overrides)
    print(f"overrides: {0 if overrides is None else len(overrides):,} rows from "
          f"{P.raw_path(args.overrides) if overrides is not None else 'no file'}"
          + (f"; {len(unknown)} ids not in the corpus: {unknown[:5]}" if unknown else ""))
    provenance["overrides"] = P.raw_path(args.overrides) if overrides is not None else None
    provenance["overrides_unknown_ids"] = unknown
    classes = records["pub__record_class"]
    inconsistent = F.check_consistency(corpus, classes)
    mixed = F.mixed_works(corpus, classes)
    if mixed:
        print(f"  WARNING {len(mixed)} works have a notice/non-research canonical record and a "
              f"research version (e.g. {mixed[:3]}): they are excluded — review them")
    provenance["mixed_works"] = mixed[:20]
    works = F.decide_works(corpus, classes)
    pub = pd.concat([records, works], axis=1)

    table = F.report(corpus, pub, rw)
    for row in table.itertuples(index=False):
        print(f"  {row.metric}: {row.value:,}")
    args.build_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.build_dir / P.PUBLICATION_FILTER_REPORT.name, index=False)
    F.exclusions_table(corpus, pub).to_csv(args.build_dir / P.PUBLICATION_EXCLUSIONS.name, index=False)

    status = {**provenance, "written_utc": datetime.now(timezone.utc).isoformat(),
              "inconsistent_works": inconsistent[:20], "n_inconsistent_works": len(inconsistent)}
    if inconsistent or args.no_write:
        status["corpus_written"] = False
        (args.build_dir / CHECKS).write_text(json.dumps(status, indent=2) + "\n")
        if inconsistent:
            print(f"{len(inconsistent)} works have an abstract or preprint as their canonical record "
                  f"although a research version exists (e.g. {inconsistent[:3]}): stage 11 ran with "
                  "other rules — re-run stage 11; the corpus is left unchanged", file=sys.stderr)
            return 1
        print("--no-write: the corpus is left unchanged")
        return 0

    before = column_digest(pq.read_table(args.corpus), exclude_prefixes=("pub__",))

    def untouched(written):
        after = column_digest(written, exclude_prefixes=("pub__",))
        changed = [n for n in before if after.get(n) != before[n]]
        if changed or set(after) != set(before):
            raise RuntimeError(f"stage 12 would change non-pub__ columns: {changed[:5]}")

    write_corpus_columns({c: list(pub[c]) for c in F.PUB_COLUMNS}, args.corpus,
                         drop=[c for c in names if c.startswith("pub__")], check=untouched)
    status["corpus_written"] = True
    unit_ids = F.units(corpus, pub)
    union = dict(zip(corpus["id"], corpus["work__times_cited_union"])) if "work__times_cited_union" in corpus else {}
    status["counts"] = F.unit_counts(unit_ids, union, args.counts_dir)
    research_ids = args.research_counts_dir / "ukbb_ids.txt"
    if (args.research_counts_dir / "api_ukbb_records.json").is_file() and research_ids.is_file():
        keep = set(research_ids.read_text().split())
        research_units = {u: [i for i in ids if i in keep] for u, ids in unit_ids.items()}
        print(f"research background ({P.raw_path(args.research_counts_dir)}): papers "
              f"{len(research_units['papers']):,} of {len(unit_ids['papers']):,}")
        status["research_counts"] = F.unit_counts(research_units, union, args.research_counts_dir)
        status["research_units"] = {u: len(ids) for u, ids in research_units.items()}
    status["units"] = {u: len(ids) for u, ids in unit_ids.items()}
    (args.build_dir / CHECKS).write_text(json.dumps(status, indent=2) + "\n")
    print(f"wrote {len(F.PUB_COLUMNS)} pub__ columns -> {P.raw_path(args.corpus)} "
          f"(every other column checked unchanged); papers {len(unit_ids['papers']):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
