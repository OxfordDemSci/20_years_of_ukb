#!/usr/bin/env python3
"""Stage 10 — the corpus union: collect every source, fetch every record, follow version links.

Runs FIRST in `run_data_creation.py`, before the endpoint pipeline (01), whose
`--publications` input it writes. The logic is `utils.data_creation_corpus_union`; see its
docstring for U1 (union + provenance), U3 (full records) and U2 (version links outward and
inward). Version LINKING — which records are one work — is stage 11, at the end, on
everything; this stage never drops or merges a record.

Inputs (upstream, not rebuilt here): `P.SHOWCASE_MATCH` (00's id,title list; newest dated
file) and `P.LLM_LABELS` (04's three-model labels; 3/3 TRUE accepted).

    python src/data_creation/10_corpus_union/corpus_union.py                       # live
    python src/data_creation/10_corpus_union/corpus_union.py --archive-source <corpus.parquet>
                                                   # offline: records come from that corpus

Outputs in `P.CORPUS_BUILD`: union.parquet (U1), publications.parquet (= P.PUBLICATIONS_INPUT),
unresolved_ids.csv, showcase_unmatched.csv, corpus_union_report.json. The public showcase
list is saved, dated, to `P.SHOWCASE_LISTS` (kept across runs).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from utils import data_creation_corpus_union as U  # noqa: E402
from utils import shared_paths as P  # noqa: E402
from utils.data_creation_runtime import install_keyed_api_guard  # noqa: E402


def showcase_list(download: bool, directory: Path, log=print):
    """The public showcase list as text: downloaded and saved dated when allowed, else the
    newest saved copy, else None."""
    if download:
        from urllib.request import Request, urlopen

        directory.mkdir(parents=True, exist_ok=True)

        request = Request(U.SHOWCASE_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(request, timeout=240) as response:
            text = response.read().decode("utf-8-sig")
        path = directory / f"showcase_list_{datetime.now(timezone.utc):%Y-%m-%d}.tsv"
        path.write_text(text, encoding="utf-8")
        log(f"showcase list downloaded -> {P.raw_path(path)}")
        return text, path
    saved = sorted(directory.glob("showcase_list_*.tsv")) if directory.is_dir() else []
    if not saved:
        log("! no saved showcase list and downloading is off: pub_ids left empty")
        return None, None
    log(f"showcase list: the saved copy {P.raw_path(saved[-1])}")
    return saved[-1].read_text(encoding="utf-8"), saved[-1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--showcase", type=Path, default=P.SHOWCASE_MATCH)
    parser.add_argument("--labels", type=Path, nargs="+", default=P.LLM_LABEL_FILES,
                        help="search label files, unioned in order (default: every "
                             "three_model_combined_labels*.csv* in data/validation)")
    parser.add_argument("--build-dir", type=Path, default=P.CORPUS_BUILD)
    parser.add_argument("--out", type=Path, default=P.PUBLICATIONS_INPUT)
    parser.add_argument("--archive-source", type=Path, default=None,
                        help="offline: take records from this corpus parquet, call no API")
    parser.add_argument("--no-inward", action="store_true", help="follow version links outward only")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--no-download", action="store_true",
                        help="use the newest saved showcase list instead of downloading it")
    args = parser.parse_args(argv)
    install_keyed_api_guard()

    for path in (args.showcase, *args.labels):
        if not path.is_file():
            print(f"missing input {P.raw_path(path)}", file=sys.stderr)
            return 1
    showcase = U.read_showcase_ids(args.showcase)
    labels = U.read_llm_labels(args.labels)
    label_names = " + ".join(P.raw_path(p) for p in args.labels)
    print(f"search labels: {len(labels):,} candidates, years {labels['year'].min()}–{labels['year'].max()}, "
          f"from {label_names}" + (f"; {labels.attrs['relabelled']:,} re-labelled by a later file"
                                   if labels.attrs.get("relabelled") else ""))
    union = U.union_sources(showcase, labels)
    print(f"U1 union: {len(union):,} ids — showcase {int(union.source__showcase.sum()):,} "
          f"({P.raw_path(args.showcase)}), search 3/3 TRUE {int(union.source__search_llm.sum()):,} "
          f"({label_names}), both {int((union.source__showcase & union.source__search_llm).sum()):,}")
    args.build_dir.mkdir(parents=True, exist_ok=True)
    union.to_parquet(args.build_dir / "union.parquet", index=False)

    if args.archive_source is not None:
        source = U.ArchivePublications(args.archive_source)
        print(f"offline: records from {P.raw_path(args.archive_source)}")
    else:
        from utils.data_analysis_03_academic_impact_dimensions_api import (DEFAULT_CONFIG,
                                                                          Dimensions, load_config)
        source = U.ApiPublications(Dimensions(load_config(P.ROOT / DEFAULT_CONFIG)))
    pubs, unresolved, report = U.collect(union, source, labels, inward=not args.no_inward,
                                         max_rounds=args.max_rounds)

    text, list_path = showcase_list(not args.no_download and args.archive_source is None,
                                    P.SHOWCASE_LISTS)
    if text is not None:
        rows = U.parse_showcase_list(text)
        pubs["source__showcase_pub_ids"], unmatched = U.attach_showcase_pub_ids(pubs, rows)
        unmatched.to_csv(args.build_dir / "showcase_unmatched.csv", index=False)
        report["showcase list"] = P.raw_path(list_path)
        report["showcase list rows"] = len(rows)
        report["showcase rows matched to a record"] = len(rows) - len(unmatched)
        report["showcase rows unmatched"] = len(unmatched)
        report["records carrying a showcase pub_id"] = int(pubs["source__showcase_pub_ids"].ne("").sum())
        print(f"showcase pub_ids: {len(rows) - len(unmatched):,} of {len(rows):,} list rows joined; "
              f"{len(unmatched):,} unmatched -> {P.raw_path(args.build_dir / 'showcase_unmatched.csv')}")

    unresolved.to_csv(args.build_dir / "unresolved_ids.csv", index=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    U.write_publications(pubs, args.out)
    report.update({"inputs": {"showcase": P.raw_path(args.showcase), "labels": [P.raw_path(p) for p in args.labels]},
                   "mode": "offline" if args.archive_source else "live",
                   "written_utc": datetime.now(timezone.utc).isoformat(),
                   "output": P.raw_path(args.out)})
    (args.build_dir / "corpus_union_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"wrote {len(pubs):,} publication records -> {P.raw_path(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
