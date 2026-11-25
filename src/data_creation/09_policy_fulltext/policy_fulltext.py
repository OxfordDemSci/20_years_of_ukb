#!/usr/bin/env python3
"""Stage 09 — full texts of the policy documents citing UK Biobank.

Run by `run_data_creation.py` straight after the endpoints (01), because it reads the
corpus's `policy_documents__*` block that 01 writes. No API key: every `linkout` is a
public publisher URL. The logic is `utils.data_creation_policy_fulltext`, which the
analysis notebooks also call as a fallback; see its docstring for the cache layout.

    python src/data_creation/09_policy_fulltext/policy_fulltext.py --corpus <wide parquet>
    python src/data_creation/09_policy_fulltext/policy_fulltext.py --limit 20     # pilot
    python src/data_creation/09_policy_fulltext/policy_fulltext.py --no-download  # extract only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from utils import data_creation_policy_fulltext as FT  # noqa: E402
from utils import shared_paths as P  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, default=None, help="wide corpus parquet (default P.SHOWCASE_PLUS)")
    parser.add_argument("--cache", type=Path, default=P.POLICY_FULLTEXT)
    parser.add_argument("--no-download", action="store_true", help="extract what is cached; fetch nothing")
    parser.add_argument("--no-retry", action="store_true", help="do not retry last run's failures")
    parser.add_argument("--limit", type=int, default=None, help="fetch at most this many (a pilot)")
    parser.add_argument("--workers", type=int, default=FT.WORKERS)
    parser.add_argument("--delay", type=float, default=FT.DELAY)
    args = parser.parse_args(argv)

    manifest = FT.run_stage(args.corpus, args.cache, download=not args.no_download,
                            retry_failed=not args.no_retry, limit=args.limit,
                            workers=args.workers, delay=args.delay)
    if len(manifest):
        print("download status:", manifest["status"].value_counts(dropna=False).to_dict())
        if "extract_status" in manifest:
            print("extract status: ", manifest["extract_status"].value_counts(dropna=False).to_dict())
    print(f"manifest: {P.raw_path(FT.manifest_path(args.cache))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
