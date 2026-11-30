#!/usr/bin/env python3
"""Stage 11 — link versions into works, and write the `work__*` columns into the corpus.

Runs after 07 (it reads 05's Altmetric export, 06's citing-only trial block and 07's
citation columns) and before 08. Every record stays a row; nothing in a column that is not
`work__*` changes — that is checked by hash on the file as written, before it replaces the
corpus. The logic is `utils.data_creation_version_linking`; see its docstring for the rules.

    python src/data_creation/11_version_linking/version_linking.py --corpus <wide parquet>
    python src/data_creation/11_version_linking/version_linking.py --no-citing-pull   # keyless

Re-applying a reviewer's decisions (`P.VERSION_REVIEW_DECISIONS`) is a keyless re-run:

    python src/data_creation/run_data_creation.py --only 11 --no-archive

Writes, besides the corpus columns: in `P.CORPUS_BUILD` version_pairs.csv (every pair),
version_review_queue.csv (borderline pairs whose records are still in different works, with a
blank `decision` column to fill),
version_audit_sample.csv (100 random accepted title matches, for a spot check),
version_linking_report.csv and version_linking_checks.json. 03's per-unit UK Biobank arm
(`ukbb_<unit>_ids.txt`, `counts_<unit>.*`) is written by stage 12, which knows which works
are publications (D61).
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

from utils import data_creation_version_linking as V  # noqa: E402
from utils import shared_paths as P  # noqa: E402
from utils.data_creation_runtime import install_keyed_api_guard  # noqa: E402
from utils.shared_showcase import write_corpus_columns  # noqa: E402

AUDIT_SAMPLE = 100
CONTEXT = ("type", "document_type", "server", "doi_n", "title_n")


def read_altmetric(path: Path) -> pd.DataFrame | None:
    """Stage 05's export as id, score, news, policy (+ altmetric_id when it carries one)."""
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    if "id" not in frame:
        return None
    out = pd.DataFrame({"id": frame["id"].astype(str),
                        "score": pd.to_numeric(frame.get("Altmetric Attention Score"), errors="coerce"),
                        "news": pd.to_numeric(frame.get("News mentions"), errors="coerce"),
                        "policy": pd.to_numeric(frame.get("Policy mentions"), errors="coerce")})
    if "altmetric_id" in frame:
        out["altmetric_id"] = frame["altmetric_id"].astype("string")
    return out[out["id"].ne("") & out["id"].ne("nan")]


def pair_context(edges: pd.DataFrame, attrs: dict) -> pd.DataFrame:
    frame = edges.copy()
    for side in ("a", "b"):
        ids = frame[f"id_{side}"]
        for key in CONTEXT:
            frame[f"{key}_{side}"] = [attrs[i][key] for i in ids]
        frame[f"date_{side}"] = [attrs[i]["date"].date() if pd.notna(attrs[i]["date"]) else None
                                 for i in ids]
    return frame


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--corpus", type=Path, default=P.SHOWCASE_PLUS)
    parser.add_argument("--build-dir", type=Path, default=P.CORPUS_BUILD)
    parser.add_argument("--decisions", type=Path, default=P.VERSION_REVIEW_DECISIONS)
    parser.add_argument("--altmetric", type=Path, default=P.ALTMETRIC_CSV)
    parser.add_argument("--citing-cache", type=Path, default=P.WORK_CITING_IDS)
    parser.add_argument("--no-citing-pull", action="store_true",
                        help="make no Dimensions call: use only the cached citing ids")
    parser.add_argument("--no-write", action="store_true", help="report only; leave the corpus alone")
    args = parser.parse_args(argv)
    install_keyed_api_guard()

    import pyarrow.parquet as pq

    names = pq.read_schema(args.corpus).names
    wanted = [*V.ATTRIBUTE_COLUMNS, *(c for c in V.OPTIONAL_ATTRIBUTE_COLUMNS if c in names), "times_cited", "recent_citations", "altmetric_id",
              *(c for c in ("source__showcase", "source__search_llm", "source__version_link") if c in names),
              *(f"{e}__linked_ids" for e in V.ENDPOINTS if f"{e}__linked_ids" in names)]
    corpus = pd.read_parquet(args.corpus, columns=wanted)
    attrs = V.record_attributes(corpus)
    edges = V.find_pairs(attrs)
    decisions = pd.read_csv(args.decisions, dtype=str) if args.decisions.is_file() else None
    edges = V.apply_decisions(edges, decisions)
    stale = V.unmatched_decisions(edges, decisions)
    if len(stale):
        print(f"  WARNING {len(stale)} review decisions match no proposed pair (no effect), e.g. "
              f"{stale.head(3).to_dict('records')} — re-review them in the new queue")
    works = V.cluster_works(attrs, edges).reindex(corpus["id"])
    print(f"V1 {len(edges):,} pairs: " + ", ".join(f"{k} {v:,}" for k, v in edges["status"].value_counts().items()))
    print(f"V2 {len(works):,} records -> {int(works['work__is_canonical'].sum()):,} works "
          f"({int((works['work__is_canonical'] & works['work__n_versions'].gt(1)).sum()):,} with >1 version)")

    # ---- citations: the cached citing ids, topped up by a pull when allowed ----------
    times_cited = dict(zip(corpus["id"], corpus["times_cited"]))
    recent = dict(zip(corpus["id"], corpus["recent_citations"]))
    multi = sorted({v for vs in works.loc[works["work__n_versions"].gt(1), "work__version_ids"] for v in vs})
    citing = V.read_citing_cache(args.citing_cache)
    todo = [i for i in multi if i not in citing]
    too_big: list[str] = []
    if todo and not args.no_citing_pull:
        from utils.data_analysis_03_academic_impact_dimensions_api import (DEFAULT_CONFIG,
                                                                          Dimensions, load_config)
        api = Dimensions(load_config(P.ROOT / DEFAULT_CONFIG))
        pulled, too_big = V.pull_citing_ids(api, todo, times_cited)
        V.append_citing_cache(args.citing_cache, pulled, datetime.now(timezone.utc).isoformat())
        citing.update(pulled)
    print(f"citing ids: {sum(i in citing for i in multi):,} of {len(multi):,} records in multi-version "
          f"works" + (f"; {len(too_big)} cited beyond the paging limit" if too_big else "")
          + ("" if not todo or not args.no_citing_pull else " (no pull: union left empty where missing)"))

    links = {e: {rid: V._ids(cell) for rid, cell in zip(corpus["id"], corpus[f"{e}__linked_ids"])}
             for e in V.ENDPOINTS if f"{e}__linked_ids" in corpus}
    altmetric = read_altmetric(args.altmetric)
    dim_alt = dict(zip(corpus["id"], corpus["altmetric_id"]))
    rollup = {
        **V.version_meta(works, attrs),
        **V.endpoint_rollup(works, links),
        **V.citation_rollup(works, times_cited, recent, citing),
        **V.altmetric_rollup(works, altmetric, dim_alt),
    }
    identity = {
        "work__id": list(works["work__id"]),
        "work__is_canonical": list(works["work__is_canonical"].astype(bool)),
        "work__version_role": list(works["work__version_role"]),
        "work__version_ids": [V.dumps(v) for v in works["work__version_ids"]],
        "work__n_versions": list(works["work__n_versions"].astype(int)),
        "work__link_evidence": [V.dumps(v) for v in works["work__link_evidence"]],
    }
    columns = {**identity, **rollup}

    checks = V.check_works(works, attrs, edges, links, rollup, citing)
    for c in checks:
        print(f"  check {'ok  ' if c.ok else 'FAIL'} {c.name}: {c.detail}")

    args.build_dir.mkdir(parents=True, exist_ok=True)
    context = pair_context(edges, attrs)
    context.to_csv(args.build_dir / "version_pairs.csv", index=False)
    # pairs whose ends are already one work need no decision (they stay in version_pairs.csv)
    queue = context[V.open_borderline(context, works).to_numpy()].assign(decision="", note="")
    queue.to_csv(args.build_dir / "version_review_queue.csv", index=False)
    d3 = context[context["rule"].str.startswith("D3") & context["status"].isin(V.ACCEPTED)]
    d3.sample(min(AUDIT_SAMPLE, len(d3)), random_state=2026).to_csv(
        args.build_dir / "version_audit_sample.csv", index=False)
    sources = corpus[[c for c in corpus if c.startswith("source__")]] if any(
        c.startswith("source__") for c in corpus) else None
    V.summarise(edges, works, attrs, rollup, sources).to_csv(
        args.build_dir / "version_linking_report.csv", index=False)
    print(f"review queue: {len(queue):,} borderline pairs -> {P.raw_path(args.build_dir / 'version_review_queue.csv')}"
          + (f" ({len(decisions) - len(stale):,} of {len(decisions):,} decisions matched a pair)"
             if decisions is not None else ""))

    status = {"checks": [{"name": c.name, "ok": c.ok, "detail": c.detail, "examples": c.examples}
                         for c in checks],
              "written_utc": datetime.now(timezone.utc).isoformat(),
              "citing_beyond_paging_limit": too_big,
              "review_decisions": None if decisions is None else {
                  "rows": len(decisions), "matched": len(decisions) - len(stale),
                  "unmatched": stale.to_dict("records")}}
    failed = [c.name for c in checks if not c.ok]
    if failed or args.no_write:
        status["corpus_written"] = False
        (args.build_dir / "version_linking_checks.json").write_text(json.dumps(status, indent=2, default=str) + "\n")
        if failed:
            print(f"checks failed ({', '.join(failed)}): the corpus is left unchanged", file=sys.stderr)
            return 1
        print("--no-write: the corpus is left unchanged")
        return 0

    before = V.column_digest(pq.read_table(args.corpus))

    def untouched(table):
        after = V.column_digest(table)
        changed = [n for n in before if after.get(n) != before[n]]
        if changed or set(after) != set(before):
            raise RuntimeError(f"stage 11 would change non-work__ columns: {changed[:5]}")

    write_corpus_columns(columns, args.corpus, drop=[c for c in names if c.startswith("work__")],
                         check=untouched)
    status["corpus_written"] = True
    status["columns"] = sorted(columns)
    # 03's per-unit UK Biobank arm is written by stage 12: the paper set is known only
    # once publications are classified (D61)
    (args.build_dir / "version_linking_checks.json").write_text(json.dumps(status, indent=2, default=str) + "\n")
    print(f"wrote {len(columns)} work__ columns -> {P.raw_path(args.corpus)} "
          f"(every other column checked unchanged)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
