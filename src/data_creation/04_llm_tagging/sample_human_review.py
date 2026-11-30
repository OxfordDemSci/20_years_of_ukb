"""Draw the stratified human-review sample for the search route's precision (audit item A3).

Reviewers check whether each sampled paper really used UK Biobank data.

Pool: search-only papers. These are papers (the publication-filtered unit,
`shared_showcase.unit_ids("papers")`, 2013–2025) where no version of the work is on the UKB
Showcase publication list, so the work entered the corpus only through the Dimensions
full-text search plus the three-model LLM consensus. Showcase papers are confirmed by UKB
itself and are not reviewed.

Two strata, sampled separately, because a full-text hit can come from the reference list:
  no_mention  no version's title or abstract names UK Biobank (any spelling, as in the
              stage-03 search terms) or uses a UKB* acronym. This group is ~520 papers on
              the 2026-11-30 build, and the review is weighted towards it.
  mentions    every other search-only paper.
Each stratum is a simple random sample (seed), so precision is reported per stratum and
combined with pool-size weights.

Outputs
- data/validation/human_review_sample_100.csv   (durable record of the sample)
- <json_out> (optional)                          (records for the review web page)

Earlier page versions used other draws, archived in data/validation/ as
human_review_sample_100_draw1_incl_showcase.csv and
human_review_sample_100_draw2_nonshowcase_records.csv. Papers from draw 1 carry
`legacy_key` (their draw-1 position), so the page can map decisions saved under it.

Run:  PYTHONPATH=src python src/data_creation/04_llm_tagging/sample_human_review.py \
          [--n_no_mention 50] [--n_mentions 50] [--seed 20261130] [--json_out PATH]
"""

import argparse
import html
import json
import re
from pathlib import Path

import pandas as pd

from utils import shared_paths as P
from utils import shared_showcase as S

ROOT = Path(__file__).resolve().parents[3]
OUT_CSV = ROOT / "data/validation/human_review_sample_100.csv"
DRAW1_CSV = ROOT / "data/validation/human_review_sample_100_draw1_incl_showcase.csv"
from utils.shared_analysis_window import ANALYSIS_END_YEAR, ANALYSIS_START_YEAR  # noqa: E402

YEARS = (ANALYSIS_START_YEAR, ANALYSIS_END_YEAR)   # the audit estimates precision for the analysed papers

# UK Biobank named in any spelling the stage-03 search used (UK Biobank, UK Bio Bank,
# United Kingdom Bio-bank, ...), plus UKB / UKBB / UKBiobank acronyms.
NAMES_UKB = re.compile(r"uk[\s-]*bio[\s-]*bank|united[\s-]+kingdom[\s-]+bio[\s-]*bank|\bukb\w*", re.I)

COLS = ["id", "title", "abstract", "year", "type", "doi", "journal", "proceedings_title", "source_title",
        "dimensions_url", "source__showcase", "work__id"]


def venue(row):
    j = row.get("journal")
    if isinstance(j, str) and j.strip():
        try:
            t = json.loads(j).get("title")
            if t:
                return t
        except (ValueError, AttributeError):
            pass
    for c in ("proceedings_title", "source_title"):
        v = row.get(c)
        if isinstance(v, str) and v.strip():
            return v
    return ""


def clean_abstract(text):
    """Turn JATS-style markup (<sec>, <title>, <p>) into plain paragraphs for display."""
    if not isinstance(text, str):
        return ""
    t = re.sub(r"(?i)</?(?:jats:)?(?:p|sec|title|list|list-item|abstract)\b[^>]*>", "\n", text)
    t = re.sub(r"<[^>]+>", "", t)
    t = html.unescape(t)
    t = re.sub(r"^\s*Abstract\s*\n", "", t)
    paras = [re.sub(r"[ \t]+", " ", x).strip() for x in t.split("\n")]
    return "\n".join(x for x in paras if x)


def search_only_papers():
    """Search-only papers with a `stratum` column; one row per paper (its canonical record)."""
    d = pd.read_parquet(P.SHOWCASE_PLUS, columns=COLS)
    work = d.groupby("work__id")
    on_showcase = work["source__showcase"].transform(lambda s: s.fillna(False).astype(bool).any())
    text = d["title"].fillna("").astype(str) + " " + d["abstract"].fillna("").astype(str)
    named = text.str.contains(NAMES_UKB).groupby(d["work__id"]).transform("any")
    papers = d["id"].isin(set(S.unit_ids("papers"))) & d["year"].between(*YEARS)
    out = d[papers & ~on_showcase].copy()
    out["stratum"] = named[out.index].map({True: "mentions", False: "no_mention"})
    return out.sort_values("id").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_no_mention", type=int, default=50)
    ap.add_argument("--n_mentions", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--json_out", default=None)
    args = ap.parse_args()

    pool = search_only_papers()
    sizes = pool["stratum"].value_counts().to_dict()
    parts = [pool[pool["stratum"] == s].sample(n=n, random_state=args.seed)
             for s, n in (("no_mention", args.n_no_mention), ("mentions", args.n_mentions))]
    # Interleave the strata in a seeded random order, so reviewers meet them mixed.
    sample = pd.concat(parts).sample(frac=1, random_state=args.seed).reset_index(drop=True)

    legacy = {}
    if DRAW1_CSV.exists():
        d1 = pd.read_csv(DRAW1_CSV, usecols=["review_no", "id"])
        legacy = {i: f"p{int(n):03d}" for n, i in zip(d1["review_no"], d1["id"])}
    sample["legacy_key"] = sample["id"].map(legacy).fillna("")
    sample["venue"] = sample.apply(venue, axis=1)
    sample["review_no"] = range(1, len(sample) + 1)
    sample["stratum_pool_size"] = sample["stratum"].map(sizes)
    sample["seed"] = args.seed

    keep = ["review_no", "stratum", "stratum_pool_size", "legacy_key", "id", "year", "type", "venue", "doi",
            "dimensions_url", "title", "abstract", "seed"]
    sample[keep].to_csv(OUT_CSV, index=False)
    print(f"search-only papers={len(pool):,} {sizes}  sample={sample['stratum'].value_counts().to_dict()}  -> {OUT_CSV}")

    if args.json_out:
        recs = [{
            "n": int(r.review_no),
            "id": r.id,
            "legacy": r.legacy_key,
            "stratum": r.stratum,
            "year": None if pd.isna(r.year) else int(r.year),
            "type": r.type if isinstance(r.type, str) else "",
            "venue": r.venue,
            "doi": r.doi if isinstance(r.doi, str) else "",
            "url": r.dimensions_url if isinstance(r.dimensions_url, str) else "",
            "title": r.title if isinstance(r.title, str) else "",
            "abstract": clean_abstract(r.abstract),
        } for r in sample.itertuples()]
        meta = {"pool": len(pool), "strata": sizes, "n": len(recs), "seed": args.seed}
        Path(args.json_out).write_text(json.dumps({"meta": meta, "papers": recs}, ensure_ascii=False))
        print(f"json -> {args.json_out}")


if __name__ == "__main__":
    main()
