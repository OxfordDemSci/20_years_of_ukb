"""Draw a reproducible random sample of three-model TRUE-agreement papers for human review.

Reviewers check whether each sampled paper really used UK Biobank data. The pool is
every paper where Qwen, Llama3-8B and Mistral-7B all returned `implies_UKB_use: true`
(consensus.py) AND that is NOT on the UKB Showcase publication list (those are already
confirmed by UKB itself, so checking them tells us nothing about the LLM additions).

Two-step draw, kept so decisions made on the first page version carry over:
  1. Draw 1 (seed): 100 papers from the full three-model TRUE pool (incl. Showcase),
     archived as data/validation/human_review_sample_100_draw1_incl_showcase.csv.
  2. Keep draw-1 papers not on Showcase (a simple random sample of that subset), then
     top up with a simple random sample from the remaining non-Showcase pool (same seed).
The union is a simple random sample of n from the non-Showcase pool. Kept papers carry
`legacy_key` (their draw-1 position, p001..p100) so the review page can map old decisions.

Outputs
- data/validation/human_review_sample_100.csv   (durable record of the sample)
- <json_out> (optional)                          (records for the review web page)

Run:  python src/data_creation/04_llm_tagging/sample_human_review.py [--n 100] [--seed 20261130] [--json_out PATH]
"""

import argparse
import html
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
LABELS = ROOT / "data/validation/three_model_combined_labels.csv.gz"
CORPUS = ROOT / "data/showcase/showcase+/showcase_plus_all_endpoints_wide.parquet"
OUT_CSV = ROOT / "data/validation/human_review_sample_100.csv"

CORPUS_COLS = ["id", "doi", "journal", "proceedings_title", "source_title", "type", "dimensions_url", "source__showcase"]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--json_out", default=None)
    args = ap.parse_args()

    lab = pd.read_csv(LABELS, usecols=["id", "title", "abstract", "year_int", "three_model_TRUE_agreement"])
    pool = lab[lab["three_model_TRUE_agreement"]].drop_duplicates("id").sort_values("id").reset_index(drop=True)
    meta = pd.read_parquet(CORPUS, columns=CORPUS_COLS)
    pool = pool.merge(meta, on="id", how="left")

    draw1 = pool.sample(n=args.n, random_state=args.seed).reset_index(drop=True)
    draw1["legacy_key"] = [f"p{i:03d}" for i in range(1, len(draw1) + 1)]
    is_sc = lambda d: d["source__showcase"].fillna(False).astype(bool)
    kept = draw1[~is_sc(draw1)]
    pool_ns = pool[~is_sc(pool)]
    rest = pool_ns[~pool_ns["id"].isin(kept["id"])]
    topup = rest.sample(n=args.n - len(kept), random_state=args.seed).assign(legacy_key="")
    sample = pd.concat([kept, topup], ignore_index=True)
    pool = pool_ns

    sample["venue"] = sample.apply(venue, axis=1)
    sample["review_no"] = range(1, len(sample) + 1)
    sample["pool_size"] = len(pool)
    sample["seed"] = args.seed

    keep = ["review_no", "legacy_key", "id", "year_int", "type", "venue", "doi", "dimensions_url", "source__showcase", "title", "abstract", "pool_size", "seed"]
    sample[keep].to_csv(OUT_CSV, index=False)
    print(f"pool={len(pool):,}  sample={len(sample)}  kept_from_draw1={len(kept)}  showcase={int(is_sc(sample).sum())}  -> {OUT_CSV}")

    if args.json_out:
        recs = []
        for r in sample.itertuples():
            recs.append({
                "n": int(r.review_no),
                "id": r.id,
                "legacy": r.legacy_key,
                "year": None if pd.isna(r.year_int) else int(r.year_int),
                "type": r.type if isinstance(r.type, str) else "",
                "venue": r.venue,
                "doi": r.doi if isinstance(r.doi, str) else "",
                "url": r.dimensions_url if isinstance(r.dimensions_url, str) else "",
                "title": r.title if isinstance(r.title, str) else "",
                "abstract": clean_abstract(r.abstract),
            })
        out = {"meta": {"pool": len(pool), "n": len(recs), "seed": args.seed}, "papers": recs}
        Path(args.json_out).write_text(json.dumps(out, ensure_ascii=False))
        print(f"json -> {args.json_out}")


if __name__ == "__main__":
    main()
