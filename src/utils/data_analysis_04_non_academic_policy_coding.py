"""Layer 2 of the policy full-text analysis: a model codes how each document uses each cited
UK Biobank paper.

One request per policy document, covering all its UK Biobank papers. The model reads Layer 1's
passages (never the whole document), each paper's reference entry, and the document's opening
page, and fills a closed JSON schema (the codebook below). The schema fixes the shape; the
checks in this module test the content.

No human-coded validation sample exists, so validity rests on three things, reported together:

1. **Automatic checks on every link.** The quoted claim must appear verbatim in a passage;
   the labels must be internally consistent; the weak Layer-1 route (keyword) is flagged.
   Whether the document names UK Biobank is a text search, never a model answer.
2. **An independent second coder** (a different model, blind to the first coder's labels)
   on a stratified sample of ~100 links. Agreement (Cohen's kappa) per field. Fields with low
   agreement are described, not leaned on.
3. **Stated plainly**: this is model–model agreement, not validation against human judgement.

Spending gate (API gate, see memory): nothing here calls the API unless the caller passes
``allow_api=True`` AND the environment has ``UKB_ALLOW_POLICY_CODING=1``. Every response is
appended to a jsonl cache with its token usage before anything else happens, so a re-run never
re-bills. The cache key includes a hash of the prompt, schema, model and effort: changing the
codebook re-codes, and nothing stale is silently reused.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from utils import data_analysis_04_non_academic_policy_passages as L1

# =============================================================================
# The codebook
# =============================================================================
LOCATIONS = {
    "executive_summary": "summary, key messages, abstract or foreword of the document",
    "background_burden": "background, context, burden or size of the problem",
    "evidence_review": "a review or discussion of the evidence (incl. evidence tables in the main text)",
    "recommendation_decision": "a recommendation, rule, decision, threshold or eligibility criterion, or the text that directly justifies one",
    "annex_table": "an annex, appendix or supplementary table",
    "consultation": "a stakeholder consultation comment or submission citing the paper, or the publisher's reply to one",
    "reference_list_only": "the paper appears only in the reference list; no in-text use is shown",
    "not_determinable": "the passages do not show where or how the paper is used",
}
ROLES = {
    "sole": "the only evidence given for the claim",
    "main": "the main evidence among several (cited first, or described at most length)",
    "one_of_many": "one of several sources given equal weight",
    "contrary": "cited as evidence against, or in tension with, the document's position",
    "considered_excluded": "considered and explicitly set aside (e.g. not eligible, not relevant, insufficient quality)",
    "method_data_source": "cited for a method, a measure, or as a data source, not for a finding",
    "not_determinable": "the passages do not show the role",
}
TIMELINESS = ("yes", "no", "unclear")
INSTRUMENTS = {
    "binding_rule": "a law, regulation, standard or other rule with legal force",
    "guideline_recommendation": "a clinical or public-health guideline or formal recommendation",
    "evidence_synthesis": "a systematic or evidence review, HTA, or evidence summary",
    "strategy_plan": "a government or agency strategy, plan or programme",
    "advisory_briefing": "a briefing, report or position paper that advises without deciding",
    "research_hosted_as_policy": "a research paper or working paper hosted by a policy organisation",
}

SYSTEM_PROMPT = f"""You code how a policy document uses research papers it cites. You are given the \
document's title, publisher, year and opening text, and for each cited paper (P1, P2, ...) its \
title, the reference-list entry where found, and passages of the document around each place the \
paper is cited. Passages were located by rules ("numbered", "superscript", "author_year" markers), \
or, when no marker was found, by keyword overlap ("keyword"), which may be off-target.

Code only what the passages show. Do not use outside knowledge of the papers or the document.

For the document, give `instrument`:
{chr(10).join(f"- {k}: {v}" for k, v in INSTRUMENTS.items())}

For each paper, give:
- `location`: every place the paper is used (one or more):
{chr(10).join(f"  - {k}: {v}" for k, v in LOCATIONS.items())}
  `reference_list_only` and `not_determinable` are used alone, never with other labels.
- `role` (one):
{chr(10).join(f"  - {k}: {v}" for k, v in ROLES.items())}
- `actionable`: true only if the claim the paper supports feeds a recommendation, rule, threshold, \
eligibility criterion or named risk group in this document.
- `timeliness`: "yes" if the passages show this paper as the first or only evidence of its kind \
(e.g. "the first study to show", "emerging evidence", "a recent study"), "no" if it is one of an \
established body of evidence, "unclear" otherwise.
- `claim`: the single sentence of the document that the citation supports, copied exactly, \
character for character, from a passage. Empty string if location is reference_list_only or \
not_determinable.

A passage that is only a reference-list entry (authors, title, journal) shows no in-text use: \
code the paper reference_list_only and leave the claim empty, unless another passage shows its use. \
Never compose or paraphrase a claim; if no sentence in the passages is supported by the citation, \
use not_determinable.

Return one entry per paper key given, in the same order."""

_CITATION = {
    "type": "object",
    "properties": {
        "paper": {"type": "string", "description": "the paper key, e.g. P1"},
        "location": {"type": "array", "items": {"type": "string", "enum": list(LOCATIONS)}},
        "role": {"type": "string", "enum": list(ROLES)},
        "actionable": {"type": "boolean"},
        "timeliness": {"type": "string", "enum": list(TIMELINESS)},
        "claim": {"type": "string"},
    },
    "required": ["paper", "location", "role", "actionable", "timeliness", "claim"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {
        "instrument": {"type": "string", "enum": list(INSTRUMENTS)},
        "citations": {"type": "array", "items": _CITATION},
    },
    "required": ["instrument", "citations"],
    "additionalProperties": False,
}

# =============================================================================
# Coders and prices
# =============================================================================
#: Two coders on different models so their errors are less likely to be shared. The second
#: coder never sees the first coder's labels: it receives the same prompt, restricted to the
#: sampled links.
CODERS = {
    "primary": {"model": "claude-opus-5-5", "effort": "medium"},
    "second": {"model": "claude-sonnet-5-5", "effort": "medium"},
}
#: $ per million tokens (input, output), list prices on 2026-11-03. Used for the estimate and
#: for costing the cached usage; check before quoting.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0),
          "claude-opus-4-8": (5.0, 25.0), "claude-sonnet-5": (2.0, 10.0)}
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_TOKENS = 16000
#: Opening of the document shown to the model (characters), for `instrument`.
OPENING = 2500
#: Output tokens assumed per document and per link, for the offline estimate (thinking included).
EST_OUT_DOC, EST_OUT_LINK = 600, 250
ALLOW_ENV = "UKB_ALLOW_POLICY_CODING"
BLOCK_ENV = "UKB_BLOCK_KEYED_APIS"


# =============================================================================
# Units: what one request contains
# =============================================================================
def _passages(value) -> list[dict]:
    if isinstance(value, str):
        return json.loads(value)
    return list(value) if value is not None else []


def build_units(passages: pd.DataFrame, meta: pd.DataFrame, docs: pd.DataFrame,
                texts: dict) -> list[dict]:
    """One unit per policy document with a text: its metadata, opening, and one entry per cited
    UK Biobank paper (Layer 1's passages and reference entry). Paper keys P1.. follow paper id
    order, so a unit is deterministic."""
    meta = meta.set_index("id")
    docs = docs.drop_duplicates("id").set_index("id")
    units = []
    for policy_id, group in passages.groupby("policy_id", sort=True):
        if policy_id not in texts:
            continue
        doc = docs.loc[policy_id] if policy_id in docs.index else {}
        papers = []
        for i, row in enumerate(group.sort_values("paper_id").itertuples(index=False), start=1):
            m = meta.loc[row.paper_id] if row.paper_id in meta.index else {}
            papers.append({
                "key": f"P{i}", "paper_id": row.paper_id,
                "title": _clean(m.get("title")), "year": _int(m.get("year")),
                "first_author": _clean(m.get("surname")),
                "ref_entry": _clean(getattr(row, "ref_entry", None)),
                "method": row.method,
                "passages": [{"page": p["page"], "via": p["via"], "text": p["text"]}
                             for p in _passages(row.passages)],
            })
        opening = re.sub(r"\s+", " ", L1.normalise(texts[policy_id]).replace("\f", " "))[:OPENING]
        units.append({
            "policy_id": policy_id,
            "title": _clean(doc.get("title")), "publisher": _clean(doc.get("publisher_short")),
            "year": _int(doc.get("year")), "genre": _clean(doc.get("genre")),
            "opening": opening.strip(), "papers": papers,
        })
    return units


def _clean(v):
    return None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)


def _int(v):
    try:
        return None if v is None or pd.isna(v) else int(v)
    except (TypeError, ValueError):
        return None


def restrict(units: list[dict], keep: set[tuple[str, str]]) -> list[dict]:
    """The same units with only the (policy_id, paper_id) links in `keep`; keys renumbered."""
    out = []
    for u in units:
        papers = [p for p in u["papers"] if (u["policy_id"], p["paper_id"]) in keep]
        if papers:
            papers = [{**p, "key": f"P{i}"} for i, p in enumerate(papers, start=1)]
            out.append({**u, "papers": papers})
    return out


def render_prompt(unit: dict) -> str:
    """The user message for one unit."""
    head = [f"Document: {unit['title']}",
            f"Publisher: {unit['publisher']} · Year: {unit['year']}",
            "", "Opening text:", unit["opening"] or "(none)", ""]
    for p in unit["papers"]:
        head += [f"=== {p['key']}: {p['title']} ({p['first_author']}, {p['year']})",
                 f"Reference entry: {p['ref_entry'] or '(not found in the document)'}"]
        if not p["passages"]:
            head.append("No passages found.")
        for j, s in enumerate(p["passages"], start=1):
            head.append(f"[passage {j}, page {s['page']}, found by {s['via']}]")
            head.append(s["text"])
        head.append("")
    head.append("Paper keys to code, in order: " + ", ".join(p["key"] for p in unit["papers"]))
    return "\n".join(head)


def unit_hash(unit: dict, coder: str) -> str:
    """Changes whenever anything that determines the answer changes."""
    spec = CODERS[coder]
    blob = json.dumps([SYSTEM_PROMPT, SCHEMA, spec, render_prompt(unit)], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def write_units(units: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for u in units:
            fh.write(json.dumps(u, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue          # a torn last line from an interrupted run
    return rows


# =============================================================================
# Cost
# =============================================================================
def estimate_cost(units: list[dict], coder: str = "primary") -> dict:
    """Offline estimate (no API call): ~4 characters per input token, assumed output length.
    The pilot replaces this with measured usage."""
    model = CODERS[coder]["model"]
    p_in, p_out = PRICES[model]
    tok_in = sum((len(SYSTEM_PROMPT) + len(json.dumps(SCHEMA)) + len(render_prompt(u))) / 4 for u in units)
    tok_out = sum(EST_OUT_DOC + EST_OUT_LINK * len(u["papers"]) for u in units)
    return {"coder": coder, "model": model, "documents": len(units),
            "links": sum(len(u["papers"]) for u in units),
            "input_tokens": int(tok_in), "output_tokens": int(tok_out),
            "usd": round(tok_in / 1e6 * p_in + tok_out / 1e6 * p_out, 2)}


def measured_cost(records: list[dict]) -> dict:
    """Cost of what is in a cache, from the usage the API reported."""
    tok_in = tok_out = usd = 0.0
    for r in records:
        u = r.get("usage") or {}
        p_in, p_out = PRICES.get(r.get("served_by") or r.get("model"), (float("nan"),) * 2)
        i = u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) \
            + 0.1 * u.get("cache_read_input_tokens", 0)
        o = u.get("output_tokens", 0)
        tok_in, tok_out, usd = tok_in + i, tok_out + o, usd + i / 1e6 * p_in + o / 1e6 * p_out
    n = max(len(records), 1)
    return {"documents": len(records), "input_tokens": int(tok_in), "output_tokens": int(tok_out),
            "usd": round(usd, 4), "usd_per_document": round(usd / n, 4)}


# =============================================================================
# Calling the model
# =============================================================================
class IncompleteCoding(RuntimeError):
    """Some units failed. Paid results are already cached; re-running bills only the rest."""


def _gate(allow_api: bool) -> None:
    if os.environ.get(BLOCK_ENV):
        raise PermissionError(f"{BLOCK_ENV} is set: keyed APIs are blocked in this run.")
    if not (allow_api and os.environ.get(ALLOW_ENV) == "1"):
        raise PermissionError(f"API coding needs allow_api=True and {ALLOW_ENV}=1 (API gate).")


def call_model(client, unit: dict, coder: str) -> dict:
    """One request. Returns the parsed payload plus what is needed to cost and audit it."""
    spec = CODERS[coder]
    response = client.beta.messages.create(
        model=spec["model"],
        max_tokens=MAX_TOKENS,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": render_prompt(unit)}],
        output_config={"effort": spec["effort"],
                       "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    if response.stop_reason == "refusal":
        detail = getattr(response, "stop_details", None)
        raise RuntimeError(f"refused (category={getattr(detail, 'category', None)})")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("output truncated at max_tokens")
    text = [b.text for b in response.content if b.type == "text"][-1]
    usage = response.usage
    return {"payload": json.loads(text), "served_by": response.model,
            "usage": {k: getattr(usage, k, 0) or 0 for k in
                      ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                       "cache_read_input_tokens")}}


def code_units(units: list[dict], coder: str, cache_path: Path, *, allow_api: bool = False,
               client=None, workers: int = 4, limit: int | None = None) -> dict:
    """Code every unit not already cached under its current hash.

    Without permission this only reports what is cached and what is missing; it never calls
    the API. With permission it codes the missing units (the first `limit`, for a pilot),
    appending each result to the cache, fsynced, as it arrives."""
    cached = {(r["policy_id"], r["hash"]) for r in read_jsonl(cache_path)}
    todo = [u for u in units if (u["policy_id"], unit_hash(u, coder)) not in cached]
    status = {"coder": coder, "units": len(units), "cached": len(units) - len(todo), "todo": len(todo)}
    if not todo or not allow_api:
        return status
    _gate(allow_api)
    todo = todo[:limit] if limit else todo
    if client is None:
        import anthropic
        client = anthropic.Anthropic()          # credentials from the environment only
        if not (getattr(client, "api_key", None) or getattr(client, "auth_token", None)):
            raise PermissionError("No Anthropic credential in this shell: export ANTHROPIC_API_KEY "
                                  "(e.g. in ~/.zshrc, then `source ~/.zshrc`). Nothing was sent.")
    lock, failed = threading.Lock(), []
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(call_model, client, u, coder): u for u in todo}
        for fut in as_completed(futures):
            u = futures[fut]
            try:
                out = fut.result()
            except Exception as exc:          # noqa: BLE001 — recorded, then raised below
                failed.append((u["policy_id"], f"{type(exc).__name__}: {str(exc)[:200]}"))
                continue
            rec = {"policy_id": u["policy_id"], "hash": unit_hash(u, coder), "coder": coder,
                   "model": CODERS[coder]["model"], **out}
            with lock, cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
    status["coded_now"] = len(todo) - len(failed)
    if failed:
        raise IncompleteCoding(f"{len(failed)} of {len(todo)} units failed; first: {failed[0]}")
    return status


# =============================================================================
# From the cache to a table, with the automatic checks
# =============================================================================
def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", L1._lower(L1.normalise(s or ""))).strip()


def claim_in_passages(claim: str, passages: list[dict], opening: str = "") -> bool:
    """The claim, ignoring case, accents, punctuation and spacing, is inside a passage."""
    c = _squash(claim)
    return bool(c) and any(c in _squash(p["text"]) for p in passages) or (bool(c) and c in _squash(opening))


def coded_table(units: list[dict], cache_path: Path, coder: str) -> pd.DataFrame:
    """One row per (policy_id, paper_id) coded under the units' current hashes, with checks.

    `problems` lists every failed check: missing (no answer for the paper), unknown_key,
    claim_not_verbatim, location_mixed (an exclusive label combined with others), claim_missing
    (a used citation without a claim) and claim_unexpected (a claim for an unused one)."""
    latest = {}
    for r in read_jsonl(cache_path):
        latest[(r["policy_id"], r["hash"])] = r
    rows = []
    for u in units:
        rec = latest.get((u["policy_id"], unit_hash(u, coder)))
        if rec is None:
            continue
        by_key = {}
        for c in rec["payload"].get("citations", []):
            by_key.setdefault(c.get("paper"), c)
        known = {p["key"] for p in u["papers"]}
        unknown = sorted(k for k in by_key if k not in known)
        for p in u["papers"]:
            c = by_key.get(p["key"])
            row = {"policy_id": u["policy_id"], "paper_id": p["paper_id"], "coder": coder,
                   "served_by": rec.get("served_by"), "instrument": rec["payload"].get("instrument"),
                   "layer1_method": p["method"], "problems": []}
            if unknown:
                row["problems"].append("unknown_key")
            if c is None:
                row["problems"].append("missing")
                rows.append(row)
                continue
            loc = sorted(set(c["location"]))
            unused = bool(set(loc) & {"reference_list_only", "not_determinable"})
            if unused and len(loc) > 1:
                row["problems"].append("location_mixed")
            if not unused and not c["claim"].strip():
                row["problems"].append("claim_missing")
            if unused and c["claim"].strip():
                row["problems"].append("claim_unexpected")
            if c["claim"].strip() and not claim_in_passages(c["claim"], p["passages"], u["opening"]):
                row["problems"].append("claim_not_verbatim")
            row.update(location=loc, role=c["role"], actionable=bool(c["actionable"]),
                       timeliness=c["timeliness"], claim=c["claim"], used_in_text=not unused,
                       weak_route=p["method"] in ("keyword", "none"))
            rows.append(row)
    frame = pd.DataFrame(rows)
    if len(frame):
        frame["ok"] = frame["problems"].map(len).eq(0)
    return frame


def analysable(coded: pd.DataFrame) -> pd.DataFrame:
    """The table the analysis counts: a link that fails any check is not trusted, so it is
    demoted to `not_determinable` (location and role), not used in text, not actionable. The
    model's own labels stay in `raw_*` columns for audit. The pilot showed why: both failures
    were real errors (a claim composed from a reference entry; a guessed location)."""
    out = coded.copy()
    bad = ~out["ok"]
    for col in ("location", "role", "actionable", "used_in_text"):
        out["raw_" + col] = out[col]
    out.loc[bad, "location"] = pd.Series([["not_determinable"]] * int(bad.sum()), index=out.index[bad],
                                         dtype=object)
    out.loc[bad, "role"] = "not_determinable"
    out.loc[bad, ["actionable", "used_in_text"]] = False
    return out


def check_summary(coded: pd.DataFrame) -> pd.DataFrame:
    """How often each automatic check fails."""
    counts = pd.Series([p for ps in coded["problems"] for p in ps], dtype=object).value_counts()
    out = counts.rename_axis("check").reset_index(name="links")
    out["share"] = out["links"] / len(coded)
    return pd.concat([out, pd.DataFrame([{"check": "all checks passed",
                                          "links": int(coded["ok"].sum()),
                                          "share": coded["ok"].mean()}])], ignore_index=True)


# =============================================================================
# The second coder: sample and agreement
# =============================================================================
def validation_sample(passages: pd.DataFrame, n: int = 100, strata=("genre", "route"),
                      seed: int = 2026) -> set[tuple[str, str]]:
    """A stratified sample of links, proportional with at least one per stratum.
    `route` = the Layer-1 route grouped into marker / keyword / none."""
    frame = passages[["policy_id", "paper_id", "genre", "method"]].copy()
    frame["route"] = frame["method"].map(lambda m: m if m in ("keyword", "none") else "marker")
    frame = frame.sort_values(["policy_id", "paper_id"]).reset_index(drop=True)
    rng = random.Random(seed)
    picked = []
    for _, g in frame.groupby(list(strata), sort=True, dropna=False):
        k = max(1, round(n * len(g) / len(frame)))
        idx = list(g.index)
        rng.shuffle(idx)
        picked += idx[:k]
    rng.shuffle(picked)
    picked = picked[:n] if len(picked) > n else picked
    return {(frame.at[i, "policy_id"], frame.at[i, "paper_id"]) for i in picked}


def cohen_kappa(a, b) -> float:
    """Cohen's kappa for two equal-length label sequences (nan if undefined)."""
    a, b = list(a), list(b)
    if not a:
        return float("nan")
    labels = sorted(set(a) | set(b), key=str)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def agreement(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """Per field: links compared, raw agreement and kappa. Location (multi-label) is compared
    per label (present / absent) and as the mean Jaccard overlap; instrument per document."""
    keys = ["policy_id", "paper_id"]
    m = first.dropna(subset=["role"]).merge(second.dropna(subset=["role"]), on=keys, suffixes=("_1", "_2"))
    rows = []

    def add(field, a, b):
        a, b = list(a), list(b)
        rows.append({"field": field, "n": len(a),
                     "agreement": (sum(x == y for x, y in zip(a, b)) / len(a)) if a else float("nan"),
                     "kappa": cohen_kappa(a, b)})

    for f in ("role", "actionable", "timeliness", "used_in_text"):
        add(f, m[f + "_1"], m[f + "_2"])
    for label in LOCATIONS:
        add(f"location: {label}", m["location_1"].map(lambda v: label in v),
            m["location_2"].map(lambda v: label in v))
    jac = [len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(m["location_1"], m["location_2"])]
    rows.append({"field": "location (mean Jaccard)", "n": len(jac),
                 "agreement": sum(jac) / len(jac) if jac else float("nan"), "kappa": float("nan")})
    d = m.drop_duplicates("policy_id")
    add("instrument (per document)", d["instrument_1"], d["instrument_2"])
    return pd.DataFrame(rows)


# =============================================================================
# CLI: the pilot and the full run happen here, never inside the notebook
# =============================================================================
def main(argv=None) -> None:
    import argparse
    from utils import shared_paths as P

    ap = argparse.ArgumentParser(description="Layer 2 policy coding (billed; API gate applies).")
    ap.add_argument("--coder", choices=list(CODERS), default="primary")
    ap.add_argument("--limit", type=int, help="code at most this many uncached documents (pilot)")
    ap.add_argument("--sample", action="store_true", help="only the second-coder sample links")
    ap.add_argument("--allow-api", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    units = read_jsonl(P.POLICY_CODING / ("units_sample.jsonl" if args.sample else "units.jsonl"))
    if not units:
        raise SystemExit("No units: run the notebook's E5 cell first (it writes units*.jsonl).")
    cache = P.POLICY_CODING / f"{args.coder}.jsonl"
    print(estimate_cost(units, args.coder))
    status = code_units(units, args.coder, cache, allow_api=args.allow_api,
                        workers=args.workers, limit=args.limit)
    print(status)
    print("measured:", measured_cost(read_jsonl(cache)))


if __name__ == "__main__":
    main()
