"""Full-text evidence for the A3 human review: where each sampled paper mentions a biobank.

Why: every stage-03 search hit mentions a biobank somewhere in its full text (each search
term names one), but the broad terms (`"biobank" AND "UK"`) can match a UK affiliation plus
a cited UK Biobank paper. Reviewers of the `no_mention` stratum otherwise have to open each
paper and hunt for the mention. This script finds the open-access full text in Europe PMC
(public REST API, keyless; only DOIs are sent) and lists every sentence that mentions a
biobank, labelled with the section it sits in (Methods, Data availability, References, ...).

It does NOT decide anything: the reviewer does. `where` summarises the evidence:
    methods      UK Biobank named in Methods / Data availability / Materials
    body         named in the body, but not in a Methods-type section
    back_only    named only in acknowledgements, funding or references
    other_biobank  a biobank is mentioned, but never UK Biobank
    none         full text found, but no biobank mention (the hit came from elsewhere,
                 e.g. supplementary material Dimensions indexed)
    no_fulltext  no open full text in Europe PMC (open the DOI)

Input:  data/validation/human_review_sample_100.csv (sample_human_review.py)
Output: data/validation/human_review_sample_100_fulltext.json   {id: evidence}

Run:  PYTHONPATH=src python src/data_creation/04_llm_tagging/fulltext_evidence.py [--refresh]
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "data/validation/human_review_sample_100.csv"
OUT = ROOT / "data/validation/human_review_sample_100_fulltext.json"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
HEADERS = {"User-Agent": "ukb-corpus-audit/1.0 (research script)"}

UKB = re.compile(r"u\.?\s?k\.?[\s-]*bio[\s-]*bank|united[\s-]+kingdom[\s-]+bio[\s-]*bank|\bukbb?\b|\bukbiobank\b", re.I)
ANY_BIOBANK = re.compile(r"bio[\s-]?bank", re.I)
SECTION_KIND = [
    ("data_availability", re.compile(r"data (availab|access|sharing)|availability of data|code availab|data and code", re.I)),
    ("methods", re.compile(r"method|material|participant|population|data ?source|study (design|sample|cohort)|cohort|subjects|datasets?\b|samples?\b|statistical analys|phenotyp|genotyp|exposure|outcome", re.I)),
    ("results", re.compile(r"result", re.I)),
    ("discussion", re.compile(r"discussion|conclusion|limitation", re.I)),
    ("introduction", re.compile(r"introduction|background", re.I)),
    ("acknowledgements", re.compile(r"acknowledg", re.I)),
    ("funding", re.compile(r"funding|financial|grant", re.I)),
]
MAX_PER_SECTION, MAX_SNIPPETS = 3, 10


def get(url: str, *, json_body=False, retries=3):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=40) as r:
                data = r.read()
            return json.loads(data) if json_body else data
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 * (attempt + 1))
    return None


def find_pmcid(doi: str) -> tuple[str | None, dict]:
    q = urllib.parse.quote(f'DOI:"{doi}"')
    res = get(f"{EPMC}/search?query={q}&format=json&resultType=lite&pageSize=5", json_body=True) or {}
    hits = (res.get("resultList") or {}).get("result") or []
    for h in hits:
        if h.get("pmcid"):
            return h["pmcid"], h
    return None, (hits[0] if hits else {})


def text_of(el) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def kind_of(title: str, default: str) -> str:
    for kind, pattern in SECTION_KIND:
        if pattern.search(title or ""):
            return kind
    return default


def sentences(text: str):
    return re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", text)


def walk_sections(root):
    """(kind, section title, paragraph text) for body sections, back matter and references."""
    body = root.find(".//body")
    if body is not None:
        def rec(sec, inherited):
            title_el = sec.find("title")
            title = text_of(title_el) if title_el is not None else ""
            kind = kind_of(title, inherited)
            for child in sec:
                if child.tag == "sec":
                    yield from rec(child, kind)
                elif child.tag in ("p", "list", "table-wrap", "boxed-text", "disp-quote"):
                    yield kind, title, text_of(child)
        for child in body:
            if child.tag == "sec":
                yield from rec(child, "other")
            elif child.tag == "p":
                yield "other", "", text_of(child)
    back = root.find(".//back")
    if back is not None:
        for el in back.iter():
            if el.tag == "ack":
                yield "acknowledgements", "Acknowledgements", text_of(el)
            elif el.tag in ("sec", "fn-group", "notes") and el.find("title") is not None:
                title = text_of(el.find("title"))
                yield kind_of(title, "back_other"), title, text_of(el)
            elif el.tag == "ref":
                yield "references", "References", text_of(el)
    for el in root.iter():           # declarations some publishers put in front matter
        if el.tag in ("fn", "custom-meta") and ANY_BIOBANK.search(text_of(el) or ""):
            if re.search(r"availab", text_of(el), re.I):
                yield "data_availability", "Data availability (front matter)", text_of(el)


def evidence_from_xml(xml: bytes) -> dict:
    root = ET.fromstring(xml)
    counts, snippets, seen = {}, [], set()
    named_kinds, any_kinds = set(), set()
    for kind, title, para in walk_sections(root):
        if not para or not ANY_BIOBANK.search(para) and not UKB.search(para):
            continue
        parts = [para] if kind == "references" else sentences(para)
        for s in parts:
            names_ukb = bool(UKB.search(s))
            if not names_ukb and not ANY_BIOBANK.search(s):
                continue
            any_kinds.add(kind)
            if names_ukb:
                named_kinds.add(kind)
            counts[kind] = counts.get(kind, 0) + 1
            key = (kind, s[:120])
            if key in seen or sum(1 for x in snippets if x["kind"] == kind) >= MAX_PER_SECTION:
                continue
            seen.add(key)
            snippets.append({"kind": kind, "section": title[:80], "ukb": names_ukb,
                             "text": s if len(s) <= 420 else s[:420] + "…"})
    order = {"methods": 0, "data_availability": 1, "results": 2, "other": 3, "introduction": 4,
             "discussion": 5, "back_other": 6, "funding": 7, "acknowledgements": 8, "references": 9}
    snippets.sort(key=lambda x: (not x["ukb"], order.get(x["kind"], 5)))
    if named_kinds & {"methods", "data_availability"}:
        where = "methods"
    elif named_kinds - {"acknowledgements", "funding", "references", "back_other"}:
        where = "body"
    elif named_kinds:
        where = "back_only"
    elif any_kinds:
        where = "other_biobank"
    else:
        where = "none"
    return {"where": where, "counts": counts, "snippets": snippets[:MAX_SNIPPETS]}


def evidence_for(doi: str) -> dict:
    rec = {"source": "europepmc", "pmcid": None, "where": "no_fulltext", "counts": {}, "snippets": []}
    if not doi:
        return rec
    pmcid, hit = find_pmcid(doi)
    rec["pmcid"] = pmcid
    rec["open_access"] = hit.get("isOpenAccess") == "Y"
    if pmcid:
        xml = get(f"{EPMC}/{pmcid}/fullTextXML")
        if xml:
            try:
                rec.update(evidence_from_xml(xml))
            except ET.ParseError:
                rec["where"] = "no_fulltext"
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", type=Path, default=SAMPLE)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--refresh", action="store_true", help="re-fetch papers already in the output")
    ap.add_argument("--workers", type=int, default=6, help="papers fetched at once (Europe PMC is slow)")
    args = ap.parse_args(argv)
    sample = pd.read_csv(args.sample, dtype=str)
    done = json.loads(args.out.read_text()) if args.out.is_file() and not args.refresh else {}
    todo = [row for row in sample.itertuples(index=False) if row.id not in done]
    # Europe PMC answers slowly (20-40 s a call), so a few papers are fetched at once; the
    # file is rewritten after each paper, so an interrupted run resumes.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evidence_for, row.doi if isinstance(row.doi, str) else ""): row for row in todo}
        for i, future in enumerate(as_completed(futures), 1):
            row, rec = futures[future], future.result()
            done[row.id] = rec
            print(f"{i:3d}/{len(todo)} {row.stratum:10s} {row.id:16s} {rec['pmcid'] or '-':12s} {rec['where']}", flush=True)
            args.out.write_text(json.dumps(done, indent=1, ensure_ascii=False))
    where = pd.Series({k: v["where"] for k, v in done.items()})
    strata = sample.set_index("id")["stratum"]
    print(pd.crosstab(strata.reindex(where.index), where))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
