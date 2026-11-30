"""Stage 11 — which corpus records are versions of one work, and what each work carries.

WHY
---
The corpus is built by COLLECTING (stage 10: every showcase match, every three-model search
hit, every record a version link points to) and only then LINKING. Nothing is dropped or
merged: a preprint, its journal article, a conference abstract of the same study and a
second Dimensions record under the same DOI all stay as rows with their own endpoint links
and citations, exactly as Dimensions delivered them (requirement R3). This module adds the
`work__*` columns that say which rows belong together, which one stands for the work, and
what the work carries when every version is counted once.

THE RULES (V1)
--------------
D1  identity: the same DOI, PMID, PMCID or arXiv id, or a versioned-DOI stem (F1000-family
    `.1/.2`, Research Square `/v1../vN`, Preprints.org `.v1`, eLife reviewed preprints
    `.1/.2` with their version of record) — accepted.
D2  Dimensions' own link: a record's `resulting_publication_doi` equals another record's
    DOI, whatever that record's type (so bioRxiv -> eLife "reviewed preprint" chains are
    followed) — accepted; a title that differs or a negative lag is noted, not reviewed.
D3  title + authors, for a preprint or a conference abstract against the other records:
    identical normalised title with author lists that agree -> accepted; title token
    Jaccard >= 0.80 with BOTH author lists present and surname Jaccard >= 0.50 -> accepted.
    Author lists that are present and disagree -> no pair. Everything in between goes to
    the review queue (borderline), and so does a paper dated more than 30 days before its
    preprint and a title match that contradicts the record's own D2 link. Two non-preprint,
    non-abstract records sharing a title (co-publication or a duplicate record) are always
    borderline. Errata never join by title. One best candidate per record, ordered as the
    preprint check ordered them: highest author overlap, then smallest date gap, then id.

REVISIONS 2026-11-30 (D59 amendment; from the audit of all 440 accepted fuzzy pairs)
    "Conference abstract" is the shared test of `data_creation_publication_types`: typed
    CONFERENCE_ABSTRACT, ISMRM (DOI 10.58530), Proc Nutr Soc meeting (OCE) issues, venues
    named "... Conference Abstracts" — so untyped abstracts are matched to their papers and
    rank below them.
R1  two preprints or two abstracts whose titles pass the fuzzy rule but swap a content
    word (`content_substitution`: spelling, plurals, joins, typos, numbers and codes
    ignored) are borderline, not linked — a same-lab series (breast / prostate PRS
    screening; AF-related bleeding / strokes). It caught 4/4 false merges, 3 true ones
    go to review.
R2  an identical title of >= 8 tokens whose author lists disagree is borderline, not
    dropped (Dimensions lists a consortium on some versions: Regeneron preprint/paper
    pairs scored author overlap 0).
R3  two published (non-preprint, non-abstract) records with title Jaccard >= 0.80 and
    agreeing authors are borderline (`D3_title_nonpreprint_fuzzy`): duplicate records
    whose titles differ slightly. Never linked automatically.

Borderline pairs are NOT linked until a reviewer accepts them in the decisions file
(`P.VERSION_REVIEW_DECISIONS`); a reviewer can also reject an accepted pair.

THE WORK (V2)
-------------
Accepted pairs are joined by union-find. The canonical record — the one row per work that
analyses count — is chosen by: article > proceeding / chapter / monograph / other >
conference abstract > preprint that is a D2 target (an eLife reviewed preprint) > other
preprint; ties by: on the showcase, has a PMID, earliest date, lowest id.

The rules and thresholds are the ones `src/data_check/preprint_sensitivity/
preprint_sensitivity.ipynb` measured (title 0.80, authors 0.50, TF-IDF 0.50 as a candidate
filter only); author matching treats a missing list as unknown and tolerates swapped
surname/given-name fields and initials, as that notebook learned to.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from utils.data_creation_publication_types import abstract_reason

TITLE_JACCARD = 0.80
TITLE_JACCARD_REVIEW = 0.70
AUTHOR_JACCARD = 0.50
TFIDF_CANDIDATE_COSINE = 0.50
#: D3 never acts on a title shorter than this ("Correction", "Reply", "Editorial").
MIN_TITLE_TOKENS = 4
#: A paper dated more than this many days BEFORE its preprint is reviewed, not linked.
NEGATIVE_LAG_DAYS = 30

ENDPOINTS = ("clinical_trials", "patents", "policy_documents", "grants", "datasets")
ACCEPTED = frozenset({"accepted", "accepted_by_review"})

#: Identical titles at least this long are reviewed, not dropped, when the author lists
#: disagree (R2): Dimensions sometimes lists a consortium instead of the preprint's authors.
IDENTICAL_TITLE_MIN_TOKENS = 8

#: The publication columns V1 reads.
ATTRIBUTE_COLUMNS = ("id", "type", "document_type", "doi", "resulting_publication_doi",
                     "pmid", "pmcid", "arxiv_id", "title", "authors", "date", "source_title")
#: Read when present (older inputs and the parity test lack them): `issue` feeds the
#: abstract test (Proc Nutr Soc meeting issues).
OPTIONAL_ATTRIBUTE_COLUMNS = ("issue",)

# =============================================================================
# NORMALISERS
# =============================================================================
_DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)", re.IGNORECASE)
_VERSIONED_DOI = (
    re.compile(r"^(10\.12688/.+)\.\d+$"),                 # F1000Research, Wellcome/Gates Open Research
    re.compile(r"^(10\.21203/rs\.3\.rs-\d+)/v\d+$"),      # Research Square
    re.compile(r"^(10\.20944/preprints\d+\.\d+)\.v\d+$"),  # Preprints.org
    # eLife: the version of record IS the stem and its reviewed preprints are .1, .2, ...;
    # three-digit suffixes (.001) are figure/component DOIs, not versions
    re.compile(r"^(10\.7554/elife\.\d+)(?:\.\d{1,2})?$"),
)


def _text(value) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    return text if text and text.lower() not in {"none", "nan", "null"} else None


def norm_doi(value) -> str | None:
    text = _text(value)
    if text is None:
        return None
    text = _DOI_PREFIX.sub("", text.lower()).strip().rstrip(".")
    return text or None


def norm_pmid(value) -> str | None:
    text = _text(value)
    if text is None:
        return None
    text = re.sub(r"\.0$", "", re.sub(r"^(?:pmid|pubmed)\s*:?\s*", "", text.lower()))
    match = re.search(r"\d+", text)
    if match is None:
        return None
    return match.group(0).lstrip("0") or None


def norm_pmcid(value) -> str | None:
    text = _text(value)
    if text is None:
        return None
    text = re.sub(r"^pmcid\s*:?\s*", "", text.lower()).replace(" ", "")
    return text if re.fullmatch(r"pmc\d+", text) else None


def norm_arxiv(value) -> str | None:
    text = _text(value)
    if text is None:
        return None
    text = re.sub(r"^(?:https?://arxiv\.org/(?:abs|pdf)/|arxiv\s*:\s*)", "", text.lower())
    text = re.sub(r"(?:\.pdf)?$", "", text)
    return re.sub(r"v\d+$", "", text) or None


def doi_stem(doi_n: str | None) -> str | None:
    """The DOI with its version suffix removed, for the publishers that mint one per version."""
    if not doi_n:
        return None
    for pattern in _VERSIONED_DOI:
        match = pattern.match(doi_n)
        if match:
            return match.group(1)
    return None


def norm_title(value) -> str:
    text = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode()
    text = re.sub(r"<[^>]+>", " ", text.lower())
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _json(value):
    if isinstance(value, (list, dict)):
        return value
    text = _text(value)
    if text is None:
        return None
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def server_name(source_title) -> str:
    record = _json(source_title)
    if not isinstance(record, dict):
        return ""
    return record.get("title") or ""


# =============================================================================
# AUTHORS
# =============================================================================
def _surname(author) -> str:
    return norm_title(author.get("last_name")) if isinstance(author, dict) else ""


def _given(author) -> str:
    return norm_title(author.get("first_name")) if isinstance(author, dict) else ""


def _initials(name: str) -> str:
    return "".join(t[0] for t in name.split())


def _compatible(x: str, y: str) -> bool:
    """Given names agree: equal, or one is the other's initials ("nj" vs "nicholas j")."""
    return bool(x) and bool(y) and (x == y or x.replace(" ", "") in (_initials(y), y.replace(" ", ""))
                                    or y.replace(" ", "") == _initials(x))


def _same_author(a: tuple, b: tuple) -> bool:
    """a, b = (surname, given). Dimensions sometimes swaps the two fields or stores the
    initials as the surname, so a swapped match counts when the other half is compatible."""
    return bool(a[0]) and (a[0] == b[0] or (a[0] == b[1] and _compatible(a[1], b[0])))


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else float("nan")


def author_overlap(a: Mapping, b: Mapping) -> tuple[float, bool]:
    """Surname-set Jaccard counting swapped / initials-only fields as a match, and whether
    the first authors match. NaN when either author list is missing — unknown, not a
    disagreement."""
    if not a["surnames"] or not b["surnames"]:
        return float("nan"), False
    shared = set(a["surnames"] & b["surnames"])
    by_given: dict[str, list] = {}
    for name in b["names"]:
        by_given.setdefault(name[1], []).append(name)
    for name in a["names"]:
        if name[0] not in shared and any(_same_author(name, other) or _same_author(other, name)
                                         for other in by_given.get(name[0], [])):
            shared.add(name[0])
    m = min(len(shared), len(a["surnames"]), len(b["surnames"]))
    j = m / (len(a["surnames"]) + len(b["surnames"]) - m)
    first = bool(a["names"]) and bool(b["names"]) and (
        _same_author(a["names"][0], b["names"][0]) or _same_author(b["names"][0], a["names"][0]))
    return j, first


# =============================================================================
# RECORD ATTRIBUTES
# =============================================================================
def record_attributes(frame: pd.DataFrame) -> dict[str, dict]:
    """id -> the normalised keys V1 and V2 compare. `frame` holds ATTRIBUTE_COLUMNS
    (authors as JSON text or parsed lists) and, optionally, `source__showcase`."""
    missing = [c for c in ATTRIBUTE_COLUMNS if c not in frame.columns]
    if missing:
        raise KeyError(f"version linking needs the publication columns {missing}")
    if frame["id"].duplicated().any():
        raise ValueError("version linking needs one row per Dimensions id")
    dates = pd.to_datetime(frame["date"], errors="coerce")
    on_showcase = (frame["source__showcase"].fillna(False).astype(bool)
                   if "source__showcase" in frame else pd.Series(False, index=frame.index))
    out: dict[str, dict] = {}
    for i, row in enumerate(frame.itertuples(index=False)):
        r = row._asdict()
        authors = _json(r["authors"]) or []
        authors = authors if isinstance(authors, list) else []
        names = tuple((_surname(x), _given(x)) for x in authors if _surname(x) or _given(x))
        title_n = norm_title(r["title"])
        doc = str(r["document_type"] or "").upper()
        doi_n = norm_doi(r["doi"])
        server = server_name(r["source_title"])
        is_preprint = str(r["type"] or "") == "preprint"
        out[r["id"]] = {
            "id": r["id"],
            "type": str(r["type"] or ""),
            "document_type": doc,
            "is_preprint": is_preprint,
            # the shared abstract test (D61): typed abstracts, ISMRM, Proc Nutr Soc meeting
            # issues, "... Conference Abstracts" venues; a preprint is never an abstract
            "is_abstract": not is_preprint and abstract_reason(doc, doi_n, r.get("issue"), server) is not None,
            "is_erratum": doc == "CORRECTION_ERRATUM",
            "doi_n": doi_n,
            "result_doi_n": norm_doi(r["resulting_publication_doi"]),
            "pmid_n": norm_pmid(r["pmid"]),
            "pmcid_n": norm_pmcid(r["pmcid"]),
            "arxiv_n": norm_arxiv(r["arxiv_id"]),
            "stem": doi_stem(doi_n),
            "title_n": title_n,
            "title_tokens": frozenset(title_n.split()),
            "surnames": frozenset(s for s, _ in names if s),
            "names": names,
            "date": dates.iloc[i],
            "server": server,
            "on_showcase": bool(on_showcase.iloc[i]),
        }
    return out


def describe_pair(a: Mapping, b: Mapping) -> dict:
    author_j, first = author_overlap(a, b)
    lag = ((b["date"] - a["date"]).days
           if pd.notna(a["date"]) and pd.notna(b["date"]) else None)
    return {
        "title_jaccard": jaccard(a["title_tokens"], b["title_tokens"]),
        "author_jaccard": author_j,
        "first_author_match": first,
        "authors_known": bool(a["surnames"]) and bool(b["surnames"]),
        "authors_agree": first or (author_j >= AUTHOR_JACCARD),
        "lag_days": lag,
    }


# =============================================================================
# R1 — DO TWO SIMILAR TITLES SWAP A CONTENT WORD?
# =============================================================================
# A same-lab series ("Precision BREAST / PROSTATE cancer screening with a polygenic risk
# score"; AF-related BLEEDING / STROKES and mortality) passes the fuzzy title rule with the
# same authors. Retitling happens between a preprint or an abstract and its published
# version, not between two records of the same kind, so for two preprints or two abstracts
# a swapped content word means two studies. Formatting is not a content word: spelling,
# plurals, hyphen joins, typos, numbers, abstract codes and function words are ignored.
_STOPWORDS = frozenset(
    "a an the of in on for and or to with by from at as is are be using via among between "
    "within into its their this that who than more not vs versus study analysis analyses "
    "cohort uk biobank united kingdom preprint abstract new novel s".split())
_SPELLING = (("isation", "ization"), ("ise", "ize"), ("aemia", "emia"), ("aetiology", "etiology"),
             ("haem", "hem"), ("oeliac", "eliac"), ("ageing", "aging"), ("our", "or"),
             ("elling", "eling"), ("tumour", "tumor"))
_CODE = re.compile(r"[a-z]{0,4}\d+[a-z]{0,2}\d*")
_GLUED_CODE = re.compile(r"^[a-z]{0,4}\d+([a-z]{3,})$")     # "p2249does", "427how"


def _content_word(token: str) -> str | None:
    glued = _GLUED_CODE.match(token)
    if glued:
        token = glued.group(1)
    if token in _STOPWORDS or _CODE.fullmatch(token) or len(token) < 2:
        return None
    for uk, us in _SPELLING:
        token = token.replace(uk, us)
    if token.endswith("ies") and len(token) > 4:
        token = token[:-3] + "y"
    elif token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        token = token[:-1]
    return token


def _edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def content_substitution(title_a: str, title_b: str) -> tuple[frozenset, frozenset]:
    """The content words each normalised title has that the other lacks, after formatting
    differences are removed. A substitution is both sides non-empty."""
    raw_a, raw_b = title_a.split(), title_b.split()
    a = {w for w in map(_content_word, raw_a) if w}
    b = {w for w in map(_content_word, raw_b) if w}
    only_a, only_b = a - b, b - a

    def joined(word: str, raw: list) -> set | None:
        """`word` is two adjacent raw tokens of the other title run together
        ("geneenvironment" <- "gene environment"): the parts it consumes, else None."""
        for x, y in zip(raw, raw[1:]):
            if _content_word(x + y) == word or x + y == word:
                return {w for w in (_content_word(x), _content_word(y)) if w}
        return None

    for word in list(only_a):
        parts = joined(word, raw_b)
        if parts is not None:
            only_a.discard(word)
            only_b -= parts
    for word in list(only_b):
        parts = joined(word, raw_a)
        if parts is not None:
            only_b.discard(word)
            only_a -= parts

    def typo(x: str, y: str) -> bool:
        return min(len(x), len(y)) >= 4 and _edit_distance(x, y) <= 2

    keep_a = {x for x in only_a if not any(typo(x, y) for y in only_b)}
    keep_b = {y for y in only_b if not any(typo(x, y) for x in only_a)}
    return frozenset(keep_a), frozenset(keep_b)


def _same_kind(a: Mapping, b: Mapping) -> bool:
    return (a["is_preprint"] and b["is_preprint"]) or (a["is_abstract"] and b["is_abstract"])


# =============================================================================
# V1 — PAIRS
# =============================================================================
@dataclass(frozen=True)
class Rules:
    """Switches that exist so the port can be checked against the preprint notebook.
    The defaults are the agreed rules; `notebook()` reproduces the notebook's tiers."""
    d1_fields: tuple = ("doi_n", "pmid_n", "pmcid_n", "arxiv_n", "stem")
    exact_title_missing_authors: str = "review"     # notebook: "accept"
    review_negative_lag: bool = True                # notebook: False
    abstracts: bool = True                          # notebook T1-T3: preprints only
    preprint_pairs: bool = True                     # notebook T1-T3: preprint -> non-preprint only
    nonpreprint_title_pairs: bool = True
    min_title_tokens: int = MIN_TITLE_TOKENS        # notebook: 1
    exclude_errata: bool = True                     # notebook: False
    # 2026-11-30 revisions (D59 amendment), all off in the notebook's rules:
    same_kind_substitution_review: bool = True      # R1: two preprints / two abstracts
    identical_title_disagreeing_authors_review: bool = True   # R2: long identical titles
    nonpreprint_fuzzy_review: bool = True           # R3: near-identical published records

    @classmethod
    def notebook(cls) -> "Rules":
        return cls(d1_fields=(), exact_title_missing_authors="accept", review_negative_lag=False,
                   abstracts=False, preprint_pairs=False, nonpreprint_title_pairs=False,
                   min_title_tokens=1, exclude_errata=False, same_kind_substitution_review=False,
                   identical_title_disagreeing_authors_review=False, nonpreprint_fuzzy_review=False)


SAME_KIND_SUBSTITUTION = "same-kind titles differ in a content word"
IDENTICAL_TITLE_AUTHORS_DISAGREE = "identical title, authors disagree"
NONPREPRINT_FUZZY = "two non-preprint records with near-identical titles"


def _identical_long_title(a: Mapping, b: Mapping) -> bool:
    return a["title_n"] == b["title_n"] and len(a["title_n"].split()) >= IDENTICAL_TITLE_MIN_TOKENS


EDGE_COLUMNS = ["id_a", "id_b", "rule", "status", "reason", "title_jaccard",
                "author_jaccard", "authors_known", "lag_days"]
D1_RULES = {"doi_n": "D1_same_doi", "pmid_n": "D1_same_pmid", "pmcid_n": "D1_same_pmcid",
            "arxiv_n": "D1_same_arxiv", "stem": "D1_versioned_doi"}


def _order_key(d: dict, pub_id: str, exact: bool) -> tuple:
    """Identical titles first (the notebook ran T2 before T3), then the highest author
    overlap, then the smallest date gap, then the id."""
    aj = d["author_jaccard"]
    return (not exact, -(aj if aj == aj else 0.0),
            abs(d["lag_days"]) if d["lag_days"] is not None else 10**6, pub_id)


def _classify_d3(a: dict, b: dict, d: dict, rules: Rules) -> tuple[str, str] | None:
    """(status, reason) for a title pair, or None when it is no pair at all."""
    if d["authors_known"] and not d["authors_agree"]:
        # R2: a long identical title is too specific to be chance; the author lists can
        # disagree because Dimensions lists a consortium (the Regeneron Nat Commun papers)
        if rules.identical_title_disagreeing_authors_review and _identical_long_title(a, b):
            return "borderline", IDENTICAL_TITLE_AUTHORS_DISAGREE
        return None
    tj = d["title_jaccard"]
    if a["title_n"] == b["title_n"]:
        if d["authors_known"]:
            return "accepted", ""
        return (("accepted", "") if rules.exact_title_missing_authors == "accept"
                else ("borderline", "author list missing"))
    if tj >= TITLE_JACCARD:
        # R1: two records of the same kind that swap a content word are two studies of a
        # series until a reviewer says otherwise
        if rules.same_kind_substitution_review and _same_kind(a, b) and all(
                content_substitution(a["title_n"], b["title_n"])):
            return "borderline", SAME_KIND_SUBSTITUTION
        if d["authors_known"] and d["author_jaccard"] >= AUTHOR_JACCARD:
            return "accepted", ""
        if not d["authors_known"]:
            return None if rules.exact_title_missing_authors == "accept" else ("borderline", "author list missing")
        return ("borderline", "author overlap below 0.50") if rules.exact_title_missing_authors != "accept" else None
    if tj >= TITLE_JACCARD_REVIEW and rules.exact_title_missing_authors != "accept":
        return "borderline", "title Jaccard 0.70-0.80"
    return None


def find_pairs(attrs: dict[str, dict], rules: Rules = Rules()) -> pd.DataFrame:
    """Every candidate version pair, with the rule that found it and its status."""
    rows: list[dict] = []
    seen: set[tuple] = set()
    linked_pairs: set[tuple] = set()       # pairs D1/D2 already join: D3 does not repeat them

    def add(a: str, b: str, rule: str, status: str, reason: str = "", d: dict | None = None):
        key = (min(a, b), max(a, b), rule)
        if a == b or key in seen:
            return
        if rule.startswith("D3") and (key[0], key[1]) in linked_pairs:
            return
        seen.add(key)
        if not rule.startswith("D3"):
            linked_pairs.add((key[0], key[1]))
        d = d or describe_pair(attrs[a], attrs[b])
        rows.append({"id_a": a, "id_b": b, "rule": rule, "status": status, "reason": reason,
                     "title_jaccard": d["title_jaccard"], "author_jaccard": d["author_jaccard"],
                     "authors_known": d["authors_known"], "lag_days": d["lag_days"]})

    # ---- D1: shared identifiers --------------------------------------------------------
    for key in rules.d1_fields:
        groups: dict[str, list] = defaultdict(list)
        for rid, a in attrs.items():
            if a[key]:
                groups[a[key]].append(rid)
        for ids in groups.values():
            ids = sorted(ids)
            for other in ids[1:]:
                add(ids[0], other, D1_RULES[key], "accepted")

    # ---- D2: Dimensions' resulting_publication_doi -------------------------------------
    by_doi: dict[str, list] = defaultdict(list)
    for rid, a in attrs.items():
        if a["doi_n"]:
            by_doi[a["doi_n"]].append(rid)
    d2_targets: dict[str, set] = defaultdict(set)
    for rid, a in attrs.items():
        rdoi = a["result_doi_n"]
        if not rdoi:
            continue
        targets = sorted(by_doi.get(rdoi, []))
        if not rules.preprint_pairs:          # notebook T1: non-preprint targets, earliest wins
            targets = [t for t in targets if not attrs[t]["is_preprint"]]
            targets = sorted(targets, key=lambda t: (attrs[t]["date"] if pd.notna(attrs[t]["date"])
                                                     else pd.Timestamp.max, t))[:1]
        for target in targets:
            if target == rid:
                continue
            d = describe_pair(a, attrs[target])
            notes = []
            if d["title_jaccard"] == d["title_jaccard"] and d["title_jaccard"] < 0.5:
                notes.append("title differs (J<0.50)")
            if d["lag_days"] is not None and d["lag_days"] < -NEGATIVE_LAG_DAYS:
                notes.append("target dated before this record")
            add(rid, target, "D2_resulting_doi", "accepted", "; ".join(notes), d)
            d2_targets[rid].add(target)

    # ---- D3: title + authors -----------------------------------------------------------
    eligible = {rid: a for rid, a in attrs.items()
                if not (rules.exclude_errata and a["is_erratum"])
                and len(a["title_tokens"]) >= rules.min_title_tokens and a["title_n"]}
    lower = [rid for rid, a in eligible.items()
             if a["is_preprint"] or (rules.abstracts and a["is_abstract"])]
    if lower:
        candidates = _title_candidates(eligible, lower)
        for rid in lower:
            a = attrs[rid]
            if a["is_preprint"]:
                pools = [lambda c: not attrs[c]["is_preprint"]]
                if rules.preprint_pairs:
                    pools.append(lambda c: attrs[c]["is_preprint"])
            else:
                pools = [lambda c: not attrs[c]["is_preprint"] and not attrs[c]["is_abstract"],
                         lambda c: attrs[c]["is_abstract"]]
            cands = [c for c in candidates.get(rid, ()) if c != rid]
            best_accepted, best_border = None, None
            for pool in pools:
                scored = []
                for c in (c for c in cands if pool(c)):
                    d = describe_pair(a, attrs[c])
                    verdict = _classify_d3(a, attrs[c], d, rules)
                    if verdict is None:
                        continue
                    status, reason = verdict
                    if (status == "accepted" and rules.review_negative_lag and a["is_preprint"]
                            and not attrs[c]["is_preprint"] and d["lag_days"] is not None
                            and d["lag_days"] < -NEGATIVE_LAG_DAYS):
                        status, reason = "borderline", "paper dated before preprint"
                    exact = attrs[c]["title_n"] == a["title_n"]
                    scored.append((_order_key(d, c, exact), c, status, reason, d))
                accepted = sorted(s for s in scored if s[2] == "accepted")
                border = sorted(s for s in scored if s[2] == "borderline")
                if accepted:
                    best_accepted = accepted[0]
                    break
                if border and best_border is None:
                    best_border = border[0]
            if not rules.preprint_pairs and rid in d2_targets:
                continue                       # notebook: T1-matched preprints skip T2/T3
            if rid in d2_targets:
                if best_accepted and best_accepted[1] not in d2_targets[rid] and not _same_doi(
                        attrs, best_accepted[1], d2_targets[rid]):
                    _, c, _, _, d = best_accepted
                    add(rid, c, "D3_title", "borderline", CONFLICT, d)
                continue
            pick = best_accepted or best_border
            if pick is None:
                continue
            _, c, status, reason, d = pick
            rule = "D3_title_exact" if attrs[c]["title_n"] == a["title_n"] else "D3_title_fuzzy"
            add(rid, c, rule, status, reason, d)

    # ---- two non-preprint, non-abstract records sharing a title: always reviewed -------
    if rules.nonpreprint_title_pairs:
        groups = defaultdict(list)
        for rid, a in eligible.items():
            if not a["is_preprint"] and not a["is_abstract"]:
                groups[a["title_n"]].append(rid)
        for ids in groups.values():
            ids = sorted(ids)
            for i, x in enumerate(ids):
                for y in ids[i + 1:]:
                    d = describe_pair(attrs[x], attrs[y])
                    if d["authors_known"] and not d["authors_agree"]:
                        if rules.identical_title_disagreeing_authors_review and _identical_long_title(attrs[x], attrs[y]):
                            add(x, y, "D3_title_nonpreprint", "borderline", IDENTICAL_TITLE_AUTHORS_DISAGREE, d)
                        continue
                    add(x, y, "D3_title_nonpreprint", "borderline",
                        "two non-preprint records share a title", d)

    # ---- R3: two published records with near-identical titles: always reviewed --------
    # (two Dimensions records of one paper whose titles differ slightly, e.g. "type 1
    # diabetes" / "T1DM"; never linked automatically — a co-publication looks the same)
    if rules.nonpreprint_fuzzy_review:
        published = [rid for rid, a in eligible.items() if not a["is_preprint"] and not a["is_abstract"]]
        if published:
            pool = {rid: eligible[rid] for rid in published}
            for x, cands in _title_candidates(pool, published).items():
                for y in cands:
                    if y <= x or attrs[x]["title_n"] == attrs[y]["title_n"]:
                        continue
                    d = describe_pair(attrs[x], attrs[y])
                    if d["title_jaccard"] >= TITLE_JACCARD and d["authors_known"] and d["authors_agree"]:
                        add(x, y, "D3_title_nonpreprint_fuzzy", "borderline", NONPREPRINT_FUZZY, d)

    edges = pd.DataFrame(rows, columns=EDGE_COLUMNS)
    return _drop_resolved_conflicts(edges)


CONFLICT = "D3 match differs from Dimensions' link"


def _drop_resolved_conflicts(edges: pd.DataFrame) -> pd.DataFrame:
    """A title match that disagrees with a record's D2 link is only a conflict if the two
    records do not end up in one work through the accepted pairs anyway."""
    is_conflict = edges["reason"].eq(CONFLICT)
    if not is_conflict.any():
        return edges
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges.loc[edges["status"].isin(ACCEPTED), ["id_a", "id_b"]].itertuples(index=False):
        parent[find(a)] = find(b)
    same_work = np.array([find(a) == find(b) for a, b in zip(edges["id_a"], edges["id_b"])], dtype=bool)
    resolved = is_conflict.to_numpy() & same_work
    return edges[~resolved].reset_index(drop=True)


def _same_doi(attrs, candidate: str, targets: Iterable[str]) -> bool:
    doi = attrs[candidate]["doi_n"]
    return bool(doi) and any(attrs[t]["doi_n"] == doi for t in targets)


def _title_candidates(eligible: dict[str, dict], lower: Sequence[str]) -> dict[str, list]:
    """For each record in `lower`, the records whose titles might be the same work: an
    identical normalised title, or TF-IDF cosine >= 0.50 AND token Jaccard >= 0.70. The
    cosine only proposes; Jaccard decides (as in the preprint notebook)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    ids = list(eligible)
    titles = [eligible[i]["title_n"] for i in ids]
    by_title: dict[str, list] = defaultdict(list)
    for i, t in zip(ids, titles):
        by_title[t].append(i)
    vec = TfidfVectorizer(analyzer=str.split, min_df=1).fit(titles)
    all_t = vec.transform(titles).T.tocsc()
    out: dict[str, list] = {}
    lower = list(lower)
    # in blocks: common words ("uk", "biobank", "risk") make the full product dense
    for start in range(0, len(lower), CANDIDATE_BLOCK):
        block = lower[start:start + CANDIDATE_BLOCK]
        sim = (vec.transform([eligible[i]["title_n"] for i in block]) @ all_t).tocsr()
        for row, rid in enumerate(block):
            lo, hi = sim.indptr[row], sim.indptr[row + 1]
            cands = set(by_title[eligible[rid]["title_n"]])
            for j, s in zip(sim.indices[lo:hi], sim.data[lo:hi]):
                if s >= TFIDF_CANDIDATE_COSINE:
                    other = ids[j]
                    if jaccard(eligible[rid]["title_tokens"], eligible[other]["title_tokens"]) >= TITLE_JACCARD_REVIEW:
                        cands.add(other)
            cands.discard(rid)
            out[rid] = sorted(cands)
    return out


#: Rows per block of the TF-IDF candidate product.
CANDIDATE_BLOCK = 1000


def apply_decisions(edges: pd.DataFrame, decisions: pd.DataFrame | None) -> pd.DataFrame:
    """Apply a reviewer's decisions (columns id_a, id_b, decision = accept | reject) to the
    pairs, matched on the unordered id pair. Accept turns a borderline pair into
    `accepted_by_review`; reject turns ANY pair into `rejected_by_review`."""
    edges = edges.copy()
    if decisions is None or decisions.empty:
        return edges
    missing = {"id_a", "id_b", "decision"} - set(decisions.columns)
    if missing:
        raise KeyError(f"review decisions need columns {sorted(missing)}")
    verdict = {}
    for a, b, dec in decisions[["id_a", "id_b", "decision"]].itertuples(index=False):
        dec = str(dec).strip().lower()
        if dec not in {"accept", "reject"}:
            raise ValueError(f"review decision for {a}/{b} is {dec!r}; use accept or reject")
        verdict[(min(a, b), max(a, b))] = dec
    keys = [(min(a, b), max(a, b)) for a, b in zip(edges["id_a"], edges["id_b"])]
    for i, key in enumerate(keys):
        dec = verdict.get(key)
        if dec == "reject":
            edges.iat[i, edges.columns.get_loc("status")] = "rejected_by_review"
        elif dec == "accept" and edges.iat[i, edges.columns.get_loc("status")] == "borderline":
            edges.iat[i, edges.columns.get_loc("status")] = "accepted_by_review"
    return edges


def open_borderline(edges: pd.DataFrame, works: pd.DataFrame) -> pd.Series:
    """Borderline pairs whose records are still in DIFFERENT works (`works` from
    `cluster_works`, indexed by record id). A borderline pair whose ends other accepted
    pairs already join (e.g. F1000 versions joined by their versioned DOIs) needs no review:
    either answer leaves the works as they are. It stays in version_pairs.csv."""
    work = works["work__id"]
    return edges["status"].eq("borderline") & (
        edges["id_a"].map(work).to_numpy() != edges["id_b"].map(work).to_numpy())


def unmatched_decisions(edges: pd.DataFrame, decisions: pd.DataFrame | None) -> pd.DataFrame:
    """Decisions whose (unordered) id pair is no longer among the proposed pairs — e.g. after
    a corpus refresh a record was dropped, or a rule change stopped proposing the pair. They
    change nothing, so the run must say so rather than ignore them silently."""
    if decisions is None or decisions.empty:
        return pd.DataFrame(columns=["id_a", "id_b", "decision"])
    proposed = {(min(a, b), max(a, b)) for a, b in zip(edges["id_a"], edges["id_b"])}
    keys = [(min(a, b), max(a, b)) for a, b in zip(decisions["id_a"], decisions["id_b"])]
    missing = [k not in proposed for k in keys]
    return decisions.loc[missing, ["id_a", "id_b", "decision"]].reset_index(drop=True)


# =============================================================================
# V2 — WORKS
# =============================================================================
def _type_rank(a: dict) -> int:
    if a["is_preprint"]:
        return 3
    if a["is_abstract"]:
        return 2
    return 0 if a["type"] == "article" else 1


def canonical_key(a: dict, is_d2_target: bool) -> tuple:
    rank = _type_rank(a)
    if rank == 3:
        rank = 3 if is_d2_target else 4
    date = a["date"] if pd.notna(a["date"]) else pd.Timestamp.max
    return (rank, not a["on_showcase"], a["pmid_n"] is None, date, a["id"])


def cluster_works(attrs: dict[str, dict], edges: pd.DataFrame) -> pd.DataFrame:
    """One row per record: work__id, work__is_canonical, work__version_role,
    work__version_ids, work__n_versions, work__link_evidence (non-canonical rows)."""
    parent = {rid: rid for rid in attrs}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    linked = edges[edges["status"].isin(ACCEPTED)]
    for a, b in zip(linked["id_a"], linked["id_b"]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    members: dict[str, list] = defaultdict(list)
    for rid in attrs:
        members[find(rid)].append(rid)

    d2_target_ids = set(linked.loc[linked["rule"].eq("D2_resulting_doi"), "id_b"])
    evidence: dict[str, list] = defaultdict(list)
    for row in linked.itertuples(index=False):
        for me, other in ((row.id_a, row.id_b), (row.id_b, row.id_a)):
            evidence[me].append({"with": other, "rule": row.rule,
                                 "title_jaccard": _round(row.title_jaccard),
                                 "author_jaccard": _round(row.author_jaccard),
                                 **({"by_review": True} if row.status == "accepted_by_review" else {})})

    rows = []
    for ids in members.values():
        ids = sorted(ids)
        canonical = min(ids, key=lambda i: canonical_key(attrs[i], i in d2_target_ids))
        for rid in ids:
            a = attrs[rid]
            is_canon = rid == canonical
            if a["is_preprint"]:
                role = "preprint"
            elif a["is_abstract"]:
                role = "conference_abstract"
            else:
                role = "published" if is_canon else "other_version"
            rows.append({
                "id": rid,
                "work__id": canonical,
                "work__is_canonical": is_canon,
                "work__version_role": role,
                "work__version_ids": ids,
                "work__n_versions": len(ids),
                "work__link_evidence": [] if is_canon else evidence.get(rid, []),
            })
    return pd.DataFrame(rows).set_index("id")


def _missing(x) -> bool:
    """None, NaN or pd.NA. A nullable column (Int64, Float64) holds pd.NA, on which the
    `x != x` NaN idiom raises instead of answering."""
    if x is None:
        return True
    try:
        return bool(pd.isna(x))
    except (TypeError, ValueError):          # a list or other non-scalar is not missing
        return False


def _round(x):
    return None if _missing(x) else round(float(x), 3)


# =============================================================================
# V3 — ROLL-UPS
# =============================================================================
def _ids(cell) -> list:
    value = _json(cell)
    return [str(v) for v in value] if isinstance(value, list) else []


def dumps(value) -> str:
    """Compact JSON, the encoding every list column of the corpus uses (D2); empty -> ""."""
    if value is None or (isinstance(value, (list, dict)) and not value):
        return ""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def endpoint_rollup(works: pd.DataFrame, links: Mapping[str, Mapping[str, list]]) -> dict[str, list]:
    """`links[e][record id]` = that record's `<e>__linked_ids`. Returns the work columns,
    aligned to `works.index`: the union over versions on the canonical row, and the part of
    it no canonical record carries (`other_version_ids`). Non-canonical rows get "" / null."""
    out: dict[str, list] = {}
    canon = works["work__is_canonical"].to_dict()
    for e in ENDPOINTS:
        per = links.get(e, {})
        union_col, n_col, other_col = [], [], []
        for rid, row in works.iterrows():
            if not canon[rid]:
                union_col.append("")
                n_col.append(None)
                other_col.append("")
                continue
            union = sorted({x for v in row["work__version_ids"] for x in per.get(v, [])})
            own = set(per.get(rid, []))
            union_col.append(dumps(union))
            n_col.append(len(union))
            other_col.append(dumps([x for x in union if x not in own]))
        out[f"work__{e}__linked_ids"] = union_col
        out[f"work__{e}__n_links"] = n_col
        out[f"work__{e}__other_version_ids"] = other_col
    return out


def citation_rollup(works: pd.DataFrame, times_cited: Mapping[str, float],
                    recent: Mapping[str, float], citing: Mapping[str, set] | None) -> dict[str, list]:
    """Sum (an upper bound: a paper citing two versions counts twice), per-version map, and
    the union of distinct citing publications when the citing ids were pulled. A
    single-version work's union is its own times_cited."""
    citing = citing or {}
    cols = {"work__times_cited_sum": [], "work__recent_citations_sum": [],
            "work__times_cited_by_version": [], "work__times_cited_union": []}
    for rid, row in works.iterrows():
        if not row["work__is_canonical"]:
            for c in cols:
                cols[c].append("" if c == "work__times_cited_by_version" else None)
            continue
        versions = row["work__version_ids"]
        tc = {v: times_cited.get(v) for v in versions}
        cols["work__times_cited_sum"].append(int(sum(x for x in tc.values() if not _missing(x))))
        cols["work__recent_citations_sum"].append(
            int(sum(x for v in versions for x in [recent.get(v)] if not _missing(x))))
        cols["work__times_cited_by_version"].append(
            dumps({v: (None if _missing(x) else int(x)) for v, x in tc.items()}))
        if len(versions) == 1:
            x = tc[rid]
            cols["work__times_cited_union"].append(None if _missing(x) else int(x))
        elif all(v in citing for v in versions):
            cols["work__times_cited_union"].append(len(set().union(*(citing[v] for v in versions))))
        else:
            cols["work__times_cited_union"].append(None)
    return cols


def altmetric_rollup(works: pd.DataFrame, altmetric: pd.DataFrame | None,
                     dimensions_altmetric_id: Mapping[str, float]) -> dict[str, list]:
    """Mentions summed over DISTINCT Altmetric records (Altmetric already merges some
    versions, so two corpus rows can carry one record); scores are not summed — the work
    keeps the maximum and the per-version map. The Altmetric record id comes from the
    export's `altmetric_id` column when it has one, else from Dimensions' `altmetric_id`
    field, else the row is its own record."""
    cols = {"work__altmetric_score_max": [], "work__news_mentions_sum": [],
            "work__policy_mentions_sum": [], "work__altmetric_by_version": []}
    per: dict[str, list] = defaultdict(list)
    if altmetric is not None and not altmetric.empty:
        for row in altmetric.itertuples(index=False):
            r = row._asdict()
            key = _text(r.get("altmetric_id"))
            if key is None:
                dim = dimensions_altmetric_id.get(r["id"])
                key = str(int(dim)) if not _missing(dim) and dim > 0 else f"row:{r['id']}"
            per[r["id"]].append((key, r["score"], r["news"], r["policy"]))
    for rid, row in works.iterrows():
        if not row["work__is_canonical"]:
            cols["work__altmetric_score_max"].append(None)
            cols["work__news_mentions_sum"].append(None)
            cols["work__policy_mentions_sum"].append(None)
            cols["work__altmetric_by_version"].append("")
            continue
        records: dict[str, tuple] = {}
        by_version = {}
        for v in row["work__version_ids"]:
            best = None
            for key, score, news, policy in per.get(v, []):
                records.setdefault(key, (score, news, policy))
                best = score if _missing(best) or (not _missing(score) and score > best) else best
            if per.get(v):
                by_version[v] = None if _missing(best) else float(best)
        scores = [s for s, _, _ in records.values() if not _missing(s)]
        cols["work__altmetric_score_max"].append(max(scores) if scores else None)
        cols["work__news_mentions_sum"].append(
            int(sum(n for _, n, _ in records.values() if not _missing(n))) if records else None)
        cols["work__policy_mentions_sum"].append(
            int(sum(p for _, _, p in records.values() if not _missing(p))) if records else None)
        cols["work__altmetric_by_version"].append(dumps(by_version))
    return cols


def version_meta(works: pd.DataFrame, attrs: dict[str, dict]) -> dict[str, list]:
    """Canonical-row columns naming the work's preprints and its earliest version date."""
    cols = {"work__preprint_ids": [], "work__preprint_dois": [], "work__preprint_servers": [],
            "work__first_version_date": []}
    for rid, row in works.iterrows():
        if not row["work__is_canonical"]:
            for c in cols:
                cols[c].append("")
            continue
        pre = [v for v in row["work__version_ids"] if attrs[v]["is_preprint"] and v != rid]
        cols["work__preprint_ids"].append(dumps(pre))
        cols["work__preprint_dois"].append(dumps([attrs[v]["doi_n"] for v in pre if attrs[v]["doi_n"]]))
        cols["work__preprint_servers"].append(dumps(sorted({attrs[v]["server"] for v in pre if attrs[v]["server"]})))
        dates = [attrs[v]["date"] for v in row["work__version_ids"] if pd.notna(attrs[v]["date"])]
        cols["work__first_version_date"].append(min(dates).strftime("%Y-%m-%d") if dates else "")
    return cols


# =============================================================================
# CHECKS
# =============================================================================
@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str = ""
    examples: list = field(default_factory=list)


def check_works(works: pd.DataFrame, attrs: dict[str, dict], edges: pd.DataFrame,
                links: Mapping[str, Mapping[str, list]], rollup: Mapping[str, list],
                citing: Mapping[str, set] | None = None) -> list[CheckResult]:
    """The artifact's post-V3 checks, except the column hash (done on the written file)."""
    results = []
    no_work = [i for i in works.index if not works.at[i, "work__id"]]
    per_work = works.groupby("work__id")["work__is_canonical"].sum()
    bad = per_work[per_work != 1]
    results.append(CheckResult("one canonical per work", not len(bad) and not no_work,
                               f"{len(bad)} works without exactly one canonical; {len(no_work)} rows without a work",
                               list(bad.index[:5]) + no_work[:5]))

    known = {(min(a, b), max(a, b)) for a, b in zip(edges["id_a"], edges["id_b"])}
    canon = [i for i in works.index if works.at[i, "work__is_canonical"]]
    clash = []
    for key in ("doi_n", "title_authors"):
        groups = defaultdict(list)
        for i in canon:
            a = attrs[i]
            k = a["doi_n"] if key == "doi_n" else (
                (a["title_n"], a["surnames"]) if a["surnames"] and len(a["title_tokens"]) >= MIN_TITLE_TOKENS
                and not a["is_erratum"] else None)
            if k:
                groups[k].append(i)
        for ids in groups.values():
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    pair = (min(ids[x], ids[y]), max(ids[x], ids[y]))
                    if pair not in known:
                        clash.append(pair)
    results.append(CheckResult("no unexplained duplicates among canonicals", not clash,
                               f"{len(clash)} canonical pairs share a DOI or title + authors and are in no pair list",
                               clash[:5]))

    lost = []
    pos = {rid: k for k, rid in enumerate(works.index)}
    for e in ENDPOINTS:
        col = rollup.get(f"work__{e}__linked_ids")
        if col is None:
            continue
        for rid in canon:
            union = set(_ids(col[pos[rid]]))
            for v in works.at[rid, "work__version_ids"]:
                missing = set(links.get(e, {}).get(v, [])) - union
                if missing:
                    lost.append((e, rid, v, sorted(missing)[:3]))
    results.append(CheckResult("links are only added", not lost,
                               f"{len(lost)} version links missing from their work's union", lost[:5]))

    bounds = []
    if citing:
        unions = rollup.get("work__times_cited_union", [])
        for rid in canon:
            versions = works.at[rid, "work__version_ids"]
            if len(versions) < 2 or not all(v in citing for v in versions):
                continue
            sizes = [len(citing[v]) for v in versions]
            u = unions[pos[rid]]
            if u is None or not (max(sizes) <= u <= sum(sizes)):
                bounds.append((rid, max(sizes), u, sum(sizes)))
    results.append(CheckResult("citation bounds max <= union <= sum", not bounds,
                               f"{len(bounds)} works out of bounds", bounds[:5]))
    return results


def column_digest(table, exclude_prefixes: Sequence[str] = ("work__",)) -> dict[str, str]:
    """sha256 of every column not under an excluded prefix — what V must leave untouched."""
    import hashlib

    import pyarrow as pa

    out = {}
    for name in table.column_names:
        if any(name.startswith(p) for p in exclude_prefixes):
            continue
        sink = pa.BufferOutputStream()
        column = table.column(name).combine_chunks()
        with pa.ipc.new_stream(sink, pa.schema([pa.field(name, column.type)])) as writer:
            writer.write_batch(pa.record_batch([column], names=[name]))
        out[name] = hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()
    return out


# =============================================================================
# REPORT
# =============================================================================
def summarise(edges: pd.DataFrame, works: pd.DataFrame, attrs: dict[str, dict],
              rollup: Mapping[str, list], sources: pd.DataFrame | None = None) -> pd.DataFrame:
    """changes.csv for stage 11: pairs by rule and status, records and works, links held
    only on other versions. Never fails."""
    rows = []
    for (rule, status), n in edges.groupby(["rule", "status"]).size().items():
        rows.append({"metric": f"pairs {rule} {status}", "value": int(n)})
    canon = works["work__is_canonical"]
    rows += [
        {"metric": "records", "value": len(works)},
        {"metric": "works", "value": int(canon.sum())},
        {"metric": "multi-version works", "value": int((canon & works["work__n_versions"].gt(1)).sum())},
        {"metric": "preprint-only works", "value": int((canon & works["work__version_role"].eq("preprint")).sum())},
        {"metric": "records that are preprints", "value": sum(a["is_preprint"] for a in attrs.values())},
        {"metric": "borderline pairs left separate", "value": int(edges["status"].eq("borderline").sum())},
    ]
    for role, n in works["work__version_role"].value_counts().items():
        rows.append({"metric": f"records with role {role}", "value": int(n)})
    for e in ENDPOINTS:
        col = rollup.get(f"work__{e}__other_version_ids")
        if col is not None:
            ids = {x for cell in col for x in _ids(cell)}
            rows.append({"metric": f"{e} linked only via a non-canonical version (distinct)", "value": len(ids)})
    if sources is not None:
        for c in ("source__showcase", "source__search_llm"):
            if c in sources:
                rows.append({"metric": f"records with {c}", "value": int(sources[c].fillna(False).astype(bool).sum())})
        if "source__version_link" in sources:
            for kind, n in sources["source__version_link"].fillna("").value_counts().items():
                if kind:
                    rows.append({"metric": f"records added by version link ({kind})", "value": int(n)})
    return pd.DataFrame(rows)


# =============================================================================
# CITING IDS — for the exact work-level citation count
# =============================================================================
#: Dimensions pages stop at skip 50,000: keep a batch's expected citing records below it.
CITING_BATCH_CITATIONS = 45_000
CITING_BATCH_IDS = 400


def citing_batches(ids: Sequence[str], times_cited: Mapping[str, float],
                   max_ids: int = CITING_BATCH_IDS,
                   max_citations: int = CITING_BATCH_CITATIONS) -> tuple[list[list[str]], list[str]]:
    """Group record ids so each batch's summed times_cited stays under the paging limit.
    A record cited more than that on its own cannot be paged and is returned separately."""
    batches, current, load, too_big = [], [], 0, []
    for rid in sorted(ids):
        tc = times_cited.get(rid)
        tc = 0 if _missing(tc) else int(tc)
        if tc > max_citations:
            too_big.append(rid)
            continue
        if current and (len(current) >= max_ids or load + tc > max_citations):
            batches.append(current)
            current, load = [], 0
        current.append(rid)
        load += tc
    if current:
        batches.append(current)
    return batches, too_big


def pull_citing_ids(api, ids: Sequence[str], times_cited: Mapping[str, float],
                    log=print) -> tuple[dict[str, set], list[str]]:
    """{record id -> ids of the publications citing it}, from
    `search publications where reference_ids in [...]`. Returns the map and the ids that
    could not be pulled (cited beyond the paging limit)."""
    batches, too_big = citing_batches(ids, times_cited)
    out: dict[str, set] = {rid: set() for b in batches for rid in b}
    for n, batch in enumerate(batches, 1):
        wanted = set(batch)
        quoted = ",".join(json.dumps(x) for x in batch)
        skip = 0
        while True:
            res = api.query(f"search publications where reference_ids in [{quoted}] "
                            f"return publications[id+reference_ids] limit 1000 skip {skip}")
            got = res.get("publications") or []
            for pub in got:
                for ref in set(pub.get("reference_ids") or []) & wanted:
                    out[ref].add(pub["id"])
            skip += 1000
            total = (res.get("_stats") or {}).get("total_count")
            if len(got) < 1000 or (total is not None and skip >= total):
                break
        log(f"  citing ids: batch {n}/{len(batches)} ({len(batch)} records)")
    return out, too_big


def read_citing_cache(path) -> dict[str, set]:
    from pathlib import Path

    path = Path(path)
    out: dict[str, set] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["id"]] = set(row["citing"])
    return out


def append_citing_cache(path, citing: Mapping[str, set], pulled_utc: str) -> None:
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for rid in sorted(citing):
            handle.write(json.dumps({"id": rid, "citing": sorted(citing[rid]),
                                     "pulled_utc": pulled_utc}) + "\n")
