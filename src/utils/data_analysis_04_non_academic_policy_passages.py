"""Layer 1 of the policy full-text analysis: find where a document cites a UK Biobank paper.

No model. For each (policy record, cited UK Biobank paper) link:

1. **The reference entry.** The paper's DOI in the text, else its title (first ten words,
   then the first six, punctuation and line breaks tolerated). Where the entry is preceded
   by a number ("12." / "[12]"), that is its reference number.
2. **In-text markers.** Numbered style: a bracketed or parenthesised list containing the
   number, ranges expanded (``[10–14]``). Author–year style: the first author's surname,
   optional "et al." / "and X", then the year. Matches inside the reference entries
   themselves are ignored.
3. **Fallback.** No marker found: the chunks sharing the most distinctive title words with
   the paper, with a bonus for naming UK Biobank — flagged ``keyword``, weaker evidence.

Each passage is a sentence-snapped window around the hit with its page number (pages are
separated by form feeds in the extracted text). The output is what Layer 2 (the LLM
coding) reads, and it is auditable on its own: `method` says how every passage was found.

Known limits, measured in the notebook rather than assumed: superscript citation numbers
are lost in PDF text extraction (numbered documents then fall back to keywords); documents
with one bibliography per chapter reuse numbers, so a number can match another chapter's
citation; an "et al." marker cannot separate two papers by one first author in one year.
"""

from __future__ import annotations

import json
import re
import unicodedata

import pandas as pd

#: Characters on each side of a hit before snapping to sentence boundaries.
WINDOW = 450
#: Passage length cap (characters).
MAX_PASSAGE = 1400
#: At most this many passages per link (the rest are counted, not kept).
MAX_PASSAGES = 6
#: Extent of a reference entry around its match (characters), for excluding self-matches.
ENTRY_BEFORE_DOI, ENTRY_AFTER_DOI = 400, 80
ENTRY_BEFORE_TITLE, ENTRY_AFTER_TITLE = 250, 300
#: Keyword fallback: chunk size, minimum score, and how many chunks to keep.
CHUNK = 900
MIN_KEYWORD_SCORE = 3
KEYWORD_TOP = 2

STOP = set("""a an and are as at be between by for from has have in into is it its of on or
that the their this to was were with without among across after before during within using
use based study studies cohort cohorts prospective analysis analyses evidence risk risks
association associations associated uk biobank participants population adults large""".split())


# =============================================================================
# Text normalisation — one string, case kept, positions shared with its lower-case twin
# =============================================================================
def normalise(text: str) -> str:
    """NFKC, hyphenation across line breaks joined, whitespace collapsed — but form feeds
    (page breaks) kept, so a position still maps to a page."""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("­", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = text.replace("‐", "-").replace("‑", "-")
    text = re.sub(r"[ \t\r\n\v ]+", " ", text)
    return text


def _fold(c: str) -> str:
    """One character, lower-cased and accent-free, ALWAYS one character long."""
    low = c.lower()[:1] or c
    base = unicodedata.normalize("NFKD", low)[:1]
    return base if base else low


def _lower(text: str) -> str:
    """Lower-case, accent-free twin of `text` with the SAME length, so a position found in
    it is a position in `text` (str.lower and accent stripping can both change length)."""
    return "".join(_fold(c) for c in text)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s or "") if not unicodedata.combining(c))


def title_words(title) -> list[str]:
    return re.findall(r"[a-z0-9]+", strip_accents(str(title or "")).lower())


def page_of(text: str, pos: int) -> int:
    return text.count("\f", 0, pos) + 1


# =============================================================================
# Step 1 — the reference entry
# =============================================================================
def _title_regex(words: list[str]) -> str:
    return r"[^a-z0-9]+".join(re.escape(w) for w in words)


def find_reference(low: str, doi=None, title=None) -> tuple[str | None, list[int]]:
    """(method, positions) of the paper's reference entry: 'doi', 'title10', 'title6' or None."""
    if isinstance(doi, str) and doi.strip():
        hits = [m.start() for m in re.finditer(re.escape(doi.strip().lower()), low)]
        if hits:
            return "doi", hits
    words = title_words(title)
    for n, label in ((10, "title10"), (6, "title6")):
        if len(words) >= min(n, 4):
            pattern = _title_regex(words[:n])
            hits = [m.start() for m in re.finditer(pattern, low)]
            if hits:
                return label, hits
    return None, []


def reference_number(low: str, ref_pos: int) -> int | None:
    """The number in front of a reference entry ('12.', '[12]', '12)'), if any, looking back
    at most 300 characters (the authors list sits between the number and the title)."""
    back = low[max(0, ref_pos - 300):ref_pos]
    hits = list(re.finditer(r"(?:^|[\s\]\.;])\[?(\d{1,4})[\.\]\)]\s+(?=[a-z])", back))
    if not hits:
        return None
    n = int(hits[-1].group(1))
    # A year in front of a title ("2016. Gene discovery…") is not a reference number.
    return n if 0 < n < 1800 else None


# =============================================================================
# Step 2 — in-text markers
# =============================================================================
_BRACKET = re.compile(r"[\[\(]\s*(\d{1,4}(?:\s*[,;–\-]\s*\d{1,4})*)\s*[\]\)]")


def _expand(numbers: str) -> set[int]:
    out: set[int] = set()
    for part in re.split(r"\s*[,;]\s*", numbers):
        bounds = re.split(r"\s*[–\-]\s*", part)
        try:
            if len(bounds) == 2:
                lo, hi = int(bounds[0]), int(bounds[1])
                if 0 <= hi - lo <= 60:
                    out.update(range(lo, hi + 1))
            elif bounds[0]:
                out.add(int(bounds[0]))
        except ValueError:
            continue
    return out


def numbered_markers(low: str, number: int) -> list[int]:
    return [m.start() for m in _BRACKET.finditer(low) if number in _expand(m.group(1))]


#: A superscript reference number as PDF extraction leaves it: glued to the word or
#: punctuation before it ("risk57,58" / "disease.12–14"). Not after a hyphen, so
#: "COVID-19" and "SARS-CoV-2" never match.
_SUPERSCRIPT = re.compile(r"(?<=[a-z\)\.,;:])(\d{1,3}(?:\s?[,–\-]\s?\d{1,3})*)(?=[\s\.,;:\)]|$)")


def superscript_markers(low: str, number: int) -> list[int]:
    return [m.start() for m in _SUPERSCRIPT.finditer(low) if number in _expand(m.group(1))]


def author_year_markers(low: str, surname: str, year) -> list[int]:
    if not surname or not year:
        return []
    name = re.escape(strip_accents(surname).lower())
    pattern = (rf"\b{name}\b(?:\s+et\s+al\.?|\s+(?:and|&)\s+[a-z'\-]+)?[\s,]*\(?\s*{int(year)}[a-z]?\b")
    return [m.start() for m in re.finditer(pattern, low)]


def _outside(positions: list[int], zones: list[tuple[int, int]]) -> list[int]:
    return [p for p in positions if not any(a <= p <= b for a, b in zones)]


# =============================================================================
# Step 3 — passages
# =============================================================================
def passage(text: str, pos: int) -> tuple[int, str]:
    """A sentence-snapped window around `pos`: (start, passage text)."""
    lo, hi = max(0, pos - WINDOW), min(len(text), pos + WINDOW)
    start = text.rfind(". ", max(0, lo - 200), lo)
    start = lo if start < 0 else start + 2
    stop = text.find(". ", hi, min(len(text), hi + 200))
    stop = hi if stop < 0 else stop + 1
    return start, text[start:stop][:MAX_PASSAGE].replace("\f", " ").strip()


def keyword_chunks(text: str, low: str, title, zones) -> list[tuple[int, int]]:
    """(score, start) of the best chunks by distinctive title words; UK Biobank adds 2."""
    words = {w for w in title_words(title) if len(w) >= 5 and w not in STOP}
    if not words:
        return []
    scored = []
    for start in range(0, len(low), CHUNK // 2):
        if any(a <= start + CHUNK // 2 <= b for a, b in zones):
            continue
        chunk = low[start:start + CHUNK]
        score = sum(1 for w in words if re.search(rf"\b{re.escape(w)}", chunk)) + 2 * ("biobank" in chunk)
        if score >= MIN_KEYWORD_SCORE:
            scored.append((score, start))
    best, taken = [], []
    for score, start in sorted(scored, reverse=True):
        if all(abs(start - t) >= CHUNK for t in taken):
            best.append((score, start + CHUNK // 2))
            taken.append(start)
        if len(best) == KEYWORD_TOP:
            break
    return best


def locate(text: str, paper: dict) -> dict:
    """Everything Layer 1 knows about one (document, paper) link."""
    norm = normalise(text)
    low = _lower(norm)
    ref_method, ref_pos = find_reference(low, paper.get("doi"), paper.get("title"))
    # The entry around each match: authors and title sit BEFORE a DOI; authors before and
    # journal after a title. Markers inside these zones are the entry citing itself.
    before, after = (ENTRY_BEFORE_DOI, ENTRY_AFTER_DOI) if ref_method == "doi" else (
        ENTRY_BEFORE_TITLE, ENTRY_AFTER_TITLE)
    zones = [(p - before, p + after) for p in ref_pos]
    number = reference_number(low, ref_pos[0]) if ref_pos else None
    numbered = _outside(numbered_markers(low, number), zones) if number else []
    author_year = _outside(author_year_markers(low, paper.get("surname"), paper.get("year")), zones)
    # Superscripts are the weakest route: only when neither a bracketed number nor an
    # author-year marker exists. In an author-year document a stray digit before the entry
    # reads as a "reference number", and the rule would then match figures in tables.
    superscript = (_outside(superscript_markers(low, number), zones)
                   if number and not numbered and not author_year else [])
    if numbered or superscript or author_year:
        hits = sorted([(p, "numbered") for p in numbered] + [(p, "superscript") for p in superscript]
                      + [(p, "author_year") for p in author_year])
        found = [k for k, v in (("numbered", numbered), ("superscript", superscript),
                                ("author_year", author_year)) if v]
        method = "+".join(found)
    else:
        hits = [(p, "keyword") for _, p in keyword_chunks(norm, low, paper.get("title"), zones)]
        method = "keyword" if hits else "none"
    passages, last_end = [], -1
    for pos, via in hits:
        start, body = passage(norm, pos)
        if start <= last_end:          # overlapping windows: one passage
            continue
        passages.append({"page": page_of(norm, pos), "start": start, "via": via, "text": body})
        last_end = start + len(body)
    entry = (re.sub(r"\s+", " ", norm[max(0, ref_pos[0] - before): ref_pos[0] + after]).strip()
             if ref_pos else None)
    return {"ref_found": bool(ref_pos), "ref_method": ref_method, "ref_number": number,
            "ref_entry": entry, "n_ref_entries": len(ref_pos), "n_numbered": len(numbered),
            "n_superscript": len(superscript), "n_author_year": len(author_year),
            "method": method, "n_passages": len(passages), "passages": passages[:MAX_PASSAGES]}


def ukb_mentions(text: str) -> int:
    """How often the document itself names UK Biobank."""
    return len(re.findall(r"uk\s?biobank|united kingdom biobank", _lower(normalise(text))))


# =============================================================================
# The table
# =============================================================================
def paper_meta(paper_ids, source=None) -> pd.DataFrame:
    """DOI, title, year and first author's surname for the given corpus papers."""
    from utils import shared_paths as P

    frame = pd.read_parquet(source or P.SHOWCASE_PLUS, columns=["id", "doi", "title", "year", "authors"])
    frame = frame.loc[frame["id"].isin(set(paper_ids))].copy()

    def _surname(value):
        authors = json.loads(value) if isinstance(value, str) else value
        if isinstance(authors, (list, tuple)) and len(authors) and isinstance(authors[0], dict):
            return authors[0].get("last_name")
        return None

    frame["surname"] = frame["authors"].map(_surname)
    return frame.drop(columns="authors")


def locate_all(links: pd.DataFrame, texts: dict, meta: pd.DataFrame) -> pd.DataFrame:
    """One row per (policy_id, paper_id) with a text: Layer 1's result, passages as a list."""
    meta = meta.set_index("id")
    rows = []
    for policy_id, paper_id in links[["policy_id", "paper_id"]].drop_duplicates().itertuples(index=False):
        text = texts.get(policy_id)
        if text is None or paper_id not in meta.index:
            continue
        paper = meta.loc[paper_id].to_dict()
        rows.append({"policy_id": policy_id, "paper_id": paper_id, **locate(text, paper)})
    return pd.DataFrame(rows)
