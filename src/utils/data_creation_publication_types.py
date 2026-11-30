"""What kind of item each corpus record is — the record half of the publication rule (D61).

WHY
---
The authors count peer-reviewed works only (D61, 2026-11-29): conference abstracts,
retracted articles and correction notices are not publications, whatever Dimensions types
them as. Two stages use these rules, and they must use the SAME ones:

- stage 11 (version linking) needs the abstract test, so that an abstract Dimensions did not
  type as one is still title-matched to its paper and ranks below it as the canonical record;
- stage 12 (publication filter) classifies every record and then decides, per work, whether
  the work is a publication.

THE RULES
---------
conference abstract  any of: document_type CONFERENCE_ABSTRACT; an ISMRM record (DOI prefix
                     10.58530 — Dimensions types them CONFERENCE_PAPER); an AAIC abstract
                     (Alzheimer's & Dementia DOI 10.1002/alz.0NNNNN, some untyped); a
                     *Proceedings of The
                     Nutrition Society* item in an OCE issue (meeting abstracts, untyped or
                     typed RESEARCH_ARTICLE); a venue named "... Conference Abstracts" (ISEE).
                     Full conference papers (IEEE EMBC, PSB, LNCS/MICCAI chapters) are NOT
                     abstracts — confirmed by the authors 2026-11-30.
correction notice    document_type CORRECTION_ERRATUM only. Titles are not used: "Correction
                     for participation bias ..." is a methods paper.
retracted            the Retraction Watch database lists the record (original DOI or PMID)
                     with nature Retraction, or the title carries a retraction prefix
                     ("RETRACTED:", "RETRACTED ARTICLE:", "[Retracted]", "Retracted:").
                     Neither source is complete alone (2026-11-30: 16 + 3 title-only works).
                     "WITHDRAWN:" is not a retraction (withdrawn preprints); an expression of
                     concern or a correction listed by Retraction Watch is not one either.
retraction notice    the Retraction Watch notice DOI/PMID of a Retraction.
correspondence       LABELLED, NOT EXCLUDED (authors, 2026-11-30: correspondence that uses
                     UK Biobank counts, as a work of its own). A reply, comment or editors'
                     note on another paper, by its title:
                     "Reply", "Reply to ...", "In reply", "Response to ...", "Author(s')
                     Response/Reply", "Comment(s) on ...", "Comment:", "Editor's/Editors'
                     Note", "Letter to the editor", or a title ending "— Authors' reply"
                     (added 2026-11-30; 15 of 15 matches were correspondence). Dimensions'
                     LETTER_TO_EDITOR type is NOT used: it also holds Nature/Nature Genetics
                     "Letters" and research letters, which are research. A letter that only
                     repeats an earlier paper's title is found across records, in stage 12
                     (`data_creation_publication_filter.follow_up_items`).
non-research         news, editorial or digest content. No rule assigns it: only a reviewed
                     entry in P.PUBLICATION_OVERRIDES (e.g. Mental Health Weekly's "In case
                     you haven't heard" news column).

Retraction Watch is read from Crossref's public CSV (keyless; P.RETRACTION_WATCH).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ABSTRACT = "conference_abstract"
CORRECTION = "correction_notice"
RETRACTED = "retracted"
RETRACTION_NOTICE = "retraction_notice"
CORRESPONDENCE = "correspondence"
NON_RESEARCH = "non_research"
PREPRINT = "preprint"
RESEARCH = "research"
RECORD_CLASSES = (PREPRINT, RETRACTED, RETRACTION_NOTICE, CORRECTION, ABSTRACT, CORRESPONDENCE,
                  NON_RESEARCH, RESEARCH)
#: Classes that are not publications when they are a work's canonical record. Correspondence
#: is labelled but COUNTS (authors, 2026-11-30: a letter or reply that uses UK Biobank is a
#: UK Biobank output, and a work of its own) — kept as a class for a sensitivity analysis.
NOT_PUBLICATION = (RETRACTION_NOTICE, CORRECTION, ABSTRACT, NON_RESEARCH)

ISMRM_DOI_PREFIX = "10.58530/"
#: AAIC meeting abstracts in Alzheimer's & Dementia's supplements: 10.1002/alz.0NNNNN.
#: 2026-11-30: 265 typed CONFERENCE_ABSTRACT + 2 untyped; no research article has the form
#: (articles are 10.1002/alz.1NNNN / alz.7NNNN, 5 digits).
_AAIC_DOI = re.compile(r"^10\.1002/alz\.0\d{5}$")
NUTRITION_SOCIETY = "proceedings of the nutrition society"
_OCE_ISSUE = re.compile(r"^\s*OCE\s*\d", re.IGNORECASE)
_CONFERENCE_ABSTRACTS_VENUE = re.compile(r"conference abstracts\s*$", re.IGNORECASE)
_CORRESPONDENCE_TITLE = re.compile(r"""^\s*(?:re\s*:\s*)?(?:
      (?:in\s+)?reply\b | response\s+to\b | responses?\s*: | authors?['’]?\s*(?:reply|response)\b
    | comments?\s+on\b | comment\s*: | editors?['’]?\s*note\b | letter\s+to\s+the\s+editor\b)""",
                                   re.IGNORECASE | re.VERBOSE)
_AUTHORS_REPLY_TAIL = re.compile(r"[—–-]\s*(?:the\s+)?authors?['’]?\s*(?:reply|response)\s*$", re.IGNORECASE)
_RETRACTED_TITLE = re.compile(r"^\s*(?:retracted(?:\s+article)?\s*:|\[\s*retracted\s*\])", re.IGNORECASE)


def _text(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


# =============================================================================
# CONFERENCE ABSTRACTS AND CORRECTION NOTICES
# =============================================================================
def abstract_reason(document_type, doi_n, issue, venue) -> str | None:
    """Why the record is a conference abstract, or None. `doi_n` is a normalised DOI
    (lower case, no resolver prefix); `venue` the source title's name."""
    if _text(document_type).upper() == "CONFERENCE_ABSTRACT":
        return "document_type CONFERENCE_ABSTRACT"
    if _text(doi_n).lower().startswith(ISMRM_DOI_PREFIX):
        return "ISMRM proceedings (DOI 10.58530)"
    if _AAIC_DOI.match(_text(doi_n).lower()):
        return "AAIC abstract (DOI 10.1002/alz.0NNNNN)"
    name = _text(venue)
    if name.lower() == NUTRITION_SOCIETY and _OCE_ISSUE.match(_text(issue)):
        return f"Proc Nutr Soc meeting issue {_text(issue)}"
    if _CONFERENCE_ABSTRACTS_VENUE.search(name):
        return f"venue '{name}'"
    return None


def correction_reason(document_type) -> str | None:
    if _text(document_type).upper() == "CORRECTION_ERRATUM":
        return "document_type CORRECTION_ERRATUM"
    return None


def correspondence_reason(title) -> str | None:
    """Why the title marks a reply, comment or editors' note, or None."""
    text = _text(title)
    if _CORRESPONDENCE_TITLE.match(text) or _AUTHORS_REPLY_TAIL.search(text):
        return "correspondence title"
    return None


def retracted_title(title) -> bool:
    return bool(_RETRACTED_TITLE.match(_text(title)))


# =============================================================================
# RETRACTION WATCH
# =============================================================================
@dataclass
class RetractionWatch:
    """Lookups from Crossref's Retraction Watch CSV: normalised DOI / PMID -> entries, for
    the ORIGINAL papers and for the NOTICES. Each entry is (record id, nature)."""
    original_doi: dict = field(default_factory=dict)
    original_pmid: dict = field(default_factory=dict)
    notice_doi: dict = field(default_factory=dict)
    notice_pmid: dict = field(default_factory=dict)
    source: str = ""
    rows: int = 0

    def lookup(self, doi_n, pmid_n) -> tuple[list, list]:
        """(entries naming the record as the original paper, entries naming it as a notice)."""
        original = [*self.original_doi.get(doi_n, []), *self.original_pmid.get(pmid_n, [])] if (doi_n or pmid_n) else []
        notice = [*self.notice_doi.get(doi_n, []), *self.notice_pmid.get(pmid_n, [])] if (doi_n or pmid_n) else []
        return _unique(original), _unique(notice)


def _unique(entries: list) -> list:
    return list(dict.fromkeys(entries))


def load_retraction_watch(path) -> RetractionWatch:
    """Read the CSV (columns as Crossref publishes them: Record ID, RetractionNature,
    OriginalPaperDOI, OriginalPaperPubMedID, RetractionDOI, RetractionPubMedID)."""
    from utils.data_creation_version_linking import norm_doi, norm_pmid

    path = Path(path)
    frame = pd.read_csv(path, dtype=str, encoding_errors="replace", keep_default_na=False)
    need = {"Record ID", "RetractionNature", "OriginalPaperDOI", "OriginalPaperPubMedID",
            "RetractionDOI", "RetractionPubMedID"}
    missing = need - set(frame.columns)
    if missing:
        raise KeyError(f"{path.name} is not a Retraction Watch export: no {sorted(missing)}")
    rw = RetractionWatch(source=str(path), rows=len(frame))
    columns = ["Record ID", "RetractionNature", "OriginalPaperDOI", "OriginalPaperPubMedID",
               "RetractionDOI", "RetractionPubMedID"]
    for record_id, nature, odoi, opmid, rdoi, rpmid in frame[columns].itertuples(index=False, name=None):
        entry = (_text(record_id), _text(nature))
        for value, norm, target in ((odoi, norm_doi, rw.original_doi),
                                    (opmid, norm_pmid, rw.original_pmid),
                                    (rdoi, norm_doi, rw.notice_doi),
                                    (rpmid, norm_pmid, rw.notice_pmid)):
            key = _rw_key(value, norm)
            if key:
                target.setdefault(key, []).append(entry)
    return rw


def _rw_key(value, norm) -> str | None:
    text = _text(value)
    if not text or text.lower() in {"unavailable", "0"}:
        return None
    return norm(text)


# =============================================================================
# ONE RECORD
# =============================================================================
def record_class(*, type, document_type, doi_n, pmid_n, title, issue, venue,
                 rw: RetractionWatch | None = None) -> tuple[str, str]:
    """(class, reason) for one record; class is one of RECORD_CLASSES. A retraction outranks
    every other class (a retracted abstract is out either way, and the work rule needs to
    see it); then preprint, correction notice, conference abstract, correspondence, research.
    Cross-record rules and hand overrides are applied later, in stage 12."""
    original, notice = rw.lookup(doi_n, pmid_n) if rw is not None else ([], [])
    retractions = [rid for rid, nature in original if nature.lower() == "retraction"]
    if retractions:
        return RETRACTED, f"Retraction Watch {','.join(retractions)}"
    # a notice before the title rule: some notices are titled "Retracted: <original title>"
    notices = [rid for rid, nature in notice if nature.lower() == "retraction"]
    if notices:
        return RETRACTION_NOTICE, f"Retraction Watch notice {','.join(notices)}"
    if retracted_title(title):
        return RETRACTED, "retraction title"
    concern = [rid for rid, nature in original if nature.lower() == "expression of concern"]
    note = f"; expression of concern (Retraction Watch {','.join(concern)})" if concern else ""
    if _text(type) == "preprint":
        return PREPRINT, "type preprint" + note
    reason = correction_reason(document_type)
    if reason:
        return CORRECTION, reason + note
    reason = abstract_reason(document_type, doi_n, issue, venue)
    if reason:
        return ABSTRACT, reason + note
    reason = correspondence_reason(title)
    if reason:
        return CORRESPONDENCE, reason + note
    return RESEARCH, note.lstrip("; ")
