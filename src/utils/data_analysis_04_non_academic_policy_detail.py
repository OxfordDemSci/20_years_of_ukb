"""Infrastructure for the policy deep-dive (`04_non_academic_policy_detail.ipynb`).

Part III of `04_non_academic.ipynb` counts policy documents; this module prepares them for
being *read*. It turns the corpus's `policy_documents__*` block into four tables:

``documents``  one row per Dimensions policy record, flattened (publisher, genre, tier,
               UK Biobank papers it cites, share of its reference list they make up);
``families``   records grouped into one document or series (WHO files most items twice;
               NICE splits a guideline into appendices; living guidelines re-issue by date);
``links``      one row per (policy record, UK Biobank paper) pair, with paper metadata;
``candidates`` families ranked by a transparent screening score for detailed reading.

Why the classification exists. Dimensions' "policy documents" are whatever the indexed
policy sources host, and much of it is not policy: all 143 CDC records are staff-authored
journal articles on stacks.cdc.gov, and NBER / CESifo / RIETI items are working papers.
Those cite UK Biobank heavily (the two top citers are a CDC-hosted GWAS review and an NBER
review), so a ranking on UK Biobank citations alone surfaces research, not policy. Every
rule below is a keyword or publisher rule, printed in the notebook, and the score's weights
are module constants so they can be argued with.

Window: the event year of the policy record (`year`), 2013–2025, as D45 applies to every
04 arm. `load_documents(window=False)` returns all records.
"""

from __future__ import annotations

import json
import re
import unicodedata

import numpy as np
import pandas as pd

from utils import shared_paths as P
from utils.shared_analysis_window import filter_analysis_window
from utils.shared_showcase import analysis_unit, apply_unit, unit_columns, work_id_map

# =============================================================================
# Publisher classification
# =============================================================================
#: Bodies whose output is research papers rather than policy, whatever Dimensions files it as.
RESEARCH_SERIES = {
    "National Bureau of Economic Research",
    "Cesifo",
    "Research Institute of Economy, Trade and Industry",
    "The Alan Turing Institute",
}
#: Intergovernmental / supranational bodies (a policy audience of many countries).
INTERGOVERNMENTAL = {
    "World Health Organization",
    "Food and Agriculture Organization of the United Nations",
    "United Nations",
    "United Nations Population Fund",
    "World Bank",
    "Organisation For Economic Co-Operation and Development",
    "International Labour Organization",
    "International Organization for Migration",
    "Publications Office of the European Union",
    "European Agency for Safety and Health at Work",
    "United Nations Economic Commission for Europe",
    "International Transport Forum",
    "Economic Commission for Latin America and the Caribbean",
    "Inter-American Development Bank",
    "Asian Development Bank",
}
#: Bodies whose recommendations bind or directly steer practice (guideline / HTA / regulator).
GUIDELINE_BODIES = {
    "National Institute for Health and Care Excellence",
    "United States Preventive Services Task Force",
    "Canadian Agency for Drugs and Technologies in Health",
    "Office of Environmental Health Hazard Assessment",
    "California Office of Environmental Health Hazard Assessment",  # Dimensions' spelling
    "National Archives and Records Administration",  # Federal Register rules (OSHA ETS)
}

TIER_ORDER = ["guideline_body", "intergovernmental", "national_government",
              "ngo_thinktank", "research_series"]

# =============================================================================
# Genre classification (first matching rule wins; order is the precedence)
# =============================================================================
GENRE_RULES: list[tuple[str, str]] = [
    # An expert consultation's meeting report is where its conclusions are stated, not paperwork.
    ("evidence_review", r"expert consultation"),
    # Literature digests, bulletins and journal issues: they relay research, they decide nothing.
    ("digest", r"weekly update|science update|weekly epidemiological update|health journal|"
               r"communicable disease report|health promotion and chronic disease prevention in "
               r"canada|^oecd [\w ]*(working|policy) papers$|policy papers$"),
    ("administrative", r"register of interests|stakeholder consultation comments|"
                       r"\bfoi\b|meeting paper|^agenda\b|committee papers|^annual report|"
                       r"meeting report|report of (a )?(technical|scientific|scoping)|"
                       r"(equality|island communities|deliverables) impact assessment|^read more$|^respond$|annexes$|"
                       r"^\d{1,2} \w+ \d{4}$|^professor "),
    ("guideline", r"guideline|guidance|recommendation|: screening$|screening$|"
                  r"technical package|position paper|public health goal|notice of adoption|"
                  r"emergency temporary standard|action plan|strateg|framework|roadmap|"
                  r"\bplan\b|toolkit|policy options|playbook|manual|prescribing|"
                  r"quality standards|classification of diabetes"),
    ("evidence_review", r"evidence|systematic review|scoping review|rapid review|"
                        r"literature review|meta-analysis|appraisal|background document|"
                        r"scientific brief|surveillance|\bupdate\b|risk factors for|"
                        r"effects of copd|clinical, pharmacoeconomic|evidence assessment|"
                        r"expert consultation|reading list"),
]
GENRE_ORDER = ["guideline", "evidence_review", "report", "digest", "administrative",
               "research_article", "working_paper"]
#: Genres that are policy in substance; the rest are hosted research, bulletins or paperwork.
POLICY_GENRES = {"guideline", "evidence_review", "report"}

# =============================================================================
# Screening score — every weight is here so it can be changed and re-run
# =============================================================================
TIER_WEIGHT = {"guideline_body": 3.0, "intergovernmental": 3.0, "national_government": 2.5,
               "ngo_thinktank": 1.5, "research_series": 0.3}
GENRE_WEIGHT = {"guideline": 3.0, "evidence_review": 2.5, "report": 2.0,
                "digest": 0.5, "administrative": 0.3, "research_article": 0.3, "working_paper": 0.3}

#: Pseudo-references added to every reference list before the UK Biobank share is taken.
SHARE_PRIOR = 20

_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200e\u200f\u2060\ufeff"), None)
_MONTHS = ("january|february|march|april|may|june|july|august|september|october|"
           "november|december")


# =============================================================================
# Text helpers
# =============================================================================
def normalise_title(title) -> str:
    """Lower-case, accent- and invisible-mark-free, single-spaced title text."""
    if not isinstance(title, str):
        return ""
    text = unicodedata.normalize("NFKC", title).translate(_INVISIBLE)
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def base_title(title) -> str:
    """The title a document shares with its other versions, appendices and translations.

    Strips, in order: NICE's ``" : <appendix>"`` tail, WHO's ``": web annex ..."`` tail,
    trailing issue dates (``", 15 September 2022"``, ``"published on 09/30/2021"``), a
    duplicated ``"X - X"`` title, a trailing ``"- canada.ca"`` site name, and then all
    punctuation. Years in the body are kept: ``base_title`` identifies a *document*;
    `series_title` drops years too.
    """
    t = normalise_title(title)
    t = re.sub(r"\s:\s.*$", "", t)                      # NICE "Guideline : Appendix B"
    t = re.sub(r":\s*web annex.*$", "", t)              # WHO guideline web annexes
    t = re.sub(r"\s-\s*canada\.ca$", "", t)
    t = re.sub(rf",?\s*(\d{{1,2}}\s+)?({_MONTHS})\s+\d{{4}}$", "", t)
    t = re.sub(r":?\s*published on \d{1,2}/\d{1,2}/\d{4}$", "", t)
    parts = [p.strip() for p in t.split(" - ")]
    if len(parts) == 2 and parts[0] and parts[1].startswith(parts[0][:25]):
        t = parts[0]                                    # CADTH "X - X"
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def series_title(title) -> str:
    """`base_title` with standalone years and year ranges removed (annual series)."""
    t = re.sub(r"\b(19|20)\d{2}(\s(19|20)?\d{2})?\b", " ", base_title(title))
    return re.sub(r"\s+", " ", t).strip()


def _get(obj, key):
    return obj.get(key) if isinstance(obj, dict) else None


def _as_obj(value):
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


# =============================================================================
# Classification
# =============================================================================
def publisher_tier(name: str | None, org_types) -> str:
    if name in RESEARCH_SERIES:
        return "research_series"
    if name in GUIDELINE_BODIES:
        return "guideline_body"
    if name in INTERGOVERNMENTAL:
        return "intergovernmental"
    if isinstance(org_types, (list, tuple, np.ndarray)) and "Government" in list(org_types):
        return "national_government"
    return "ngo_thinktank"


def classify_genre(title: str, publisher: str | None, linkout: str | None) -> str:
    """One genre per record from its title, publisher and host (see GENRE_RULES)."""
    t = normalise_title(title)
    host = linkout or ""
    if publisher in RESEARCH_SERIES:
        return "research_article" if publisher == "The Alan Turing Institute" else "working_paper"
    if "working paper" in t:
        return "working_paper"
    if "stacks.cdc.gov" in host and not re.search(r"update|weekly|mmwr|surveillance summar|"
                                                  r"science brief", t):
        return "research_article"
    if publisher == "United States Preventive Services Task Force":
        return "guideline"
    for genre, pattern in GENRE_RULES:
        if re.search(pattern, t):
            return genre
    return "report"


# =============================================================================
# Loaders
# =============================================================================
def names_ukb(title, abstract) -> bool:
    """Does the paper name UK Biobank in its title or abstract?

    The corpus is every publication Dimensions ties to UK Biobank, which includes consortium
    meta-analyses and methods papers where UK Biobank is one input among many (the Global
    BMI Mortality Collaboration, "Brain charts for the human lifespan"). A policy document
    citing such a paper is weaker evidence of UK Biobank's influence; this flag lets a case
    study say which kind of paper it rests on. It is a text test, so it under-counts.
    """
    text = " ".join(t for t in (title, abstract) if isinstance(t, str)).lower()
    return bool(re.search(r"uk ?biobank|united kingdom biobank|\bukb\b", text))


def corpus_papers(columns=("id", "year", "title", "journal", "times_cited",
                           "field_citation_ratio", "altmetric"), unit=None) -> pd.DataFrame:
    """Corpus papers in the unit of analysis (papers unless set otherwise) with the metadata
    a policy reader needs (journal title flattened; `names_ukb` added whenever the title is
    read)."""
    read = list(columns) + (["abstract"] if "title" in columns else [])
    unit = analysis_unit(unit)
    frame = apply_unit(pd.read_parquet(P.SHOWCASE_PLUS, columns=unit_columns(read, unit)), unit)[read]
    if "journal" in frame:
        frame["journal"] = frame["journal"].map(lambda v: _get(_as_obj(v), "title"))
    if "abstract" in frame:
        frame["names_ukb"] = [names_ukb(t, a) for t, a in zip(frame["title"], frame["abstract"])]
        frame = frame.drop(columns="abstract")
    return frame


def load_documents(window: bool = True, papers: pd.DataFrame | None = None) -> pd.DataFrame:
    """One flat row per policy record, with UK Biobank linkage and classification."""
    from utils.data_analysis_04_non_academic_sources import policy_records

    raw = policy_records()
    if window:
        raw = filter_analysis_window(raw, year_col="year", date_col=None)
    papers = corpus_papers(("id",)) if papers is None else papers
    ukb = set(papers["id"])
    # A document citing a preprint cites that preprint's work: map before intersecting.
    work_of = {} if analysis_unit() == "records" else work_id_map()

    org = raw["publisher_org"].map(_as_obj)
    pub_ids = raw["publication_ids"].map(_as_obj).map(lambda v: list(v) if isinstance(v, (list, np.ndarray)) else [])
    out = pd.DataFrame({
        "id": raw["id"].values,
        "year": raw["year"].astype(int).values,
        "title": raw["title"].values,
        "publisher": org.map(lambda o: _get(o, "name")).values,
        "publisher_acronym": org.map(lambda o: _get(o, "acronym")).values,
        "publisher_id": org.map(lambda o: _get(o, "id")).values,
        "country": org.map(lambda o: _get(o, "country_name")).values,
        "org_types": org.map(lambda o: _get(o, "types")).values,
        "linkout": raw["linkout"].values,
        "dimensions_url": raw["dimensions_url"].values,
        "n_refs": pub_ids.map(len).values,
        "ukb_ids": pub_ids.map(lambda ids: sorted({work_of.get(i, i) for i in ids} & ukb)).values,
    })
    out["publisher_short"] = out["publisher_acronym"].fillna(out["publisher"])
    out["n_ukb"] = out["ukb_ids"].map(len)
    out["ukb_share"] = out["n_ukb"] / out["n_refs"].where(out["n_refs"] > 0)
    out["tier"] = [publisher_tier(n, t) for n, t in zip(out["publisher"], out["org_types"])]
    out["genre"] = [classify_genre(t, p, l) for t, p, l in
                    zip(out["title"], out["publisher"], out["linkout"])]
    out["base_title"] = out["title"].map(base_title)
    out["series_title"] = out["title"].map(series_title)
    out["family_key"] = out["publisher_id"].fillna("?") + "|" + out["series_title"]
    return out.drop(columns="org_types").sort_values(["publisher", "year", "title"]).reset_index(drop=True)


def build_links(documents: pd.DataFrame, papers: pd.DataFrame) -> pd.DataFrame:
    """One row per (policy record, cited UK Biobank paper), with the paper's metadata."""
    long = documents[["id", "family_key", "year", "publisher_short", "tier", "genre", "ukb_ids"]] \
        .explode("ukb_ids").dropna(subset=["ukb_ids"]) \
        .rename(columns={"id": "policy_id", "year": "policy_year", "ukb_ids": "paper_id"})
    meta = papers.rename(columns={"id": "paper_id", "year": "paper_year", "title": "paper_title"})
    long = long.merge(meta, on="paper_id", how="left")
    long["lag_years"] = long["policy_year"] - long["paper_year"]
    return long.reset_index(drop=True)


def build_families(documents: pd.DataFrame) -> pd.DataFrame:
    """Collapse records into documents/series. The genre of a family is its best genre.

    When a family holds any policy-genre record, its UK Biobank papers, `max_refs` and lead
    record come from those records only: a NICE register of interests or a consultation
    table filed beside the guideline does not add citations to it. `n_ukb_all` keeps the
    union over every record. `n_issues` counts distinct (title, year) pairs, so WHO's
    duplicate IRIS filings of one document count once.
    """
    rank = {g: i for i, g in enumerate(GENRE_ORDER)}
    rows = []
    for key, grp in documents.groupby("family_key", sort=False):
        ukb_all = set().union(*grp["ukb_ids"].map(set))
        policy = grp.loc[grp["genre"].isin(POLICY_GENRES)]
        core = policy if len(policy) else grp
        ukb = sorted(set().union(*core["ukb_ids"].map(set)))
        best_genre = min(grp["genre"], key=lambda g: rank[g])
        lead = core.sort_values(["n_ukb", "n_refs", "year"], ascending=[False, False, False]).iloc[0]
        rows.append({
            "family_key": key,
            "title": lead["title"],
            "publisher": lead["publisher"],
            "publisher_short": lead["publisher_short"],
            "country": lead["country"],
            "tier": lead["tier"],
            "genre": best_genre,
            "n_records": len(grp),
            "n_issues": len(grp[["base_title", "year"]].drop_duplicates()),
            "n_distinct_titles": grp["base_title"].nunique(),
            "first_year": int(grp["year"].min()),
            "last_year": int(grp["year"].max()),
            "n_ukb": len(ukb),
            "n_ukb_all": len(ukb_all),
            "max_refs": int(core["n_refs"].max()),
            "ukb_share": len(ukb) / max(int(core["n_refs"].max()), 1),
            "ukb_ids": ukb,
            "record_ids": list(grp["id"]),
            "linkout": lead["linkout"],
        })
    return pd.DataFrame(rows)


def score_families(families: pd.DataFrame) -> pd.DataFrame:
    """Screening score = authority × genre × UK Biobank depth × reach. Not a measure.

    * authority — `TIER_WEIGHT[tier]`; genre — `GENRE_WEIGHT[genre]`;
    * depth — ``1 + log2(1 + n_ukb)`` plus ``2 × n_ukb / (max_refs + SHARE_PRIOR)``: a short
      reference list in which UK Biobank is a large part counts for more than one entry
      among 1,000, but the prior stops a 1-reference metadata stub from scoring as 100%;
    * reach — ``1 + 0.25·log2(n_issues)``: re-issues and versions, not duplicate filings.
    The components are kept as columns so the ranking can be read, not just obeyed.
    """
    out = families.copy()
    out["w_authority"] = out["tier"].map(TIER_WEIGHT)
    out["w_genre"] = out["genre"].map(GENRE_WEIGHT)
    out["w_depth"] = 1 + np.log2(1 + out["n_ukb"]) + 2 * out["n_ukb"] / (out["max_refs"] + SHARE_PRIOR)
    issues = out["n_issues"] if "n_issues" in out else out["n_records"]
    out["w_reach"] = 1 + 0.25 * np.log2(issues)
    out["score"] = out[["w_authority", "w_genre", "w_depth", "w_reach"]].prod(axis=1)
    return out.sort_values("score", ascending=False).reset_index(drop=True)


# =============================================================================
# Reading aids
# =============================================================================
def find_families(families: pd.DataFrame, pattern: str, publisher: str | None = None) -> pd.DataFrame:
    """Families whose title matches `pattern` (case-insensitive regex), optionally limited
    to a publisher name or acronym. Shortlists are written as patterns, not family keys,
    so they survive a data refresh that renumbers nothing but re-orders everything."""
    hit = families["title"].str.contains(pattern, case=False, regex=True, na=False)
    if publisher is not None:
        hit &= families["publisher"].eq(publisher) | families["publisher_short"].eq(publisher)
    return families.loc[hit]


def candidate_profile(family_key: str, families: pd.DataFrame, documents: pd.DataFrame,
                      links: pd.DataFrame) -> dict:
    """Everything needed to start reading one candidate: its records and the UK Biobank
    papers it cites, most-cited first."""
    fam = families.loc[families["family_key"] == family_key].iloc[0]
    recs = documents.loc[documents["family_key"] == family_key,
                         ["id", "year", "title", "genre", "n_refs", "n_ukb", "linkout"]]
    papers = (links.loc[links["family_key"] == family_key]
              .drop_duplicates("paper_id")
              .loc[:, ["paper_id", "paper_year", "paper_title", "journal", "times_cited",
                       "field_citation_ratio", "names_ukb", "lag_years"]]
              .sort_values("times_cited", ascending=False))
    return {"family": fam, "records": recs.reset_index(drop=True),
            "ukb_papers": papers.reset_index(drop=True)}


def most_policy_cited_papers(links: pd.DataFrame, top: int = 25) -> pd.DataFrame:
    """UK Biobank papers ranked by the number of distinct policy *families* citing them.

    `n_policy_families` counts the families in which at least one record citing the paper
    has a policy genre (`POLICY_GENRES`); the ranking is on it first, since research hosted
    as "policy" (CDC articles, NBER papers) would otherwise lead. `n_records` counts records
    before families are collapsed."""
    n_records = links.groupby("paper_id")["policy_id"].nunique()
    fam = (links.assign(is_policy=links["genre"].isin(POLICY_GENRES))
           .groupby(["paper_id", "family_key"], as_index=False)
           .agg(is_policy=("is_policy", "any"), publisher_short=("publisher_short", "first")))
    meta = links.drop_duplicates("paper_id").set_index("paper_id")[
        ["paper_title", "paper_year", "journal", "times_cited", "names_ukb"]]
    agg = (fam.groupby("paper_id")
           .agg(n_families=("family_key", "nunique"), n_publishers=("publisher_short", "nunique"),
                n_policy_families=("is_policy", "sum"))
           .assign(n_records=n_records)
           .join(meta)
           .sort_values(["n_policy_families", "n_families", "n_publishers"], ascending=False))
    cols = ["n_policy_families", "n_families", "n_records", "n_publishers"]
    return agg[cols + list(meta.columns)].head(top).reset_index()


def policy_lags(links: pd.DataFrame) -> pd.Series:
    """Policy-year minus paper-year, one value per (policy family, paper) in a policy genre,
    so a document filed twice or re-issued yearly is not counted repeatedly."""
    sub = links.loc[links["genre"].isin(POLICY_GENRES)]
    return sub.groupby(["family_key", "paper_id"])["lag_years"].min()


def export(frame: pd.DataFrame, name: str) -> str:
    """Write a deliverable table under `P.TABLE_POLICY_DETAIL`; list cells as JSON."""
    P.TABLE_POLICY_DETAIL.mkdir(parents=True, exist_ok=True)
    path = P.TABLE_POLICY_DETAIL / f"{name}.csv"
    frame.map(lambda v: json.dumps(list(v)) if isinstance(v, (list, tuple, np.ndarray)) else v) \
        .to_csv(path, index=False)
    return P.raw_path(path)
