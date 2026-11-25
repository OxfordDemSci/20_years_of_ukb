"""Offline tests for the policy deep-dive infrastructure (no corpus read)."""

import pandas as pd
import pytest

from utils import data_analysis_04_non_academic_policy_detail as PD


@pytest.mark.parametrize("title, expected", [
    # NICE splits a guideline into " : <appendix>" records
    ("Type 1 diabetes in adults: diagnosis and management : Appendix A1: Summary (NG17)",
     "type 1 diabetes in adults diagnosis and management"),
    # WHO living guideline re-issued by date
    ("Clinical management of COVID-19: living guideline, 18 August 2023",
     "clinical management of covid 19 living guideline"),
    # WHO IRIS invisible direction marks
    ("Eastern Mediterranean Health Journal [‎2021; Vol.27, Issue 7]‎",
     "eastern mediterranean health journal 2021 vol 27 issue 7"),
    # CADTH "X - X" duplicated title
    ("Hearing Aids and Dementia - Hearing Aids and Dementia", "hearing aids and dementia"),
    # WHO guideline web annexes
    ("Risk reduction of cognitive decline and dementia: WHO guidelines: web annex D: evidence",
     "risk reduction of cognitive decline and dementia who guidelines"),
])
def test_base_title(title, expected):
    assert PD.base_title(title) == expected


def test_series_title_drops_years_only():
    assert PD.series_title("State of Obesity 2021: Better Policies") == \
        PD.series_title("State of Obesity 2024: Better Policies")
    assert PD.series_title("Human Development Report 2021-22") == "human development report"
    assert PD.series_title("COVID-19 and the 2nd wave") == "covid 19 and the 2nd wave"


@pytest.mark.parametrize("title, publisher, linkout, genre", [
    ("Education and Dementia Risk", "National Bureau of Economic Research", "https://www.nber.org/x", "working_paper"),
    ("A GWAS of lipids", "Centers for Disease Control and Prevention", "https://stacks.cdc.gov/view/1", "research_article"),
    ("COVID-19 weekly update: genomics", "Centers for Disease Control and Prevention", "https://stacks.cdc.gov/view/2", "digest"),
    ("Eating Disorders in Adolescents and Adults: Screening", "United States Preventive Services Task Force", None, "guideline"),
    ("COVID-19 rapid guideline: vitamin D", "National Institute for Health and Care Excellence", None, "guideline"),
    ("Obesity : Appendix B: Stakeholder consultation comments table", "National Institute for Health and Care Excellence", None, "administrative"),
    ("Asthma and COVID-19: scientific brief", "World Health Organization", None, "evidence_review"),
    ("WHO European Regional Obesity Report 2022", "World Health Organization", None, "report"),
    # substantive documents the administrative rules must not swallow
    ("Joint FAO/WHO expert consultation on the risks and benefits of fish consumption: meeting report, Rome, 9–13 October 2023",
     "World Health Organization", None, "evidence_review"),
    ("Advancing the global agenda on prevention and control of noncommunicable diseases 2000 to 2020",
     "World Health Organization", None, "report"),
    ("Chief Medical Officer annual report 2018: better health within reach", "HM Government", None, "report"),
    ("Minimum Unit Pricing of Alcohol – Continuation and Future Pricing Business and Regulatory Impact Assessment",
     "Scottish Government", None, "report"),
    # ... while procedural paperwork stays administrative
    ("Stroke Improvement Plan 2023 - 2028 - Equality Impact Assessment – Results", "Scottish Government", None, "administrative"),
    ("Annual Report 2019", "Norwegian Institute of Public Health", None, "administrative"),
    ("Agenda 5 - Vaccine Prioritisation Update - 18 February 2021", "Government of Ireland", None, "administrative"),
])
def test_classify_genre(title, publisher, linkout, genre):
    assert PD.classify_genre(title, publisher, linkout) == genre


def test_publisher_tier():
    assert PD.publisher_tier("World Health Organization", ["Government"]) == "intergovernmental"
    assert PD.publisher_tier("National Institute for Health and Care Excellence", ["Government"]) == "guideline_body"
    assert PD.publisher_tier("Scottish Government", ["Government"]) == "national_government"
    assert PD.publisher_tier("RAND Corporation", ["Nonprofit"]) == "ngo_thinktank"
    assert PD.publisher_tier("National Bureau of Economic Research", ["Nonprofit"]) == "research_series"
    assert PD.publisher_tier("California Office of Environmental Health Hazard Assessment", ["Government"]) == "guideline_body"


def test_names_ukb():
    assert PD.names_ukb("Vitamin D and COVID-19 in UK Biobank", None)
    assert PD.names_ukb("Something", "We used the UKBiobank cohort.")
    assert not PD.names_ukb("BMI and 22 cancers in 5.24 million UK adults", "CPRD data")


def _docs():
    rows = [
        # two WHO filings of one report -> one family, union of UK Biobank ids
        dict(id="p1", year=2022, title="Obesity Report 2022", publisher="World Health Organization",
             publisher_id="grid.who", tier="intergovernmental", genre="report", n_refs=100, ukb_ids=["a", "b"]),
        dict(id="p2", year=2022, title="Obesity Report 2022", publisher="World Health Organization",
             publisher_id="grid.who", tier="intergovernmental", genre="report", n_refs=100, ukb_ids=["b", "c"]),
        dict(id="p3", year=2021, title="A GWAS", publisher="National Bureau of Economic Research",
             publisher_id="grid.nber", tier="research_series", genre="working_paper", n_refs=50, ukb_ids=["a", "b", "c", "d"]),
    ]
    d = pd.DataFrame(rows)
    d["publisher_short"] = d["publisher"]
    d["country"] = None
    d["linkout"] = None
    d["n_ukb"] = d["ukb_ids"].map(len)
    d["base_title"] = d["title"].map(PD.base_title)
    d["series_title"] = d["title"].map(PD.series_title)
    d["family_key"] = d["publisher_id"] + "|" + d["series_title"]
    return d


def test_families_merge_and_union():
    fam = PD.build_families(_docs()).set_index("publisher")
    who = fam.loc["World Health Organization"]
    assert who["n_records"] == 2 and who["n_ukb"] == 3 and who["ukb_ids"] == ["a", "b", "c"]


def test_score_prefers_policy_over_working_paper_with_more_ukb():
    fam = PD.score_families(PD.build_families(_docs()))
    assert fam.iloc[0]["publisher"] == "World Health Organization"
    assert set(fam.columns) >= {"w_authority", "w_genre", "w_depth", "w_reach", "score"}


def test_share_prior_tames_one_reference_stub():
    fam = pd.DataFrame({"tier": ["intergovernmental"] * 2, "genre": ["report"] * 2,
                        "n_ukb": [1, 4], "max_refs": [1, 200], "n_records": [1, 1]})
    scored = PD.score_families(fam)
    assert scored.iloc[0]["n_ukb"] == 4


def test_links_and_paper_ranking():
    docs = _docs()
    papers = pd.DataFrame({"id": list("abcd"), "year": [2018] * 4, "title": list("ABCD"),
                           "journal": None, "times_cited": [10, 20, 30, 40],
                           "field_citation_ratio": 1.0, "names_ukb": True})
    links = PD.build_links(docs, papers)
    assert len(links) == 2 + 2 + 4 and (links["lag_years"] >= 3).all()
    top = PD.most_policy_cited_papers(links).set_index("paper_id")
    # 'b' is cited by both WHO records (one family) and NBER -> 2 families, 1 policy family
    assert top.loc["b", "n_families"] == 2 and top.loc["b", "n_policy_families"] == 1


def test_family_ignores_citations_from_administrative_records():
    # NICE ES28: the evidence review cites one paper; a 1-reference register of interests
    # filed beside it cites another, which must not be credited to the evidence review.
    d = _docs().iloc[:0].copy()
    rows = [dict(id="n1", year=2020, title="Vitamin D for COVID-19 : Evidence review", genre="evidence_review",
                 n_refs=10, ukb_ids=["a"]),
            dict(id="n2", year=2020, title="Vitamin D for COVID-19 : Register of interests", genre="administrative",
                 n_refs=1, ukb_ids=["z"])]
    d = pd.DataFrame(rows).assign(publisher="NICE", publisher_short="NICE", publisher_id="grid.nice",
                                  tier="guideline_body", country=None, linkout=None)
    d["n_ukb"] = d["ukb_ids"].map(len)
    d["base_title"] = d["title"].map(PD.base_title)
    d["series_title"] = d["title"].map(PD.series_title)
    d["family_key"] = d["publisher_id"] + "|" + d["series_title"]
    fam = PD.build_families(d).iloc[0]
    assert fam["n_records"] == 2 and fam["genre"] == "evidence_review"
    assert fam["ukb_ids"] == ["a"] and fam["n_ukb_all"] == 2 and fam["max_refs"] == 10


def test_duplicate_filings_add_no_reach():
    fam = PD.build_families(_docs())
    who = fam.set_index("publisher").loc["World Health Organization"]
    assert who["n_records"] == 2 and who["n_issues"] == 1
    assert PD.score_families(fam).set_index("publisher").loc["World Health Organization", "w_reach"] == 1.0


def test_paper_ranking_counts_records_and_ranks_policy_first():
    docs = _docs()
    papers = pd.DataFrame({"id": list("abcd"), "year": [2018] * 4, "title": list("ABCD"),
                           "journal": None, "times_cited": [10, 20, 30, 40],
                           "field_citation_ratio": 1.0, "names_ukb": True})
    top = PD.most_policy_cited_papers(PD.build_links(docs, papers))
    # 'b' sits in two WHO records of one family plus NBER: 3 records, 2 families
    assert top.set_index("paper_id").loc["b", "n_records"] == 3
    # 'd' is cited only by the NBER working paper, so it ranks below every policy-cited paper
    assert top["paper_id"].iloc[-1] == "d"


def test_policy_lags_one_per_family_paper():
    docs = _docs()
    papers = pd.DataFrame({"id": list("abcd"), "year": [2018] * 4, "title": list("ABCD"),
                           "journal": None, "times_cited": 1, "field_citation_ratio": 1.0, "names_ukb": True})
    lags = PD.policy_lags(PD.build_links(docs, papers))
    assert len(lags) == 3 and (lags == 4).all()   # WHO family x {a, b, c}; NBER excluded
