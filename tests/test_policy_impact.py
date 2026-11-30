"""Offline tests for the policy-impact analysis (synthetic frames; no corpus read)."""

import numpy as np
import pandas as pd
import pytest

from utils import data_analysis_04_non_academic_policy_impact as PI


# ---------------------------------------------------------------- definitions
@pytest.mark.parametrize("title, abstract, expected", [
    ("Vitamin D concentrations and COVID-19 infection in UK Biobank", None, True),
    ("Risk factors", "We studied SARS-CoV-2 positivity.", True),
    ("Coronavirus disease 2019 in older adults", None, True),
    ("Blood pressure and stroke", "Influenza pandemic preparedness", False),
])
def test_is_covid(title, abstract, expected):
    assert PI.is_covid(title, abstract) is expected


@pytest.mark.parametrize("title, theme", [
    # precedence: vitamin D before ethnicity before obesity
    ("Vitamin D status, body mass index, ethnicity and COVID-19", "Vitamin D, diet and supplements"),
    ("Ethnic and socioeconomic differences in SARS-CoV-2 infection", "Ethnicity and deprivation"),
    ("Occupation and risk of severe COVID-19", "Occupation and work"),
    ("Shift work is associated with positive COVID-19 status", "Occupation and work"),
    ("Hospital admission and emergency care attendance risk for SARS-CoV-2 delta compared with alpha",
     "Variants and severity"),
    ("SARS-CoV-2 is associated with changes in brain structure in UK Biobank",
     "Long COVID, brain and cognition"),
    # "coronavirus disease 2019" must not land in comorbidity
    ("Coronavirus disease 2019 mortality: revisiting risk factors", "General risk factors and prediction"),
    ("UKB.COVID19: an R package", PI.OTHER_THEME),
])
def test_covid_theme(title, theme):
    assert PI.covid_theme(title) == theme


def test_uk_level():
    assert PI.uk_level("UK Government", "national_government") == "UK government and Parliament"
    assert PI.uk_level("Parliament of United Kingdom", "national_government") == "UK government and Parliament"
    assert PI.uk_level("National Institute for Health and Care Excellence", "guideline_body") == "NICE (England)"
    assert PI.uk_level("Scottish Government", "national_government") == "Devolved government"
    assert PI.uk_level("King's Fund", "ngo_thinktank") == "UK NGO, think tank or professional body"
    assert PI.uk_level("The Alan Turing Institute", "research_series") == "UK research series"
    assert set(PI.UK_LEVEL_ORDER) >= {PI.uk_level(p, t) for p, t in [("x", None), ("UK Government", None)]}


def _org(name, types, cc="GB"):
    return {"name": name, "types": types, "country_code": cc}


def test_org_flags_separates_policy_agencies_from_research_bodies():
    orgs = [_org("University of Oxford", ["Education"]),
            _org("Office for National Statistics", ["Government"]),
            _org("NIHR Oxford Biomedical Research Centre", ["Government"]),
            _org("Oxford University Hospitals NHS Trust", ["Healthcare"]),
            _org("Novartis", ["Company"], "CH")]
    funders = [_org("National Institute for Health and Care Research", ["Government"])]
    f = PI.org_flags(orgs, funders)
    assert f == {"uk_affiliation": True, "n_countries": 2, "uk_policy_agency": True,
                 "uk_gov_research": True, "uk_nhs": True, "company": True, "uk_health_funder": True}
    g = PI.org_flags('[{"name": "Harvard", "types": ["Education"], "country_code": "US"}]', None)
    assert g["uk_affiliation"] is False and g["uk_policy_agency"] is False and g["n_countries"] == 1
    assert not PI.org_flags([], [_org("NIH", ["Government"], "US")])["uk_health_funder"]


# ---------------------------------------------------------------- standardisation
def _panel(rows):
    return pd.DataFrame(rows, columns=["id", "year", "for_l4", "y", "g"])


def test_standardised_comparison_weights_reference_to_group_mix():
    p = _panel([
        # group: two papers in field A, one cited -> observed 0.5
        ("g1", 2020, ["A"], True, True), ("g2", 2020, ["A"], False, True),
        # reference: field A rate 1/4, field B rate 1 (B must not leak into the expectation)
        ("r1", 2020, ["A"], True, False), ("r2", 2020, ["A"], False, False),
        ("r3", 2020, ["A"], False, False), ("r4", 2020, ["A"], False, False),
        ("r5", 2020, ["B"], True, False), ("r6", 2020, ["B"], True, False),
    ])
    res = PI.standardised_comparison(p, p["g"], ~p["g"], "y")
    assert res["observed"] == pytest.approx(0.5)
    assert res["expected"] == pytest.approx(0.25)
    assert res["ratio"] == pytest.approx(2.0)
    assert res["coverage"] == pytest.approx(1.0)


def test_standardised_comparison_fractional_credit_and_coverage():
    p = _panel([
        # one group paper split over A and C; C has no reference papers
        ("g1", 2021, ["A", "C"], True, True),
        ("r1", 2021, ["A"], True, False), ("r2", 2021, ["A"], False, False),
        # the same field in another year is a different stratum
        ("r3", 2020, ["A"], True, False),
        ("x", 2021, [], True, False),  # no field: never enters
    ])
    res = PI.standardised_comparison(p, p["g"], ~p["g"], "y")
    assert res["coverage"] == pytest.approx(0.5)
    assert res["expected"] == pytest.approx(0.5)
    assert res["observed"] == pytest.approx(1.0)


def test_standardised_comparison_bootstrap_brackets_the_estimate():
    rng = np.random.default_rng(1)
    n = 400
    p = pd.DataFrame({"id": [f"p{i}" for i in range(n)], "year": 2020,
                      "for_l4": [["A"]] * n, "g": np.arange(n) < 100})
    p["y"] = np.where(p["g"], rng.random(n) < 0.4, rng.random(n) < 0.1)
    res = PI.standardised_comparison(p, p["g"], ~p["g"], "y", n_boot=60, seed=3)
    assert res["ratio_lo"] < res["ratio"] < res["ratio_hi"]


def test_cumulative_uptake_counts_preprint_lags_as_zero_and_is_monotone():
    p = pd.DataFrame({
        "id": ["g1", "g2", "g3", "r1", "r2"], "year": 2020, "for_l4": [["A"]] * 5,
        "policy": [True, True, False, True, False],
        "lag_first_policy": [-1, 2, np.nan, 3, np.nan],
        "g": [True, True, True, False, False]})
    cum = PI.cumulative_uptake(p, p["g"], ~p["g"], max_k=3)
    assert cum["observed"].tolist() == pytest.approx([1 / 3, 1 / 3, 2 / 3, 2 / 3])
    assert cum["raw_reference"].tolist() == pytest.approx([0, 0, 0, 0.5])
    assert cum["observed"].is_monotonic_increasing


# ---------------------------------------------------------------- A, B, E tables
def _families():
    return pd.DataFrame([
        dict(family_key="f1", genre="guideline", first_year=2020, ukb_ids=["c1"], n_ukb=1, max_refs=20,
             country="United Kingdom", publisher="National Institute for Health and Care Excellence",
             tier="guideline_body"),
        dict(family_key="f2", genre="report", first_year=2020, ukb_ids=["p1"], n_ukb=1, max_refs=100,
             country="Switzerland", publisher="World Health Organization", tier="intergovernmental"),
        dict(family_key="f3", genre="report", first_year=2021, ukb_ids=["c1", "p1"], n_ukb=2, max_refs=100,
             country="United Kingdom", publisher="King's Fund", tier="ngo_thinktank"),
        dict(family_key="f4", genre="working_paper", first_year=2021, ukb_ids=["c1"], n_ukb=1, max_refs=5,
             country="United States", publisher="National Bureau of Economic Research", tier="research_series"),
        dict(family_key="f5", genre="evidence_review", first_year=2021, ukb_ids=["p1"], n_ukb=1, max_refs=4,
             country="Norway", publisher="NIPH", tier="national_government"),
    ])


def _papers():
    return pd.DataFrame({"id": ["c1", "p1"], "covid": [True, False]})


def test_covid_share_by_year_dates_each_issue_by_its_own_year():
    docs = pd.DataFrame([
        # an annual series: only its 2022 edition cites the COVID paper
        dict(family_key="s", year=2019, genre="report", ukb_ids=["p1"]),
        dict(family_key="s", year=2022, genre="report", ukb_ids=["c1"]),
        # two filings of one 2022 document count once
        dict(family_key="w", year=2022, genre="guideline", ukb_ids=["c1"]),
        dict(family_key="w", year=2022, genre="guideline", ukb_ids=["c1"]),
        # not a policy genre
        dict(family_key="n", year=2022, genre="working_paper", ukb_ids=["c1"]),
    ])
    out = PI.covid_share_by_year(docs, _papers()).set_index("policy_year")
    assert out.loc[2019, "families"] == 1 and out.loc[2019, "covid_families"] == 0
    assert out.loc[2022, "families"] == 2 and out.loc[2022, "covid_families"] == 2


def test_uk_footprint_assigns_levels():
    uk = PI.uk_footprint(_families())
    assert dict(zip(uk["family_key"], uk["uk_level"])) == {
        "f1": "NICE (England)", "f3": "UK NGO, think tank or professional body"}


def test_local_publishers_finds_local_bodies_only():
    docs = pd.DataFrame({"country": ["United Kingdom"] * 3 + ["United States"],
                         "publisher": ["Scottish Government", "Manchester City Council",
                                       "NHS England", "Cook County"],
                         "title": list("abcd"), "year": 2021})
    assert PI.local_publishers(docs)["publisher"].tolist() == ["Manchester City Council", "NHS England"]


def test_domestic_international():
    p = pd.DataFrame({"id": list("abcd"), "policy": [True, True, True, False],
                      "uk_policy": [True, True, False, False],
                      "international_policy": [False, True, True, False]})
    out = PI.domestic_international(p)
    assert out.set_index("id")["where_used"].to_dict() == {
        "a": "UK only", "b": "UK and abroad", "c": "Outside the UK only"}


@pytest.mark.parametrize("n_ukb, n_refs, band", [
    (1, 5, "short list (<10 references)"), (2, 10, "UK Biobank ≥10% of references"),
    (3, 100, "3–10%"), (1, 100, "<3% (one source among many)")])
def test_evidence_band(n_ukb, n_refs, band):
    assert PI.evidence_band(n_ukb, n_refs) == band


def test_evidence_position_and_enrichment():
    pos = PI.evidence_position(_families(), _papers())
    assert set(pos["family_key"]) == {"f1", "f2", "f3", "f5"}
    assert pos.set_index("family_key").loc["f1", "cites_covid"]
    enr = PI.genre_enrichment(pos).set_index("genre")
    # f5 (4 refs) is below MIN_REFS; overall share = 4/220
    assert "evidence_review" not in enr.index
    assert enr.loc["guideline", "enrichment"] == pytest.approx((1 / 20) / (4 / 220))
    assert enr.loc["report", "enrichment"] == pytest.approx((3 / 200) / (4 / 220))


# ---------------------------------------------------------------- D
def test_fit_logit_recovers_direction_and_reports_fit():
    rng = np.random.default_rng(0)
    n = 4000
    d = pd.DataFrame({"year": rng.integers(2013, 2024, n), "x": rng.random(n) < 0.3,
                      "z": rng.random(n) < 0.5, "const_col": True})
    logit = -3 + 1.2 * d["x"]
    d["y"] = rng.random(n) < 1 / (1 + np.exp(-logit))
    out = PI.fit_logit(d, "y", ["x", "z", "const_col"]).set_index("term")
    assert "const_col" not in out.index                     # zero variance dropped
    assert out.loc["x", "ci_lo"] > 1.5 and out.loc["z", "ci_lo"] < 1 < out.loc["z", "ci_hi"]
    assert out.attrs["events"] == int(d["y"].sum()) and out.attrs["n"] == n


def test_fit_logit_drops_separating_covariates():
    rng = np.random.default_rng(2)
    n = 3000
    d = pd.DataFrame({"year": 2020, "x": rng.random(n) < 0.4, "rare": np.arange(n) < 20})
    d["y"] = (rng.random(n) < 0.08) & ~d["rare"]          # no event among the rare flag
    out = PI.fit_logit(d, "y", ["x", "rare"])
    assert out.attrs["separated"] == ["rare"] and out["term"].tolist() == ["x"]


def test_funnel_by_field_rates_per_thousand():
    p = pd.DataFrame({"id": list("abc"), "for_l4": [["A"], ["A", "B"], ["B"]],
                      "news_mentions": [1, 0, 0], "any_policy_record": [True, False, True],
                      "policy": [True, False, False], "guideline": False, "uk_policy": False})
    out = PI.funnel_by_field(p).set_index("field")
    assert out.loc["A", "papers"] == 2 and out.loc["A", "news"] == 500
    assert out.loc["B", "any_policy_record"] == 500 and out.loc["B", "policy"] == 0


# ---- 2026-11-25: pickup, region and Layer-2 usage -----------------------------------------
def test_policy_region_rules():
    assert PI.policy_region("Switzerland", "intergovernmental") == "International organisation"
    assert PI.policy_region("United Kingdom", "national_government") == "United Kingdom"
    assert PI.policy_region("France", "ngo_thinktank") == "Other Europe"
    assert PI.policy_region("Japan", "national_government") == "Rest of world"
    assert PI.policy_region(None, None) == "Rest of world"


def test_primary_section_precedence():
    f = PI.primary_section
    assert f(["evidence_review", "recommendation"]) == "Recommendation"
    assert f(["background", "evidence_review"]) == "Evidence review"
    assert f(["annex_table"]) == "Annex or table"
    assert f([]) is None and f(None) is None
    assert PI.FINAL_ORDER[-2:] == ["Reference list only", "Not determinable"]


def _usage():
    import pandas as pd
    coded = pd.DataFrame({
        "policy_id": ["policy.1", "policy.1", "policy.2", "policy.3"],
        "paper_id": ["a", "b", "c", "d"],
        "use": ["in_text", "in_text", "reference_list_only", "not_determinable"],
        "sections": [["evidence_review", "recommendation"], ["background"], [], []],
        "purpose": ["finding", "method_data", "none", "none"],
        "feeds_decision": [True, False, False, False]})
    docs = pd.DataFrame({"id": ["policy.1", "policy.2", "policy.3"],
                         "country": ["United Kingdom", "United States", "Switzerland"],
                         "tier": ["national_government", "national_government", "intergovernmental"],
                         "genre": ["guideline", "report", "working_paper"]})
    return PI.usage_links(coded, docs)


def test_usage_links_one_field_per_column():
    u = _usage().set_index("paper_id")
    assert list(u["section"].fillna("-")) == ["Recommendation", "Background", "-", "-"]
    assert list(u["final"]) == ["Recommendation", "Background", "Reference list only", "Not determinable"]
    assert list(u["genre_label"]) == ["Guideline", "Guideline", "Report", "Working paper"]
    assert list(u["policy_genre"]) == [True, True, True, False]
    assert u.loc["b", "purpose_label"] == "Method or data" and u["purpose_label"].isna().sum() == 2
    summ = PI.usage_summary(u).set_index(["question", "answer"])
    assert summ.loc[("Used in the text?", "Used in the text"), "links"] == 2
    assert summ.loc[("Sections (all coded)", "Evidence review"), "links"] == 1
    assert summ.loc[("Main section (one per link)", "Evidence review"), "links"] == 0
    assert summ.loc[("What for?", "Finding"), "of"] == 2
    assert summ.loc[("Feeds a decision?", "Yes"), "links"] == 1


def test_covid_pickup_counts():
    import pandas as pd
    panel = pd.DataFrame({"covid": [True, True, True, False], "any_policy_record": [True, True, False, True],
                          "policy": [True, False, False, True], "guideline": [True, False, False, False],
                          "uk_policy": [False, False, False, True]})
    out = PI.covid_pickup(panel).set_index("step")["papers"]
    assert list(out) == [3, 2, 1, 1, 0]


def test_usage_figure_draws(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    u = _usage()
    stages = ["region", "genre_label", "use_label", "section", "purpose_label"]
    orders = [PI.REGION_ORDER, PI.GENRE_ORDER, PI.USE_ORDER, PI.SECTION_ORDER, PI.PURPOSE_ORDER]
    fig, ax = plt.subplots()
    PI.alluvial(ax, u, stages, orders, [PI.region_colors(), {}, {}, {}, {}], list("abcde"))
    # nodes 3 + 3 + 3 + 2 + 2; bands 3 (region→genre) + 3 + 2 + 2 (only links used in the
    # text go on past the third column)
    assert len(ax.patches) == 13 + 10
    fig, ax = plt.subplots()
    PI.alluvial(ax, u, stages[:4], orders[:4], [PI.region_colors(), {}, PI.use_colors(), PI.section_colors()],
                list("abcd"), bands="destination")
    assert len(ax.patches) == 11 + 8
    from utils.shared_style import load_style
    style = {**load_style("04_non_academic_policy_impact", activate=False), "save": False}
    PI.figure_usage_sankey(u, style=style)
    tab = PI.usage_table(u, "region")
    assert list(tab["region"]) == ["United Kingdom", "United States", "International organisation"]
    assert list(tab["links"]) == [2, 1, 1]
    PI.marimekko(ax, tab, "region", PI.final_colors())
    labels = ax.get_legend_handles_labels()[1]
    assert labels == ["Recommendation", "Background", "Reference list only", "Not determinable"]
    assert set(PI.final_colors()) == set(PI.FINAL_ORDER)
    plt.close("all")
