"""How UK Biobank evidence reaches policy (`04_non_academic_policy_impact.ipynb`).

Part III of `04_non_academic.ipynb` counts the policy documents that cite UK Biobank, and
`04_non_academic_policy_detail.ipynb` sorts them for reading. This module asks the
questions a count cannot answer, on the same data and nothing new:

A  **COVID-19 as an emergency test.** Did UK Biobank's COVID research reach policy more
   often and faster than its other research, once field and year are held fixed?
   Which findings travelled, and to whom?
D  **What predicts policy uptake?** One row per corpus paper; a funnel by field and a
   logistic model on characteristics fixed at publication (topic, field, openness, team
   composition, funder), then with attention added.
B  **The UK domestic pathway.** Which levels of UK government cite UK Biobank, which
   findings are used at home rather than abroad, and whether papers co-produced with UK
   public bodies (agencies, NHS, health-department funders) are taken up more by UK policy.
E  **Evidence position.** Where in the policy record UK Biobank sits: its share of each
   document's reference list, and whether guidelines and evidence reviews draw on it more
   than reports do (genre enrichment). Reading the citing passages themselves needs the
   full texts, which this project does not hold; the codebook is in the notebook.

Every comparison against "other UK Biobank papers" is **field- and year-standardised**
(`standardised_comparison`): the reference rate in each (publication year, FoR L4 field)
stratum is weighted to the comparison group's own field and year mix, with fractional
field credit (1 / number of the paper's L4 fields). Without that, COVID papers, which sit in
epidemiology and public health where policy citation is common anyway, would look more
policy-relevant than they are.

What a "policy citation" is: the Dimensions route (a policy document's reference list
contains the paper), split by the genre and tier rules of the policy-detail module. It is
use, not credit (`doc/data/policy.md`), and its source list is Dimensions', which covers
WHO, CDC, NICE and national governments well and UK local bodies hardly at all — so a zero
for local policy is a coverage statement, not a finding.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from utils import data_analysis_04_non_academic_policy_detail as PD
from utils import shared_paths as P
from utils.shared_analysis_window import ANALYSIS_END_YEAR, FIRST_FULL_YEAR, LAST_FULL_YEAR, filter_analysis_window
from utils.shared_for import split_for_levels

# =============================================================================
# Definitions — every rule is a module constant so it can be printed and argued with
# =============================================================================
#: A COVID-19 paper names the disease or the virus in its title or abstract. RCDC tags
#: only ~50 of the ~670 such papers, so the category is not used.
COVID_PATTERN = (r"covid|sars-cov-2|sars cov 2|2019-ncov|coronavirus disease 2019|"
                 r"novel coronavirus")

#: COVID research themes, from the paper TITLE; first match wins, so order is precedence.
COVID_THEMES: list[tuple[str, str]] = [
    ("Long COVID, brain and cognition", r"long covid|post-covid|post-acute|brain|cognit|"
                                        r"neuro|imaging"),
    ("Vaccination and immunity", r"vaccin|antibod|serolog|immunity|immune response"),
    ("Variants and severity", r"delta|alpha|omicron|variant of concern|b\.1\.|"
                              r"hospital admission and emergency"),
    ("Occupation and work", r"occupation|worker|employ|\bjob|shift work|working shifts"),
    ("Surveillance, testing and restrictions", r"test results|linkage|surveillance|lockdown|"
                                               r"restrictions|diagnostic covid-19 tests"),
    ("Air pollution and environment", r"air pollution|pollutant|environmental|green space"),
    ("Vitamin D, diet and supplements", r"vitamin|diet|nutri|supplement|coffee|fish oil|"
                                        r"zinc|vegetarian"),
    ("Ethnicity and deprivation", r"ethnic|black|asian|minorit|socio|depriv|inequal|income|"
                                  r"education|disadvantag"),
    ("Obesity and cardiometabolic", r"obes|body mass|\bbmi\b|adipos|diabet|cardio|"
                                    r"hypertens|metabolic|lipid|blood pressure"),
    ("Lifestyle", r"physical activity|smok|alcohol|sleep|walk|fitness|sedentary|"
                  r"lifestyle|grip strength"),
    ("Genetics", r"genet|genom|gwas|mendelian|apoe|\babo\b|polygenic|blood group|"
                 r"heritab"),
    ("Mental health", r"mental|depress|anxiety|psychiat|loneli|well-being|wellbeing"),
    # Not "disease": every "coronavirus disease 2019" title would match.
    ("Comorbidity and medication", r"comorbid|multimorbid|medicat|drug|statin|frailty|"
                                   r"kidney|asthma|copd|cancer|dementia|arthritis|gout|"
                                   r"sickle cell|liver|acid suppress|sepsis"),
    ("General risk factors and prediction", r"risk factor|predict|hospitali[sz]|mortality|"
                                            r"severity|older age|aging|ageing"),
]
OTHER_THEME = "Other risk factors and outcomes"

#: UK publishers by level of government. NICE issues guidance for England (and some for
#: Wales); it is kept as its own level because its guidance steers NHS practice directly.
UK_WIDE = {"UK Government", "HM Government", "Parliament of United Kingdom"}
UK_GUIDELINE = {"National Institute for Health and Care Excellence"}
UK_DEVOLVED = {"Scottish Government", "Public Health Scotland", "Welsh Government",
               "Northern Ireland Executive", "Public Health Wales", "Department of Health (Northern Ireland)"}
UK_LEVEL_ORDER = ["UK government and Parliament", "NICE (England)", "Devolved government",
                  "UK NGO, think tank or professional body", "UK research series"]
#: Publisher-name markers of local or NHS-operational policy. None occur in the current
#: Dimensions source list; the notebook prints the check rather than assuming it.
UK_LOCAL_PATTERN = (r"council|borough|county|city of|nhs|integrated care|clinical "
                    r"commissioning|health board|public health england|uk health security|"
                    r"director of public health|combined authority|greater london authority")

#: UK public bodies that make or apply policy (as opposed to NIHR centres, MRC units and
#: other research organisations GRID also types "Government").
UK_POLICY_AGENCY = (r"office for national statistics|public health (england|scotland|wales|agency)|"
                    r"uk health security|health and safety executive|department (of|for)|"
                    r"\bministry\b|cabinet office|hm treasury|nhs england|nhs digital|"
                    r"nhs scotland|food standards|government|met office|"
                    r"medicines and healthcare products regulatory|environment agency|"
                    r"care quality commission|national records of scotland|information services division")
#: UK funders that are health departments or answer to one.
UK_HEALTH_FUNDER = (r"national institute for health (and care )?research|department of health|"
                    r"public health england|uk health security|chief scientist office|"
                    r"health and care research wales|public health agency|\bnhs\b")

#: Paper years the uptake model uses: two full calendar years of exposure before 2025 ends.
MODEL_YEARS = (FIRST_FULL_YEAR, LAST_FULL_YEAR - 2)
#: Early years pooled into one fixed effect (few papers, near-zero events).
POOL_BEFORE = 2016
#: A FoR L2 division gets its own indicator in the model when it holds this many papers.
MIN_DIVISION_PAPERS = 500

# =============================================================================
# Helpers
# =============================================================================
def _json(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, np.ndarray):
        return list(value)
    return value


def _dicts(value) -> list[dict]:
    obj = _json(value)
    return [o for o in obj if isinstance(o, dict)] if isinstance(obj, list) else []


def is_covid(title, abstract=None) -> bool:
    text = " ".join(t for t in (title, abstract) if isinstance(t, str)).lower()
    return bool(re.search(COVID_PATTERN, text))


def covid_theme(title) -> str:
    t = title.lower() if isinstance(title, str) else ""
    for theme, pattern in COVID_THEMES:
        if re.search(pattern, t):
            return theme
    return OTHER_THEME


def uk_level(publisher: str | None, tier: str | None) -> str:
    """The level of UK policy a UK publisher speaks for (see `UK_LEVEL_ORDER`)."""
    if publisher in UK_WIDE:
        return UK_LEVEL_ORDER[0]
    if publisher in UK_GUIDELINE:
        return UK_LEVEL_ORDER[1]
    if publisher in UK_DEVOLVED:
        return UK_LEVEL_ORDER[2]
    if tier == "research_series":
        return UK_LEVEL_ORDER[4]
    return UK_LEVEL_ORDER[3]


def org_flags(research_orgs, funders) -> dict:
    """Team and funder composition of one paper, from the corpus's GRID organisations."""
    orgs, funs = _dicts(research_orgs), _dicts(funders)
    gb = [o for o in orgs if o.get("country_code") == "GB"]
    gov_gb = [o for o in gb if "Government" in (o.get("types") or [])]
    return {
        "uk_affiliation": bool(gb),
        "n_countries": len({o.get("country_code") for o in orgs if o.get("country_code")}),
        "uk_policy_agency": any(re.search(UK_POLICY_AGENCY, (o.get("name") or "").lower())
                                for o in gov_gb),
        "uk_gov_research": any(not re.search(UK_POLICY_AGENCY, (o.get("name") or "").lower())
                               for o in gov_gb),
        "uk_nhs": any("Healthcare" in (o.get("types") or []) for o in gb),
        "company": any("Company" in (o.get("types") or []) for o in orgs),
        "uk_health_funder": any(o.get("country_code") == "GB"
                                and re.search(UK_HEALTH_FUNDER, (o.get("name") or "").lower())
                                for o in funs),
    }


def export(frame: pd.DataFrame, name: str) -> str:
    """Write a deliverable table under `P.TABLE_POLICY_IMPACT`; list cells as JSON."""
    P.TABLE_POLICY_IMPACT.mkdir(parents=True, exist_ok=True)
    path = P.TABLE_POLICY_IMPACT / f"{name}.csv"
    frame.map(lambda v: json.dumps(list(v)) if isinstance(v, (list, tuple, np.ndarray)) else v) \
        .to_csv(path, index=False)
    return P.raw_path(path)


# =============================================================================
# Loading: papers, documents, links, and the paper-level panel
# =============================================================================
def load_inputs() -> dict:
    """Corpus papers (all years: a UK Biobank paper is any corpus id, as in the detail
    notebook), the windowed policy records, families and (record, paper) links."""
    papers = PD.corpus_papers(("id", "year", "date", "title", "journal", "times_cited",
                               "field_citation_ratio", "altmetric"))
    extra = pd.read_parquet(P.SHOWCASE_PLUS, columns=[
        "id", "abstract", "category_for_2020", "research_orgs", "funders", "open_access",
        "authors_count"])
    papers = papers.merge(extra, on="id", how="left", validate="one_to_one")
    papers["covid"] = [is_covid(t, a) for t, a in zip(papers["title"], papers["abstract"])]
    papers = papers.drop(columns="abstract")
    # `build_links` copies every paper column onto each link; give it the reader's columns only.
    slim = papers[["id", "year", "title", "journal", "times_cited", "field_citation_ratio",
                   "altmetric", "names_ukb", "covid"]]
    docs = PD.load_documents(window=True, papers=slim)
    links = PD.build_links(docs, slim)
    families = PD.build_families(docs)
    return {"papers": papers, "docs": docs, "links": links, "families": families}


def altmetric_counts() -> pd.DataFrame:
    """News and policy mention counts per corpus id from the Altmetric Explorer export
    (highest-scoring record where one id matched two). Under a works unit the id is first
    mapped to its work, so a work keeps its highest-scoring version's record."""
    from utils.shared_showcase import analysis_unit, work_id_map

    alt = pd.read_csv(P.ALTMETRIC_CSV)
    if analysis_unit() != "records":
        work_of = work_id_map()
        alt["id"] = alt["id"].map(lambda i: work_of.get(i, i) if isinstance(i, str) else i)
    alt = (alt.dropna(subset=["id"]).sort_values("Altmetric Attention Score", ascending=False)
           .drop_duplicates("id"))
    return alt.rename(columns={"News mentions": "news_mentions",
                               "Policy mentions": "altmetric_policy_mentions"})[
        ["id", "news_mentions", "altmetric_policy_mentions"]]


def policy_outcomes(papers: pd.DataFrame, docs: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Per-paper policy outcomes (indexed by paper id)."""
    pol = links.loc[links["genre"].isin(PD.POLICY_GENRES)]
    uk_ids = set(docs.loc[docs["country"].eq("United Kingdom"), "id"])
    out = pd.DataFrame(index=pd.Index(papers["id"], name="id"))
    out["any_policy_record"] = out.index.isin(links["paper_id"])
    out["policy"] = out.index.isin(pol["paper_id"])
    out["guideline"] = out.index.isin(pol.loc[pol["genre"].eq("guideline"), "paper_id"])
    out["uk_policy"] = out.index.isin(pol.loc[pol["policy_id"].isin(uk_ids), "paper_id"])
    out["international_policy"] = out.index.isin(pol.loc[~pol["policy_id"].isin(uk_ids), "paper_id"])
    out["n_policy_families"] = pol.groupby("paper_id")["family_key"].nunique() \
        .reindex(out.index).fillna(0).astype(int)
    out["first_policy_year"] = pol.groupby("paper_id")["policy_year"].min().reindex(out.index)
    return out


def build_panel(inputs: dict) -> pd.DataFrame:
    """One row per corpus paper inside 2013–2025: outcomes, features, fields."""
    papers = filter_analysis_window(inputs["papers"])
    feats = pd.DataFrame([org_flags(o, f) for o, f in zip(papers["research_orgs"], papers["funders"])],
                         index=papers.index)
    panel = pd.concat([papers.drop(columns=["research_orgs", "funders"]), feats], axis=1)
    levels = panel["category_for_2020"].map(split_for_levels)
    panel["for_l2"] = levels.map(lambda t: t[0])
    panel["for_l4"] = levels.map(lambda t: t[1])
    panel = panel.drop(columns="category_for_2020")
    panel["open_access"] = panel["open_access"].map(lambda v: "oa_all" in (_json(v) or []))
    panel["international"] = panel["n_countries"] > 1
    panel["log_authors"] = np.log1p(panel["authors_count"].fillna(1))
    panel = panel.merge(altmetric_counts(), on="id", how="left")
    panel[["news_mentions", "altmetric_policy_mentions"]] = \
        panel[["news_mentions", "altmetric_policy_mentions"]].fillna(0)
    panel["log_news"] = np.log1p(panel["news_mentions"])
    panel["log_fcr"] = np.log1p(panel["field_citation_ratio"].fillna(0))
    panel["altmetric_policy"] = panel["altmetric_policy_mentions"] > 0
    panel = panel.join(policy_outcomes(inputs["papers"], inputs["docs"], inputs["links"]), on="id")
    panel["lag_first_policy"] = panel["first_policy_year"] - panel["year"]
    panel["covid_theme"] = np.where(panel["covid"], panel["title"].map(covid_theme), None)
    return panel.reset_index(drop=True)


# =============================================================================
# Field- and year-standardised comparison (used by A and B)
# =============================================================================
def _strata_long(panel: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """(paper, year, L4 field, weight = 1/n_fields, outcome) — papers with no L4 drop out."""
    sub = panel.loc[panel["for_l4"].map(len) > 0, ["id", "year", "for_l4", outcome]]
    long = sub.explode("for_l4")
    long["w"] = 1.0 / long.groupby("id")["for_l4"].transform("size")
    long["y"] = long[outcome].astype(float)
    return long


def standardised_comparison(panel: pd.DataFrame, group: pd.Series, reference: pd.Series,
                            outcome: str, n_boot: int = 0, seed: int = 0) -> dict:
    """Observed outcome rate in `group` against the rate `reference` papers would have with
    the group's own (publication year × FoR L4 field) mix.

    expected = Σ_s w_s · r_s, where w_s is the group's fractional field credit in stratum s
    (normalised to the strata the reference covers) and r_s the reference's fractional rate
    there. `coverage` is the share of the group's credit in strata the reference covers.
    With `n_boot` > 0, papers in both arms are resampled for a percentile CI on the ratio.
    """
    long = _strata_long(panel, outcome)
    ids_g = set(panel.loc[group.values, "id"])
    ids_r = set(panel.loc[reference.values, "id"])

    def _estimate(lg: pd.DataFrame, lr: pd.DataFrame):
        wg = lg.groupby(["year", "for_l4"])["w"].sum()
        num = (lr["w"] * lr["y"]).groupby([lr["year"], lr["for_l4"]]).sum()
        den = lr.groupby(["year", "for_l4"])["w"].sum()
        rate = (num / den).reindex(wg.index)
        covered = rate.notna()
        coverage = wg[covered].sum() / wg.sum() if wg.sum() else np.nan
        expected = (wg[covered] * rate[covered]).sum() / wg[covered].sum() if covered.any() else np.nan
        observed = (lg["w"] * lg["y"]).sum() / lg["w"].sum() if len(lg) else np.nan
        return observed, expected, coverage

    lg, lr = long[long["id"].isin(ids_g)], long[long["id"].isin(ids_r)]
    observed, expected, coverage = _estimate(lg, lr)
    result = {"outcome": outcome, "n_group": len(ids_g), "n_reference": len(ids_r),
              "observed": observed, "expected": expected,
              "ratio": observed / expected if expected else np.nan, "coverage": coverage}
    if n_boot:
        rng = np.random.default_rng(seed)
        # Resample the papers that enter the estimate (those with ≥1 L4 field).
        g_ids, r_ids = lg["id"].unique(), lr["id"].unique()
        gi, ri = lg.set_index("id"), lr.set_index("id")
        ratios = []
        for _ in range(n_boot):
            bg = gi.loc[rng.choice(g_ids, len(g_ids))].reset_index()
            br = ri.loc[rng.choice(r_ids, len(r_ids))].reset_index()
            o, e, _ = _estimate(bg, br)
            ratios.append(o / e if e else np.nan)
        result["ratio_lo"], result["ratio_hi"] = np.nanpercentile(ratios, [2.5, 97.5])
    return result


def compare_table(panel, group, reference, outcomes, label=None, **kw) -> pd.DataFrame:
    rows = [standardised_comparison(panel, group, reference, o, **kw) for o in outcomes]
    out = pd.DataFrame(rows)
    if label is not None:
        out.insert(0, "group", label)
    return out


# =============================================================================
# A — COVID-19
# =============================================================================
def covid_share_by_year(docs: pd.DataFrame, papers: pd.DataFrame) -> pd.DataFrame:
    """Policy documents issued each year and how many cite a UK Biobank COVID paper.

    The unit is a family-year — one document per family per year of issue — so duplicate
    filings count once, but each edition of an annual series is dated by its own year (a
    family's first year would date the 2023 Human Development Report's COVID citation to
    the 2019 edition)."""
    covid_ids = set(papers.loc[papers["covid"], "id"])
    rec = docs.loc[docs["genre"].isin(PD.POLICY_GENRES)].copy()
    rec["cites_covid"] = rec["ukb_ids"].map(lambda ids: bool(set(ids) & covid_ids))
    issues = rec.groupby(["family_key", "year"], as_index=False)["cites_covid"].any()
    out = (issues.groupby("year")
           .agg(families=("family_key", "size"), covid_families=("cites_covid", "sum"))
           .rename_axis("policy_year").reset_index())
    out["covid_share"] = out["covid_families"] / out["families"]
    return out


def cumulative_uptake(panel: pd.DataFrame, group, reference, max_k: int = 3, n_boot: int = 0) -> pd.DataFrame:
    """Share of papers cited by a policy-genre document within k years of publication
    (policy year − paper year ≤ k; a policy year before the paper's is a preprint and counts
    as 0), observed in `group` and field-and-year-expected from `reference`."""
    work = panel.copy()
    lag = work["lag_first_policy"].clip(lower=0)
    rows = []
    for k in range(max_k + 1):
        col = f"policy_within_{k}"
        work[col] = work["policy"] & (lag <= k)
        res = standardised_comparison(work, group, reference, col, n_boot=n_boot, seed=k)
        res["raw_reference"] = work.loc[reference.values, col].mean()
        res["k"] = k
        rows.append(res)
    return pd.DataFrame(rows)


def covid_themes_table(panel: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Per COVID theme: papers, policy-cited papers, policy families, publishers."""
    cov = panel.loc[panel["covid"], ["id", "covid_theme", "policy", "uk_policy"]]
    pol = links.loc[links["genre"].isin(PD.POLICY_GENRES)].merge(
        cov.rename(columns={"id": "paper_id"}), on="paper_id")
    fam = pol.groupby("covid_theme").agg(policy_families=("family_key", "nunique"),
                                         publishers=("publisher_short", "nunique"))
    out = (cov.groupby("covid_theme")
           .agg(papers=("id", "size"), policy_cited=("policy", "sum"), uk_policy_cited=("uk_policy", "sum"))
           .join(fam).fillna(0))
    out["policy_cited_share"] = out["policy_cited"] / out["papers"]
    return out.sort_values("policy_families", ascending=False).reset_index()


def covid_users(links: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Policy families citing UK Biobank COVID papers, by tier × genre × where they speak."""
    cov = set(panel.loc[panel["covid"], "id"])
    pol = links.loc[links["genre"].isin(PD.POLICY_GENRES) & links["paper_id"].isin(cov)]
    fam = pol.drop_duplicates("family_key")
    return fam.groupby(["tier", "genre"]).size().unstack(fill_value=0)


def top_covid_papers(links: pd.DataFrame, panel: pd.DataFrame, top: int = 20) -> pd.DataFrame:
    cov = panel.loc[panel["covid"], ["id", "covid_theme", "date"]].rename(columns={"id": "paper_id"})
    sub = links.loc[links["paper_id"].isin(cov["paper_id"])]
    ranked = PD.most_policy_cited_papers(sub, top=top)
    pubs = (sub.loc[sub["genre"].isin(PD.POLICY_GENRES)].groupby("paper_id")["publisher_short"]
            .agg(lambda s: ", ".join(sorted(set(s)))).rename("policy_publishers"))
    return ranked.merge(cov, on="paper_id", how="left").join(pubs, on="paper_id")


# =============================================================================
# D — what predicts uptake
# =============================================================================
def model_divisions(panel: pd.DataFrame, min_papers: int = MIN_DIVISION_PAPERS) -> list[str]:
    counts = panel["for_l2"].explode().value_counts()
    return sorted(counts[counts >= min_papers].index)


def division_columns(panel: pd.DataFrame, divisions: list[str]) -> pd.DataFrame:
    return pd.DataFrame({f"field: {d}": panel["for_l2"].map(lambda l, d=d: d in l)
                         for d in divisions}, index=panel.index)


#: Characteristics fixed when the paper appears (model 1), and attention after it (model 2).
BASE_COVARIATES = ["covid", "open_access", "log_authors", "international", "uk_affiliation",
                   "uk_policy_agency", "uk_gov_research", "uk_nhs", "company",
                   "uk_health_funder", "names_ukb"]
ATTENTION_COVARIATES = ["log_news", "log_fcr"]
COVARIATE_LABELS = {
    "covid": "COVID-19 paper", "open_access": "Open access", "log_authors": "log(1 + authors)",
    "international": "International team", "uk_affiliation": "UK-affiliated author",
    "uk_policy_agency": "UK policy agency co-author", "uk_gov_research": "UK public research body (NIHR/MRC)",
    "uk_nhs": "NHS / UK healthcare co-author", "company": "Company co-author",
    "uk_health_funder": "UK health-department funder", "names_ukb": "Names UK Biobank in title/abstract",
    "log_news": "log(1 + news mentions)", "log_fcr": "log(1 + field citation ratio)",
}


def fit_logit(panel: pd.DataFrame, outcome: str, covariates: list[str],
              years: tuple[int, int] = MODEL_YEARS, pool_before: int = POOL_BEFORE) -> pd.DataFrame:
    """Logistic regression of `outcome` on `covariates` + publication-year fixed effects
    (years before `pool_before` pooled), robust (HC1) errors. Returns odds ratios; the fit
    statistics ride in `.attrs`. Associations, not effects: a paper's topic and team are
    chosen together with its likely audience."""
    import statsmodels.api as sm

    d = panel.loc[panel["year"].between(*years)].copy()
    y = d[outcome].astype(float)
    X = d[covariates].astype(float)
    X = X.loc[:, X.std() > 0]
    # A binary covariate whose exposed papers have no events (or only events) separates the
    # outcome: its odds ratio runs to 0 or infinity. Drop it and say so, rather than print it.
    binary = [c for c in X if set(X[c].unique()) <= {0.0, 1.0}]
    separated = [c for c in binary if y[X[c] == 1].sum() in (0, (X[c] == 1).sum())]
    X = X.drop(columns=separated)
    yr = pd.get_dummies(d["year"].clip(lower=pool_before).astype(int), prefix="year",
                        drop_first=True, dtype=float)
    X = sm.add_constant(pd.concat([X, yr], axis=1))
    res = sm.Logit(y, X).fit(disp=0, cov_type="HC1", maxiter=500)
    ci = res.conf_int()
    keep = [c for c in X.columns if c != "const" and not c.startswith("year_")]
    out = pd.DataFrame({
        "term": keep,
        "label": [COVARIATE_LABELS.get(c, c) for c in keep],
        "odds_ratio": np.exp(res.params[keep]).values,
        "ci_lo": np.exp(ci.loc[keep, 0]).values,
        "ci_hi": np.exp(ci.loc[keep, 1]).values,
        "p": res.pvalues[keep].values,
        "share_with": [d[c].astype(float).mean() if d[c].dtype == bool else np.nan for c in keep],
    })
    out.attrs.update(n=int(len(d)), events=int(y.sum()), pseudo_r2=float(res.prsquared),
                     outcome=outcome, years=years, separated=separated)
    return out


def funnel_by_field(panel: pd.DataFrame, top: int = 15,
                    stages=("news", "any_policy_record", "policy", "guideline", "uk_policy")) -> pd.DataFrame:
    """Per FoR L4 field (whole counts: a paper counts in each of its fields), papers and
    the rate per 1,000 reaching each stage. Fields ranked by size; `top` largest kept."""
    work = panel.assign(news=panel["news_mentions"] > 0).explode("for_l4").dropna(subset=["for_l4"])
    agg = work.groupby("for_l4").agg(papers=("id", "size"), **{s: (s, "mean") for s in stages})
    agg = agg.sort_values("papers", ascending=False).head(top)
    agg[list(stages)] = agg[list(stages)] * 1000
    return agg.reset_index().rename(columns={"for_l4": "field"})


# =============================================================================
# B — the UK domestic pathway
# =============================================================================
def uk_footprint(families: pd.DataFrame) -> pd.DataFrame:
    """UK policy-genre families with their level of government."""
    fam = families.loc[families["country"].eq("United Kingdom")
                       & families["genre"].isin(PD.POLICY_GENRES)].copy()
    fam["uk_level"] = [uk_level(p, t) for p, t in zip(fam["publisher"], fam["tier"])]
    return fam


def local_publishers(docs: pd.DataFrame) -> pd.DataFrame:
    """UK publishers whose name marks a local or NHS-operational body (expected: none)."""
    uk = docs.loc[docs["country"].eq("United Kingdom")]
    hit = uk["publisher"].fillna("").str.lower().str.contains(UK_LOCAL_PATTERN, regex=True)
    return uk.loc[hit, ["publisher", "title", "year"]]


def domestic_international(panel: pd.DataFrame) -> pd.DataFrame:
    """Policy-cited papers by where they were used: UK only, both, outside the UK only."""
    cited = panel.loc[panel["policy"]].copy()
    cited["where_used"] = np.select(
        [cited["uk_policy"] & cited["international_policy"], cited["uk_policy"]],
        ["UK and abroad", "UK only"], "Outside the UK only")
    return cited


def coproduction_table(panel: pd.DataFrame, outcomes=("uk_policy", "policy"), n_boot: int = 0) -> pd.DataFrame:
    """Field-and-year-standardised uptake of papers co-produced with UK public bodies,
    each flag against papers without it."""
    flags = {"UK policy agency co-author": "uk_policy_agency",
             "NHS / UK healthcare co-author": "uk_nhs",
             "UK health-department funder": "uk_health_funder",
             "UK public research body (NIHR/MRC)": "uk_gov_research"}
    frames = [compare_table(panel, panel[col], ~panel[col], list(outcomes), label=label, n_boot=n_boot)
              for label, col in flags.items()]
    return pd.concat(frames, ignore_index=True)


# =============================================================================
# E — where UK Biobank sits in the evidence base
# =============================================================================
#: Reference-list bands. A list shorter than `MIN_REFS` is reported apart: a one-reference
#: metadata stub would otherwise read as a document resting entirely on UK Biobank.
MIN_REFS = 10
SHARE_BANDS = [(0.10, "UK Biobank ≥10% of references"),
               (0.03, "3–10%"),
               (0.0, "<3% (one source among many)")]


def evidence_band(n_ukb: int, n_refs: int) -> str:
    if n_refs < MIN_REFS:
        return f"short list (<{MIN_REFS} references)"
    share = n_ukb / n_refs
    for lo, label in SHARE_BANDS:
        if share >= lo:
            return label
    return SHARE_BANDS[-1][1]


def evidence_position(families: pd.DataFrame, papers: pd.DataFrame) -> pd.DataFrame:
    """Policy-genre families with UK Biobank's share of their reference list and band."""
    covid_ids = set(papers.loc[papers["covid"], "id"])
    fam = families.loc[families["genre"].isin(PD.POLICY_GENRES)].copy()
    fam["share"] = fam["n_ukb"] / fam["max_refs"].where(fam["max_refs"] > 0)
    fam["band"] = [evidence_band(u, r) for u, r in zip(fam["n_ukb"], fam["max_refs"])]
    fam["cites_covid"] = fam["ukb_ids"].map(lambda ids: bool(set(ids) & covid_ids))
    return fam


def genre_enrichment(families: pd.DataFrame, by: str = "genre", min_refs: int = MIN_REFS) -> pd.DataFrame:
    """UK Biobank's share of all references in each `by` group, relative to its share across
    every family (1 = UK Biobank appears in proportion to the references the group cites).
    Families with fewer than `min_refs` references are left out."""
    fam = families.loc[families["max_refs"] >= min_refs]
    agg = fam.groupby(by).agg(families=("family_key", "size"), refs=("max_refs", "sum"),
                              ukb=("n_ukb", "sum"))
    agg["ukb_share"] = agg["ukb"] / agg["refs"]
    agg["enrichment"] = agg["ukb_share"] / (agg["ukb"].sum() / agg["refs"].sum())
    return agg.reset_index()


# =============================================================================
# Figures — working figures for reading the results, in the project style (D55)
# =============================================================================
def _style():
    from utils import shared_style as S
    return S


def figure_covid(share: pd.DataFrame, uptake: pd.DataFrame, cumulative: pd.DataFrame,
                 themes: pd.DataFrame, style=None, name="policy_impact_A_covid"):
    """A: COVID families per policy year · B: observed vs expected uptake · C: speed ·
    D: which themes travelled."""
    S = _style()
    fig, axes = S.panel_grid(2, 2, style, aspect="standard", layout="constrained")
    a, b, c, d = axes.flat
    navy, red, cream = S.categorical_colors(3)

    other = share["families"] - share["covid_families"]
    a.bar(share["policy_year"], other, color=navy, edgecolor="black", label="Cites no COVID paper")
    a.bar(share["policy_year"], share["covid_families"], bottom=other, color=red, edgecolor="black",
          label="Cites a UK Biobank COVID paper")
    for _, r in share.loc[share["covid_families"] > 0].iterrows():
        a.text(r["policy_year"], r["families"] + 1, f"{r['covid_share']:.0%}", ha="center",
               va="bottom", fontsize=S.font_size("annot"))
    a.set_ylim(0, share["families"].max() * 1.35)   # headroom for the legend and labels
    a.set_xlabel("Policy document year")
    a.set_ylabel("Policy documents issued")
    a.set_xticks(S.year_ticks(int(share["policy_year"].min()), int(share["policy_year"].max()), step=2))
    S.black_legend(a, loc="upper left", fontsize=S.font_size("legend"))
    S.style_axis(a, grid_axis="y")

    labels = {"any_policy_record": "Any policy\nrecord", "policy": "Policy\ngenre",
              "guideline": "Guideline", "uk_policy": "UK policy"}
    x = np.arange(len(uptake))
    b.bar(x - 0.2, uptake["observed"] * 100, 0.4, color=red, edgecolor="black", label="COVID papers, observed")
    b.bar(x + 0.2, uptake["expected"] * 100, 0.4, color=cream, edgecolor="black",
          label="Other papers, same field and year mix")
    for i, r in uptake.reset_index(drop=True).iterrows():
        b.text(i, max(r["observed"], r["expected"]) * 100 * 1.04, f"×{r['ratio']:.1f}", ha="center",
               va="bottom", fontsize=S.font_size("annot"))
    b.set_xticks(x, [labels.get(o, o) for o in uptake["outcome"]])
    b.set_ylabel("Papers cited (%)")
    S.black_legend(b, loc="upper right", fontsize=S.font_size("legend"))
    S.style_axis(b, grid_axis="y")

    c.plot(cumulative["k"], cumulative["observed"] * 100, marker="o", color=red, label="COVID papers")
    c.plot(cumulative["k"], cumulative["expected"] * 100, marker="s", color=navy,
           label="Other papers, same field and year mix")
    c.plot(cumulative["k"], cumulative["raw_reference"] * 100, marker="^", color=S.neutral("muted"),
           linestyle="--", label="Other papers, unadjusted")
    c.set_xticks(cumulative["k"], [f"≤{k}" for k in cumulative["k"]])
    c.set_xlabel("Years from publication to first policy citation")
    c.set_ylabel("Papers cited by policy (%)")
    S.black_legend(c, loc="upper left", fontsize=S.font_size("legend"))
    S.style_axis(c)

    t = themes.sort_values("policy_families")
    d.barh(t["covid_theme"], t["policy_families"], color=red, edgecolor="black")
    for i, r in enumerate(t.itertuples()):
        d.text(r.policy_families + 0.5, i, f"{int(r.policy_cited)}/{int(r.papers)} papers",
               va="center", fontsize=S.font_size("annot"))
    d.set_xlabel("Policy documents (families) citing the theme")
    d.set_xlim(0, t["policy_families"].max() * 1.35)
    S.style_axis(d, grid_axis="x")

    S.label_panels(axes, "ABCD", style)
    caption = (
        "UK Biobank COVID-19 research in policy. (A) Policy-genre documents citing UK Biobank, by "
        "year of issue (one per document family per year), and the share citing a COVID-19 paper. (B) Share of 2020–2022 COVID-19 "
        "papers cited by policy, against the rate other UK Biobank papers would show with the same "
        "publication-year and FoR field mix (fractional field credit). (C) Cumulative share cited by "
        "a policy-genre document within k years of publication. (D) Policy families citing each "
        "COVID-19 theme (title keyword rules); labels give policy-cited / all papers in the theme."
    )
    return fig, S.savefig(fig, name, style=style, caption=caption)


def figure_determinants(odds: dict, funnel: pd.DataFrame, style=None, name="policy_impact_D_determinants"):
    """A: odds ratios for policy uptake, model 1 vs 2 · B: field funnel (per 1,000)."""
    S = _style()
    fig, (a, b) = S.panel_grid(1, 2, style, aspect="landscape", layout="constrained")
    navy, red = S.categorical_colors(2)
    base = odds["Model 1: at publication"]
    order = base.sort_values("odds_ratio")["term"].tolist()
    ypos = {t: i for i, t in enumerate(order)}
    for (label, tab), colour, off in zip(odds.items(), (navy, red), (-0.15, 0.15)):
        tab = tab.loc[tab["term"].isin(order)]
        y = tab["term"].map(ypos) + off
        a.errorbar(tab["odds_ratio"], y, xerr=[tab["odds_ratio"] - tab["ci_lo"], tab["ci_hi"] - tab["odds_ratio"]],
                   fmt="o", color=colour, ecolor=colour, markeredgecolor="black", label=label)
    a.axvline(1, color="black", linewidth=S.stroke("ref"))
    a.set_xscale("log")
    a.set_yticks(range(len(order)), [base.set_index("term").loc[t, "label"] for t in order])
    a.set_xlabel("Odds ratio for being cited by a policy-genre document (95% CI)")
    S.black_legend(a, loc="lower right", fontsize=S.font_size("legend"))
    S.style_axis(a, grid_axis="y")

    f = funnel.sort_values("policy")
    yy = np.arange(len(f))
    b.scatter(f["any_policy_record"], yy, color=S.neutral("missing"), edgecolor="black", zorder=3,
              label="Any policy record")
    b.scatter(f["policy"], yy, color=navy, edgecolor="black", zorder=3, label="Policy genre")
    b.scatter(f["uk_policy"], yy, color=red, edgecolor="black", zorder=3, label="UK policy")
    b.set_yticks(yy, f["field"])
    b.set_xlabel("Papers cited per 1,000 in the field")
    S.black_legend(b, loc="lower right", fontsize=S.font_size("legend"))
    S.style_axis(b, grid_axis="x")

    S.label_panels([a, b], "AB", style)
    caption = (
        "What predicts policy uptake of a UK Biobank paper. (A) Odds ratios from logistic regressions "
        "of being cited by a policy-genre document on characteristics fixed at publication (model 1) "
        "and with news attention and field citation ratio added (model 2); publication-year fixed "
        "effects and FoR division indicators included but not shown; HC1 95% intervals; papers "
        f"{MODEL_YEARS[0]}–{MODEL_YEARS[1]}. (B) Papers per 1,000 reaching each policy stage, the 15 largest FoR L4 fields "
        "(whole counts)."
    )
    return fig, S.savefig(fig, name, style=style, caption=caption)


def figure_uk(uk_fam: pd.DataFrame, where_used: pd.DataFrame, coprod: pd.DataFrame,
              style=None, name="policy_impact_B_uk"):
    """A: UK policy families by level and year · B: where cited papers were used ·
    C: co-production and UK uptake (standardised)."""
    S = _style()
    fig, axes = S.panel_grid(1, 3, style, aspect="wide", layout="constrained")
    a, b, c = axes
    colours = dict(zip(UK_LEVEL_ORDER, S.categorical_colors(len(UK_LEVEL_ORDER))))

    tab = uk_fam.groupby(["first_year", "uk_level"]).size().unstack(fill_value=0) \
        .reindex(columns=[l for l in UK_LEVEL_ORDER if l in set(uk_fam["uk_level"])])
    bottom = np.zeros(len(tab))
    for level in tab.columns:
        a.bar(tab.index, tab[level], bottom=bottom, color=colours[level], edgecolor="black", label=level)
        bottom += tab[level].values
    a.set_ylim(0, bottom.max() * 1.6)                # headroom for the four-row legend
    a.set_xlabel("Policy document year")
    a.set_ylabel("UK policy documents (families)")
    S.black_legend(a, loc="upper left", fontsize=S.font_size("legend"))
    S.style_axis(a, grid_axis="y")

    counts = where_used["where_used"].value_counts().reindex(["UK only", "UK and abroad", "Outside the UK only"])
    b.bar(range(3), counts.values, color=S.categorical_colors(3), edgecolor="black")
    for i, v in enumerate(counts.values):
        b.text(i, v * 1.02, f"{int(v)}", ha="center", va="bottom", fontsize=S.font_size("annot"))
    b.set_xticks(range(3), ["UK only", "UK and\nabroad", "Outside the\nUK only"])
    b.set_ylabel("Policy-cited UK Biobank papers")
    S.style_axis(b, grid_axis="y")

    sub = coprod.loc[coprod["outcome"].eq("uk_policy")].reset_index(drop=True)
    x = np.arange(len(sub))
    navy, red = S.categorical_colors(2)
    c.bar(x - 0.2, sub["observed"] * 1000, 0.4, color=red, edgecolor="black", label="With the partner")
    c.bar(x + 0.2, sub["expected"] * 1000, 0.4, color=navy, edgecolor="black",
          label="Without, same field and year mix")
    for i, r in sub.iterrows():
        c.text(i, max(r["observed"], r["expected"]) * 1000 * 1.04, f"×{r['ratio']:.1f}", ha="center",
               va="bottom", fontsize=S.font_size("annot"))
    short = {"UK policy agency co-author": "Policy\nagency", "NHS / UK healthcare co-author": "NHS",
             "UK health-department funder": "Health-dept\nfunder",
             "UK public research body (NIHR/MRC)": "NIHR /\nMRC"}
    c.set_xticks(x, [short.get(g, g) for g in sub["group"]])
    c.set_ylim(0, max(sub["observed"].max(), sub["expected"].max()) * 1000 * 1.3)
    c.set_ylabel("Papers cited by UK policy per 1,000")
    S.black_legend(c, loc="upper right", fontsize=S.font_size("legend"))
    S.style_axis(c, grid_axis="y")

    S.label_panels(axes, "ABC", style)
    caption = (
        "UK Biobank in UK policy. (A) UK policy-genre documents (families) citing UK Biobank, by "
        "level of government. Dimensions indexes no UK local-authority or NHS-operational publisher, "
        "so local policy is not observable here. (B) Policy-cited papers by where they were used. "
        "(C) Rate of citation by UK policy for papers co-produced with UK public bodies, against "
        "papers without that partner with the same publication-year and FoR field mix."
    )
    return fig, S.savefig(fig, name, style=style, caption=caption)


def figure_evidence(position: pd.DataFrame, enrich_genre: pd.DataFrame, enrich_tier: pd.DataFrame,
                    style=None, name="policy_impact_E_evidence"):
    """A: UK Biobank's share of each document's references, by genre · B: enrichment."""
    S = _style()
    fig, (a, b) = S.panel_grid(1, 2, style, aspect="landscape", layout="constrained")
    navy, red, cream = S.categorical_colors(3)
    sub = position.loc[position["max_refs"] >= MIN_REFS]
    genres = [g for g in PD.GENRE_ORDER if g in set(sub["genre"])]
    rng = np.random.default_rng(0)
    for i, g in enumerate(genres):
        s = sub.loc[sub["genre"].eq(g)]
        jitter = rng.uniform(-0.25, 0.25, len(s))
        colours = np.where(s["cites_covid"], red, navy)
        a.scatter(s["share"] * 100, i + jitter, c=list(colours), edgecolor="black", zorder=3)
        a.plot([s["share"].median() * 100] * 2, [i - 0.35, i + 0.35], color="black",
               linewidth=S.stroke("line"))
    a.set_xscale("log")
    a.set_yticks(range(len(genres)), [g.replace("_", " ").capitalize() for g in genres])
    a.set_xlabel("UK Biobank papers as % of the document's references")
    a.scatter([], [], color=red, edgecolor="black", label="Cites a COVID paper")
    a.scatter([], [], color=navy, edgecolor="black", label="Does not")
    S.black_legend(a, loc="lower right", fontsize=S.font_size("legend"))
    S.style_axis(a, grid_axis="y")

    rows = pd.concat([enrich_genre.assign(kind="genre", key=enrich_genre["genre"]),
                      enrich_tier.assign(kind="tier", key=enrich_tier["tier"])], ignore_index=True)
    y = np.arange(len(rows))
    b.barh(y, rows["enrichment"], color=np.where(rows["kind"].eq("genre"), navy, cream), edgecolor="black")
    b.axvline(1, color="black", linewidth=S.stroke("ref"))
    b.set_yticks(y, [f"{k.replace('_', ' ')} (n={n})" for k, n in zip(rows["key"], rows["families"])])
    b.invert_yaxis()
    b.set_xlabel("UK Biobank share of references, relative to all policy documents")
    S.style_axis(b, grid_axis="x")

    S.label_panels([a, b], "AB", style)
    caption = (
        f"Where UK Biobank sits in policy evidence. (A) UK Biobank papers as a share of each "
        f"policy-genre document's Dimensions-matched reference list (documents with ≥{MIN_REFS} "
        f"references; bar = median). (B) UK Biobank's share of all references in a genre or "
        f"publisher tier, relative to its share across all policy documents (1 = proportional)."
    )
    return fig, S.savefig(fig, name, style=style, caption=caption)


# =============================================================================
# Where a policy speaks from, and how each citation is used (A and E5)
# =============================================================================
#: Publisher region: intergovernmental bodies first (WHO, OECD, EU, World Bank …, whatever
#: their seat), then the publisher's country from its Dimensions/GRID organisation record.
REGION_ORDER = ["United Kingdom", "United States", "International organisation", "Other Europe",
                "Rest of world"]
EUROPE = {"Ireland", "France", "Germany", "Italy", "Spain", "Netherlands", "Norway", "Sweden",
          "Denmark", "Finland", "Belgium", "Switzerland", "Austria", "Portugal", "Luxembourg",
          "Poland", "Greece", "Iceland", "Czechia", "Czech Republic", "Hungary", "Estonia"}


def policy_region(country, tier) -> str:
    if tier == "intergovernmental":
        return REGION_ORDER[2]
    if country in ("United Kingdom", "United States"):
        return country
    return REGION_ORDER[3] if country in EUROPE else REGION_ORDER[4]


def with_region(frame: pd.DataFrame, docs: pd.DataFrame, id_col: str = "policy_id") -> pd.DataFrame:
    d = docs.drop_duplicates("id").set_index("id")
    out = frame.copy()
    out["region"] = [policy_region(d["country"].get(i), d["tier"].get(i)) for i in out[id_col]]
    return out


def covid_pickup(panel: pd.DataFrame) -> pd.DataFrame:
    """How many UK Biobank COVID-19 papers (2020–2025) any policy picked up, step by step."""
    cov = panel.loc[panel["covid"]]
    steps = [("All COVID-19 papers", pd.Series(True, index=cov.index)),
             ("Any policy record", cov["any_policy_record"]),
             ("Policy-genre document", cov["policy"]),
             ("… a guideline", cov["guideline"]),
             ("… a UK document", cov["uk_policy"])]
    out = pd.DataFrame([{"step": s, "papers": int(m.sum())} for s, m in steps])
    out["share_of_covid_papers"] = out["papers"] / len(cov)
    return out


def covid_policies(links: pd.DataFrame, docs: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """One row per policy-genre family citing a UK Biobank COVID-19 paper: who, where, what."""
    cov = set(panel.loc[panel["covid"], "id"])
    pol = with_region(links.loc[links["genre"].isin(PD.POLICY_GENRES) & links["paper_id"].isin(cov)], docs)
    title = docs.drop_duplicates("id").set_index("id")["title"]
    fam = (pol.sort_values("policy_year")
           .groupby("family_key")
           .agg(first_year=("policy_year", "min"), publisher=("publisher_short", "first"),
                region=("region", "first"), genre=("genre", "first"), tier=("tier", "first"),
                policy_id=("policy_id", "first"), covid_papers=("paper_id", "nunique"))
           .reset_index())
    fam["title"] = fam["policy_id"].map(title)
    return fam.sort_values(["region", "first_year"]).reset_index(drop=True)


#: Layer-2 fields as the analysis labels them (codebook v2; v1 answers are mapped onto the
#: same fields by `L2.coded_table`). One field per figure column.
USE_LABELS = {"in_text": "Used in the text", "reference_list_only": "Reference list only",
              "not_determinable": "Not determinable"}
USE_ORDER = list(USE_LABELS.values())
#: Sections in precedence order: a link coded in several sections is drawn once, in the one
#: closest to a decision (44 of 747 v1 links had two sections).
SECTION_LABELS = {"recommendation": "Recommendation", "executive_summary": "Executive summary",
                  "evidence_review": "Evidence review", "background": "Background",
                  "annex_table": "Annex or table", "consultation": "Consultation"}
SECTION_ORDER = list(SECTION_LABELS.values())
PURPOSE_LABELS = {"finding": "Finding", "method_data": "Method or data", "contrary": "Contrary",
                  "set_aside": "Considered and set aside", "unclear": "Unclear"}
PURPOSE_ORDER = list(PURPOSE_LABELS.values())
#: Where each link ends: the section where the text uses it, or why no use is shown.
FINAL_ORDER = SECTION_ORDER + USE_ORDER[1:]
GENRE_ORDER = [g.replace("_", " ").capitalize() for g in PD.GENRE_ORDER]


def genre_label(genre) -> str | None:
    return genre.replace("_", " ").capitalize() if isinstance(genre, str) else None


def primary_section(sections) -> str | None:
    """The one section a link is drawn in: the first of `SECTION_LABELS` it was coded in."""
    s = set(sections) if isinstance(sections, (list, tuple, np.ndarray)) else set()
    return next((label for key, label in SECTION_LABELS.items() if key in s), None)


def usage_links(coded: pd.DataFrame, docs: pd.DataFrame) -> pd.DataFrame:
    """Layer-2 links (already `analysable`) with region, genre and the labels the figures use:
    `use_label`, `section` (links used in the text only), `purpose_label`, and `final` (the
    section, or why no in-text use is shown)."""
    out = with_region(coded, docs)
    out["genre"] = out["policy_id"].map(docs.drop_duplicates("id").set_index("id")["genre"])
    out["policy_genre"] = out["genre"].isin(PD.POLICY_GENRES)
    out["genre_label"] = out["genre"].map(genre_label)
    out["use_label"] = out["use"].map(USE_LABELS)
    out["section"] = pd.Series([primary_section(s) if u == "in_text" else None
                                for s, u in zip(out["sections"], out["use"])], index=out.index, dtype=object)
    out["purpose_label"] = out["purpose"].map(PURPOSE_LABELS)
    out["final"] = out["section"].fillna(out["use_label"])
    return out


def usage_table(usage: pd.DataFrame, by: str) -> pd.DataFrame:
    """Links by `by` (region or genre_label) × where they end (`FINAL_ORDER`), counts and row shares."""
    order = REGION_ORDER if by == "region" else GENRE_ORDER
    tab = pd.crosstab(usage[by], usage["final"]).reindex(index=order, columns=FINAL_ORDER, fill_value=0)
    tab = tab.loc[tab.sum(axis=1) > 0]
    shares = tab.div(tab.sum(axis=1), axis=0).add_suffix(" (share)")
    return tab.assign(links=tab.sum(axis=1)).join(shares).reset_index()


def usage_summary(usage: pd.DataFrame) -> pd.DataFrame:
    """The coded questions one block each: links per answer, and the share of the links the
    question applies to (`of`). Sections are multi-label, so their shares can sum above 1;
    'main section' is the one-per-link version the figures draw."""
    n, used = len(usage), usage.loc[usage["use"] == "in_text"]
    secs = used["sections"].explode()
    rows = [("Used in the text?", lab, int((usage["use_label"] == lab).sum()), n) for lab in USE_ORDER]
    rows += [("Sections (all coded)", lab, int((secs == key).sum()), len(used))
             for key, lab in SECTION_LABELS.items()]
    rows += [("Main section (one per link)", lab, int((used["section"] == lab).sum()), len(used))
             for lab in SECTION_ORDER]
    rows += [("What for?", lab, int((used["purpose_label"] == lab).sum()), len(used)) for lab in PURPOSE_ORDER]
    rows += [("Feeds a decision?", "Yes", int(usage["feeds_decision"].astype(bool).sum()), n)]
    out = pd.DataFrame(rows, columns=["question", "answer", "links", "of"])
    out["share"] = out["links"] / out["of"].where(out["of"] > 0)
    return out


# =============================================================================
# Figures added 2026-11-25: A rebuilt around the pickup metric; E5 usage
# =============================================================================
def _band(ax, x0, x1, y0a, y0b, y1a, y1b, color, alpha=0.55):
    """A flow band from [y0a, y0b] at x0 to [y1a, y1b] at x1 (cubic S-curves)."""
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO,
             Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", alpha=alpha))


def alluvial(ax, frame: pd.DataFrame, stages: list[str], orders: list[list[str]],
             colors: list[dict], labels: list[str], node_width=0.06, gap=0.03, bands="source",
             style=None):
    """A Sankey (alluvial) diagram on `ax` with any number of stages, one unit per row.

    A row whose value at a stage is missing stops at the stage before: its band ends there
    (e.g. links not used in the text have no section). All stages share one vertical scale and
    are stacked from the top, so a stage only some rows reach sits level with the node they
    come from. ``bands="source"`` colours every band by its row's first-stage category, so a
    colour means the same thing in every column; ``"destination"`` colours bands after the
    first transition by the node they flow into."""
    from matplotlib.patches import Rectangle
    S = _style()
    xs = [float(i) for i in range(len(stages))]
    present = []
    for stage, order in zip(stages, orders):
        counts = frame[stage].value_counts().reindex(order).dropna()
        present.append(counts[counts > 0])
    unit = (1 - gap * (max(len(c) for c in present) - 1)) / len(frame)
    nodes = []                         # per stage: {category: (y_bottom, y_top)}
    for counts in present:
        y, pos = 1.0, {}
        for cat, n in counts.items():
            pos[cat] = (y - unit * n, y)
            y -= unit * n + gap
        nodes.append(pos)
    first = stages[0]
    for i in range(len(stages) - 1):
        left, right = stages[i], stages[i + 1]
        split = bands == "source" and i > 0
        keys = [left, right, first] if split else [left, right]
        flows = frame.dropna(subset=[left, right]).groupby(keys).size()
        out_cursor = {c: top for c, (_, top) in nodes[i].items()}
        in_cursor = {c: top for c, (_, top) in nodes[i + 1].items()}
        for lc in nodes[i]:
            for rc in nodes[i + 1]:
                for fc in (nodes[0] if split else [None]):
                    n = flows.get((lc, rc, fc) if split else (lc, rc), 0)
                    if not n:
                        continue
                    h = unit * n
                    color = (colors[0][fc] if split else colors[0][lc] if i == 0
                             else colors[i + 1].get(rc, S.neutral("muted")))
                    _band(ax, xs[i] + node_width / 2, xs[i + 1] - node_width / 2,
                          out_cursor[lc], out_cursor[lc] - h, in_cursor[rc], in_cursor[rc] - h, color)
                    out_cursor[lc] -= h
                    in_cursor[rc] -= h
    last = len(stages) - 1
    for j, (x, pos) in enumerate(zip(xs, nodes)):
        for cat, (lo, hi) in pos.items():
            ax.add_patch(Rectangle((x - node_width / 2, lo), node_width, hi - lo,
                                   facecolor=colors[j].get(cat, "white"), edgecolor="black"))
            n = int((frame[stages[j]] == cat).sum())
            ha, dx = ("right", -node_width) if j == 0 else ("left", node_width)
            ax.text(x + dx, (lo + hi) / 2, f"{cat} ({n})", ha=ha, va="center",
                    fontsize=S.font_size("annot", style),
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1) if 0 < j < last else None)
        ax.text(x, 1.04, labels[j], ha="center", va="bottom", fontsize=S.font_size("label", style),
                fontweight="bold")
    ax.set_xlim(-0.9, xs[-1] + 0.95)
    ax.set_ylim(-0.02, 1.1)
    ax.axis("off")


def _ink(color) -> str:
    """Black or white text, whichever reads on `color`."""
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(color)
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black"


def marimekko(ax, table: pd.DataFrame, by: str, colors: dict, order=None, style=None):
    """Column width = links in the group; column height split by the share in each category
    of `order` (default `FINAL_ORDER`), stacked bottom to top."""
    S = _style()
    order = FINAL_ORDER if order is None else order
    widths = table["links"].to_numpy(dtype=float)
    lefts = np.concatenate([[0], np.cumsum(widths)[:-1]])
    bottom = np.zeros(len(table))
    for cat in order:
        if not table[cat].sum():
            continue                    # no links anywhere: no bar, no legend entry
        share = table[f"{cat} (share)"].to_numpy()
        ax.bar(lefts, share * 100, widths, bottom=bottom * 100, align="edge", color=colors[cat],
               edgecolor="black", label=cat)
        for x, w, s, b in zip(lefts, widths, share, bottom):
            if s >= 0.08 and w >= 40:
                ax.text(x + w / 2, (b + s / 2) * 100, f"{s:.0%}", ha="center", va="center",
                        fontsize=S.font_size("annot", style), color=_ink(colors[cat]))
        bottom = bottom + share
    ax.set_xticks(lefts + widths / 2,
                  [f"{g}\n(n={int(n)})".replace("International organisation", "International\norganisation")
                   .replace("Rest of world", "Rest of\nworld").replace("Other Europe", "Other\nEurope")
                   .replace("United Kingdom", "United\nKingdom").replace("United States", "United\nStates")
                   for g, n in zip(table[by], widths)])
    ax.set_xlim(0, widths.sum())
    ax.set_ylim(0, 100)
    ax.set_ylabel("Links (%)")
    S.style_axis(ax, grid=False)


def section_colors() -> dict:
    """Proposed 2026-11-29 (awaiting approval): the decision red, evidence navy, the rest lighter."""
    S = _style()
    navy, red, cream, steel, light_red, blue, light_blue = S.categorical_colors(7)
    return dict(zip(SECTION_ORDER, [red, light_red, navy, light_blue, cream, steel]))


def use_colors() -> dict:
    S = _style()
    return {"Used in the text": S.categorical_colors(6)[5], "Reference list only": S.neutral("light"),
            "Not determinable": S.neutral("muted")}


def final_colors() -> dict:
    return {**section_colors(), **{k: v for k, v in use_colors().items() if k != USE_ORDER[0]}}


def region_colors() -> dict:
    S = _style()
    navy, red, cream, steel, light_red = S.categorical_colors(5)
    return dict(zip(REGION_ORDER, [navy, red, steel, cream, light_red]))


def _usage_scope(usage: pd.DataFrame) -> str:
    return (f"{len(usage)} document–paper links in {usage['policy_id'].nunique()} documents with a "
            "usable full text; Layer-2 model coding of the citing passages, links failing an "
            "automatic check counted as not determinable")


def figure_usage_sankey(usage: pd.DataFrame, style=None, name="policy_impact_E5a_usage_sankey"):
    """E5a: Sankey, publisher region → genre → used in the text? → where in the document →
    what for. Links not used in the text stop at the third column; bands keep the region colour
    (approved by the authors 2026-11-29; purpose column added at their request the same day)."""
    S = _style()
    fig = S.new_figure(style, aspect="landscape", layout="constrained")
    ax = fig.add_subplot()
    ends = {USE_ORDER[1]: S.neutral("light"), USE_ORDER[2]: S.neutral("muted")}
    alluvial(ax, usage, ["region", "genre_label", "use_label", "section", "purpose_label"],
             [REGION_ORDER, GENRE_ORDER, USE_ORDER, SECTION_ORDER, PURPOSE_ORDER],
             [region_colors(), {}, ends, {}, {}],
             ["Publisher", "Document genre", "Used in the text?", "Where it is used", "What for?"],
             style=style)
    caption = ("How policy-genre documents (guidelines, evidence reviews, reports) cite UK Biobank "
               "papers: each band is a document–paper link, from the publisher's region and the "
               "document genre to whether the text uses the paper; links used in the text continue "
               "to the section where they are used (one per link: the one closest to a decision when "
               "several are coded) and to what the paper is cited for. Bands are coloured by the "
               "publisher's region throughout. (" + _usage_scope(usage) + ".)")
    return fig, S.savefig(fig, name, style=style, caption=caption)


def figure_usage_marimekko(by_region: pd.DataFrame, n_documents: int, style=None,
                           name="policy_impact_E5b_usage_by_region"):
    """E5b: Marimekko, where links end (section or why no in-text use) by publisher region."""
    S = _style()
    fig = S.new_figure(style, aspect="landscape", layout="constrained")
    ax = fig.add_subplot()
    marimekko(ax, by_region, "region", final_colors(), style=style)
    handles, labels = ax.get_legend_handles_labels()
    S.black_legend(ax, handles=handles[::-1], labels=labels[::-1], loc="upper left",
                   bbox_to_anchor=(1.01, 1), fontsize=S.font_size("legend", style))
    caption = ("How policy-genre documents (guidelines, evidence reviews, reports) cite UK Biobank "
               "papers, by publisher region: the section where the text uses the paper (one per "
               "link, the one closest to a decision), or why no use is shown. Column width is "
               f"proportional to the number of links ({int(by_region['links'].sum())} document–paper "
               f"links in {n_documents} documents with a usable full text; Layer-2 model coding).")
    return fig, S.savefig(fig, name, style=style, caption=caption)


def figure_covid_pickup(pickup: pd.DataFrame, by_year: pd.DataFrame, where: pd.DataFrame,
                        themes: pd.DataFrame, style=None, name="policy_impact_A_covid"):
    """A: (A) pickup of COVID-19 papers · (B) policy families citing them, by year and region ·
    (C) by region and genre · (D) themes."""
    S = _style()
    fig, axes = S.panel_grid(2, 2, style, aspect="standard", layout="constrained")
    a, b, c, d = axes.flat
    navy, red, cream = S.categorical_colors(3)
    rcol = region_colors()

    p = pickup.iloc[::-1]
    a.barh(p["step"], p["papers"], color=[red] * (len(p) - 1) + [navy], edgecolor="black")
    for i, r in enumerate(p.itertuples()):
        a.text(r.papers + p["papers"].max() * 0.02, i, f"{r.papers} ({r.share_of_covid_papers:.0%})",
               va="center", fontsize=S.font_size("tick", style))
    a.set_xlim(0, p["papers"].max() * 1.35)
    a.set_xlabel("UK Biobank COVID-19 papers")
    S.style_axis(a, grid_axis="x")

    yr = by_year.reindex(columns=[r for r in REGION_ORDER if r in by_year.columns])
    bottom = np.zeros(len(yr))
    for reg in yr.columns:
        b.bar(yr.index, yr[reg], bottom=bottom, color=rcol[reg], edgecolor="black", label=reg)
        bottom += yr[reg].to_numpy()
    b.set_xlabel("Year of issue")
    b.set_ylabel("Policy documents (families)")
    b.set_ylim(0, bottom.max() * 1.25)
    S.black_legend(b, loc="upper right", fontsize=S.font_size("legend", style))
    S.style_axis(b, grid_axis="y")

    g = pd.crosstab(where["region"], where["genre"]).reindex(
        index=[r for r in REGION_ORDER if r in set(where["region"])][::-1])
    gcols = {"guideline": red, "evidence_review": cream, "report": navy}
    left = np.zeros(len(g))
    for genre in [x for x in ("guideline", "evidence_review", "report") if x in g.columns]:
        c.barh(g.index, g[genre], left=left, color=gcols[genre], edgecolor="black",
               label=genre.replace("_", " ").capitalize())
        left += g[genre].to_numpy()
    c.set_xlabel("Policy documents (families)")
    c.set_xlim(0, left.max() * 1.2)
    S.black_legend(c, loc="lower right", fontsize=S.font_size("legend", style))
    S.style_axis(c, grid_axis="x")

    t = themes.sort_values("policy_families")
    d.barh(t["covid_theme"], t["policy_families"], color=red, edgecolor="black")
    xmax = t["policy_families"].max()
    for i, r in enumerate(t.itertuples()):
        d.text(r.policy_families + xmax * 0.03, i, f"{int(r.policy_cited)} of {int(r.papers)}",
               va="center", fontsize=S.font_size("tick", style))
    d.set_xlim(0, xmax * 1.4)
    d.set_xlabel("Policy documents (families)")
    S.style_axis(d, grid_axis="x")

    S.label_panels(axes, "ABCD", style)
    caption = (
        f"UK Biobank COVID-19 research in policy. (A) UK Biobank COVID-19 papers (2020–{ANALYSIS_END_YEAR}) and how many "
        "were cited by policy. (B) Policy-genre documents (one per family per year) citing a UK Biobank "
        "COVID-19 paper, by year of issue and publisher region. (C) The same documents (one per family) "
        "by region and genre. (D) Policy documents citing each COVID-19 theme (title keyword rules); "
        "labels give policy-cited papers of all papers in the theme."
    )
    return fig, S.savefig(fig, name, style=style, caption=caption)


def covid_by_year_region(links: pd.DataFrame, docs: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Family-years citing a COVID-19 paper, by year of issue × region (policy genres)."""
    cov = set(panel.loc[panel["covid"], "id"])
    pol = with_region(links.loc[links["genre"].isin(PD.POLICY_GENRES) & links["paper_id"].isin(cov)], docs)
    fy = pol.drop_duplicates(["family_key", "policy_year"])
    return pd.crosstab(fy["policy_year"], fy["region"])
