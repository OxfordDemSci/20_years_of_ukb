"""Regression cases from the multi-funder funding statements in notebook 06."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from utils.data_analysis_06_bespoke_analysis_sources import (
    EARLY, NO_AWARD, STUDENT, TEXT_REVIEW, _screen_funder,
)


def test_career_award_belongs_to_the_named_funder():
    publications = pd.DataFrame([
        {'id': 'mixed', 'funders': [{'name': 'Cancer Research UK'}], 'supporting_grant_ids': ['grant.bhf'],
         'funding_section': 'A PhD studentship from the Medical Research Council and a Cancer Research UK programme grant.'},
        {'id': 'training', 'funding_section': 'Research was supported by a BHF clinical research training fellowship.'},
        {'id': 'postdoctoral', 'funding_section': 'Access was funded by a CRUK Population Research Postdoctoral Fellowship.'},
        {'id': 'infrastructure', 'acknowledgements': 'Cancer Research UK supported the consortium infrastructure.'},
        {'id': 'scheme', 'supporting_grant_ids': ['grant.cruk']},
    ]).assign(title='Example', doi='', year=2025, date='2025-06-01', journal={}, dimensions_url='', uk_affiliations='Oxford')
    grants = pd.DataFrame([
        {'id': 'grant.bhf', 'funder_org_name': 'British Heart Foundation', 'title': 'PhD studentship'},
        {'id': 'grant.cruk', 'funder_org_name': 'Cancer Research UK', 'title': 'General project',
         'funding_schemes': ['Research Careers Committee']},
    ]).assign(project_numbers=None)
    bhf = _screen_funder(publications, grants, 'BHF').set_index('publication_id')
    cruk = _screen_funder(publications, grants, 'CRUK').set_index('publication_id')
    assert bhf.at['mixed', 'career_evidence'] == 'Linked award only'
    assert cruk.at['mixed', 'career_evidence'] == NO_AWARD
    assert cruk.at['scheme', 'career_evidence'] == NO_AWARD
    assert bhf.at['training', STUDENT]
    assert cruk.at['postdoctoral', EARLY] and not cruk.at['postdoctoral', STUDENT]
    assert cruk.at['postdoctoral', 'funder_match'] == 'Explicit award in paper'
    assert cruk.at['infrastructure', 'funder_match'] == TEXT_REVIEW
    assert 'training' not in cruk.index


def test_shared_outputs_count_once_per_portfolio_and_missing_news_is_unknown():
    from utils.data_analysis_06_bespoke_analysis_sources import portfolio_outcomes

    papers = pd.DataFrame({
        'patents_ids': ['p1 | p2', 'p2', ''], 'datasets_ids': ['', '', ''],
        'clinical_trials_ids': ['', '', ''], 'policy_documents_ids': ['g1', '', 'g1'],
        'snapshot_citations': pd.array([4, 6, 0], dtype='Int64'),
        'snapshot_news_mentions': pd.array([pd.NA, 3, 0], dtype='Int64'),
    })
    whole = portfolio_outcomes(papers)
    assert tuple(whole.loc['patents']) == (2, 2)
    assert tuple(whole.loc['policy_documents']) == (1, 2)
    assert tuple(whole.loc['snapshot_citations']) == (10, 2)
    assert tuple(whole.loc['snapshot_news_mentions']) == (3, 1)
    subset = portfolio_outcomes(papers.iloc[:1])
    assert tuple(subset.loc['policy_documents']) == (1, 1)
    assert pd.isna(subset.loc['snapshot_news_mentions', 'outcomes'])
