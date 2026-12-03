"""Load and reconcile the dated source records for notebook 06."""

import pandas as pd

from . import data_analysis_01_growth as growth
from . import shared_paths as P
from .shared_analysis_window import ANALYSIS_START_DATE, ANALYSIS_END_DATE
from .shared_showcase import analysis_unit, parse_dictcol, parse_listcol
from .shared_window_settings import configured_window


ENDPOINTS = ('clinical_trials', 'patents', 'policy_documents')


def _patent_examples(records, links):
    """Match both ends of each displayed citation in the dated cohort and the patent reference list."""
    candidates = [
        ('US-12778501-B2', 'pub.1150926311', 'Wearable monitoring of activity and sleep',
         'Daily steps, cancer and cardiovascular disease'),
        ('CN-117747100-A', 'pub.1165260245', 'Estimating sleep apnoea risk',
         'Vitamin D, obesity and new cases of sleep apnoea'),
        ('US-11823774-B2', 'pub.1006980953', 'Storing genetic data in less space',
         'Identifying DNA variants inherited together'),
        ('WO-2025131019-A1', 'pub.1149791744', 'Reducing activity of the INHBE gene',
         'Rare INHBE variants and abdominal fat'),
    ]
    pairs = links.set_index(['endpoint_id', 'paper_id']).index.unique()
    papers = pd.read_parquet(P.SHOWCASE_PLUS, columns=['id', 'title', 'year', 'journal', 'doi'],
                            filters=[('id', 'in', [row[1] for row in candidates])]).set_index('id')
    examples = []
    for patent_id, paper_id, patent_label, paper_label in candidates:
        if (patent_id, paper_id) not in pairs:
            continue
        patent = records.loc[patent_id]
        if paper_id not in parse_listcol(patent.publication_ids):
            continue
        paper = papers.loc[paper_id]
        examples.append({
            'patent_id': patent_id, 'patent_year': int(patent.event_year), 'patent_label': patent_label,
            'patent_url': patent.dimensions_url, 'paper_year': int(paper.year),
            'journal': parse_dictcol(paper.journal).get('title', ''), 'paper_label': paper_label, 'doi': paper.doi,
            'source': f'{patent_id} · {patent.title} · cites {paper_id} · {paper.title} · {paper.doi}',
        })
        if len(examples) == 3:
            break
    return sorted(examples, key=lambda case: case['patent_year'], reverse=True)


def _cumulative_by_day(papers, trend):
    """Use indexed dates for milestone timing only when the whole cohort has day precision."""
    dated = papers[['id', 'date', 'publication_date']].drop_duplicates()
    if dated.id.isna().any() or dated.id.duplicated().any():
        raise ValueError('Publication milestones require a single publication date per paper ID.')
    if dated.empty or not dated.date.astype('string').str.fullmatch(r'\d{4}-\d{2}-\d{2}', na=False).all():
        return None
    if dated.publication_date.isna().any():
        return None
    counts = dated.groupby('publication_date').size()
    days = counts.index.union(pd.DatetimeIndex([ANALYSIS_START_DATE, ANALYSIS_END_DATE]).unique())
    cumulative = counts.reindex(days, fill_value=0).cumsum()
    year_totals = cumulative.groupby(cumulative.index.year).last().reindex(trend.index).ffill().fillna(0)
    if not year_totals.eq(trend.cumulative_papers).all():
        raise ValueError('The dated publication curve disagrees with notebook 01 at year end.')
    return cumulative


def read_evidence():
    """Use one dated paper cohort for the three endpoints and all case examples."""
    if (ANALYSIS_START_DATE, ANALYSIS_END_DATE) != configured_window('06_bespoke_analysis'):
        raise ValueError('Restart the kernel and run notebook 06 from its first cell to load the conference window.')
    if analysis_unit() != 'papers':
        raise ValueError('The conference figures and their reference tables use UKB_ANALYSIS_UNIT=papers.')
    trend = pd.read_csv(P.TABLE_GROWTH / 'figure_02_growth_and_reach_data.csv').set_index('year')
    totals = pd.read_csv(P.TABLE_GROWTH / 'endpoint_summary.csv').set_index('endpoint')
    sectors = pd.read_csv(P.TABLE_GROWTH / 'cross_sector_composition_summary.csv').set_index('non_academic_sector')
    breadth = pd.read_csv(P.TABLE_CONTENT / 'content_annual_coverage_and_breadth.csv')
    community = pd.read_csv(P.TABLE_AUTHOR_CHARACTERISTICS / 'headline_summary_statistics.csv').set_index('statistic')
    citation_tables = P.OUTPUT / 'non_topic_figures' / 'tables'
    field_citations = pd.read_csv(citation_tables / 'fig04_field_citation_impact.csv')
    citation_cohorts = pd.read_csv(citation_tables / 'fig02_cumulative_output_and_citation_stock.csv').set_index('year')
    specs = {key: growth.ENDPOINT_SPECS[key] for key in ENDPOINTS}
    papers = growth.load_growth_papers(specs)
    links, unique, _ = growth.reconstruct_all_endpoints(papers, specs)
    years = trend.index
    counts = papers.groupby('year').id.nunique().reindex(years, fill_value=0)
    if (years.min(), years.max()) != (ANALYSIS_START_DATE.year, ANALYSIS_END_DATE.year) or not counts.eq(trend.annual_papers).all():
        raise ValueError('Regenerate notebook 01 for this paper cohort and date window.')
    if (sectors.loc['Any listed sector', 'papers'] != trend.cumulative_cross_sector_papers.iloc[-1]
            or not (sectors.share_of_all_papers_pct - 100 * sectors.papers / counts.sum()).abs().lt(1e-6).all()):
        raise ValueError('Sector counts and shares do not match the dated publication cohort.')
    records = {
        'clinical_trials': pd.read_csv(P.CT_CSV, usecols=['id', 'brief_title', 'study_type']),
        'patents': pd.read_csv(P.TABLE_NON_ACADEMIC / 'patents_modularized_export.csv',
                               usecols=['id', 'title', 'publication_ids', 'dimensions_url']),
        'policy_documents': pd.read_csv(P.POLICY_CSV, usecols=['id', 'title', 'publisher_org']),
    }
    for key, metadata in records.items():
        joined = unique[key].merge(metadata, left_on='endpoint_id', right_on='id', how='left', validate='1:1')
        expected = totals.loc[key, f'unique_records_first_linked_by_{years.max()}']
        if joined.id.isna().any() or len(joined) != expected:
            raise ValueError(f'{key}: dated linked IDs disagree with the saved tables or endpoint metadata.')
        records[key] = joined.set_index('id')
    patent_papers = links['patents'].paper_id.nunique()
    if patent_papers != totals.loc['patents', f'linked_papers_{years.min()}_{years.max()}']:
        raise ValueError('The number of UK Biobank papers cited by patents disagrees with notebook 01.')
    policy = records['policy_documents']
    policy['publisher'] = policy.publisher_org.map(lambda value: parse_dictcol(value).get('name'))
    fields = breadth.loc[breadth.vocabulary.eq('for')].set_index('year')
    if not fields.corpus_papers.reindex(years).eq(counts).all():
        raise ValueError('Notebook 02 used different publication counts from notebook 01.')
    if not citation_cohorts.papers.reindex(years, fill_value=0).eq(counts).all():
        raise ValueError('Notebook 03 used different publication counts from notebook 01.')
    country_table = pd.read_csv(P.TABLE_AUTHOR_CHARACTERISTICS / 'country_metrics.csv')
    country_papers = country_table.dropna(subset=['iso3']).set_index('iso3', verify_integrity=True).unique_ukb_papers
    if country_papers.gt(0).sum() != int(community.loc['Countries represented', 'value']):
        raise ValueError('Country membership and the saved author analysis disagree.')
    return dict(trend=trend, cumulative_by_day=_cumulative_by_day(papers, trend),
                sectors=sectors, records=records, links=links, field_citations=field_citations, country_papers=country_papers,
                patent_examples=_patent_examples(records['patents'], links['patents']),
                fields=int(fields.cumulative_categories.iloc[-1]),
                countries=int(community.loc['Countries represented', 'value']))


def linked_example(e, key, record_id, wording):
    records = e['records'][key]
    if record_id not in records.index:
        return None
    papers = e['links'][key]
    cited = papers.loc[papers.endpoint_id.eq(record_id), 'paper_id']
    if cited.empty:
        raise ValueError(f'Missing citation link for example {record_id}')
    row = records.loc[record_id]
    title = row['brief_title' if key == 'clinical_trials' else 'title']
    return wording, int(row.event_year), f'{record_id} · {title} · cites {", ".join(cited.unique())}'
