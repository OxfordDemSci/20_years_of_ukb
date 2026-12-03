"""Load and reconcile the dated source records for notebook 06."""

import re

import pandas as pd

from . import data_analysis_01_growth as growth
from .data_analysis_04_non_academic_panels import load_altmetric
from . import shared_paths as P
from .shared_analysis_window import ANALYSIS_START_DATE, ANALYSIS_END_DATE, filter_analysis_window
from .shared_showcase import analysis_unit, endpoint_records, load_showcase, parse_dictcol, parse_listcol
from .shared_window_settings import configured_window


ENDPOINTS = ('clinical_trials', 'patents', 'policy_documents')
FUNDER_ENDPOINTS = ('datasets', *ENDPOINTS)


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


# Match specific award wording. A nearby mention of another organisation's fellowship
# is common in multi-funder disclosures, so proximity alone cannot establish support.
FUNDERS = {
    'BHF': ('British Heart Foundation', 'grid.452924.c', r'British Heart Foundation|BHF'),
    'CRUK': ('Cancer Research UK', 'grid.11485.39',
             r'Cancer Research (?:UK|U\.K\.|United Kingdom)|CR[- ]?UK'),
}
STUDENT = 'student_or_research_training'
EARLY = 'postdoctoral_or_early_career'
DEVELOPMENT = 'career_development_or_establishment'
_AWARD_WORDS = {
    STUDENT: (r'studentships?|(?:Ph\.?\s?D\.?|DPhil|doctoral|undergraduate|master[’\']?s?)'
              r'\s+(?:research\s+)?(?:students?(?:hips?)?|scholarships?|(?:training )?program(?:me)?s?|fellowships?|bursar(?:y|ies))'
              r'|clinical research training fellowships?'),
    EARLY: (r'(?:post[-‐‑– ]?doc(?:toral)?|early[-‐‑– ]career)\s+'
            r'(?:(?:basic science|clinical|research|training|transition)\s+){0,3}'
            r'(?:fellow(?:ships?)?s?|researchers?|scientists?|awards?|grants?)'),
    DEVELOPMENT: r'career development fellowships?',
}
_AWARD_PREFIX = (r'(?:(?:population research|research careers|committee|immediate|clinical|research|'
                 r'cardiovascular biomedicine|Cambridge Cancer Centre|centre (?:for|of) research excellence|'
                 r'(?:four|4)[-‐‑– ]year|MB|Pat Merriman|Mautner|CRE|non-clinical|DTP|and University of Glasgow)'
                 r'[ (–-]+){0,4}')
_AWARD_FROM = (r'\s+(?:(?:who\s+)?(?:is\s+|was\s+)?(?:jointly\s+)?'
               r'(?:funded|supported|provided|awarded|sponsored)\s+by|from|of|through)\s+(?:the\s+)?(?:Cambridge\s+)?')
_BHF_CODES = {
    STUDENT: re.compile(r'\bFS/(?:PhD|4yPhD|MBPhD|CRTF)/(?:[A-Z]/)?\d{2}/\d+\b', re.I),
    EARLY: re.compile(r'\bFS/IPBSRF/\d{2}/\d+\b', re.I),
}
TEXT_REVIEW = 'Text mention only; review'
NO_AWARD = 'No qualifying award found'


def _award_patterns(code):
    aliases = FUNDERS[code][2]
    funder = rf'\b(?:the)?(?:{aliases})(?!\w)'
    named = rf'{funder}(?:\s*\((?:{aliases})\))?'
    awards = _AWARD_WORDS.copy()
    if code == 'CRUK':
        awards[EARLY] += r'|clinician scientist fellowships?'
        awards[DEVELOPMENT] += r'|career establishment awards?'
    wording = {stage: re.compile(rf'(?:{named}[\s:(–-]+{_AWARD_PREFIX}(?:{award})\b|'
                                 rf'\b(?:{award}){_AWARD_FROM}{named})', re.I)
               for stage, award in awards.items()}
    period = (r'\bfor (?:his|her|their) (?:PhD|DPhil) (?:period|studies),\s+'
              r'(?:[A-Z][\w.’-]*\s+){1,4}(?:was|is) (?:supported|funded) by (?:the )?')
    wording[STUDENT] = re.compile(rf'{wording[STUDENT].pattern}|{period}{named}', re.I)
    return re.compile(funder, re.I), wording, awards


def _excerpt(text, match):
    # Keep context for recipient initials and grant numbers, avoiding partial words at the edges.
    start = text.rfind(' ', 0, max(0, match.start() - 60)) + 1
    end = text.find(' ', min(len(text), match.end() + 85))
    return ('…' if start else '') + text[start:end if end >= 0 else None] + ('…' if end >= 0 else '')


def _funder_grants(grants, name, awards, codes):
    """Index each target award by its own ID before joining it to the paper's supporting grants."""
    result = {}
    patterns = {stage: re.compile(rf'\b(?:{expr})\b', re.I) for stage, expr in awards.items()}
    for grant in grants[grants.funder_org_name.eq(name)].itertuples():
        numbers = [entry['project_num'] for entry in parse_listcol(grant.project_numbers) if entry.get('project_num')]
        schemes = parse_listcol(grant.funding_schemes)
        label = ' · '.join(filter(None, [grant.id, ', '.join(numbers), grant.title, ', '.join(schemes)]))
        text = ' | '.join(filter(None, [grant.title, *schemes]))
        stages = {stage for stage, matcher in patterns.items() if matcher.search(text)}
        stages.update(stage for stage, pattern in codes.items() if any(pattern.fullmatch(n) for n in numbers))
        result[grant.id] = label, stages
    return result


def _statement_matches(sections, pattern, code_pattern):
    excerpts = []
    for field, text in sections.items():
        match = pattern.search(text)
        if match is None and code_pattern:
            match = code_pattern.search(text)
        if match:
            excerpts.append(f'{field}: {_excerpt(text, match)}')
    return ' | '.join(excerpts)


def _uk_affiliations(raw):
    return ' | '.join(sorted({aff['name'] for author in parse_listcol(raw)
                              for aff in parse_listcol(author.get('affiliations'))
                              if aff.get('country_code') == 'GB' and aff.get('name')}))


def _screen_funder(papers, grants, code):
    name, org_id, _ = FUNDERS[code]
    funder, patterns, awards = _award_patterns(code)
    codes = _BHF_CODES if code == 'BHF' else {}
    grant_index = _funder_grants(grants, name, awards, codes)
    rows = []
    for paper in papers.itertuples():
        indexed = any(f.get('id') == org_id or f.get('name') == name for f in parse_listcol(paper.funders))
        award_ids = sorted(g for g in set(parse_listcol(paper.supporting_grant_ids)) if g in grant_index)
        sections = {field: ' '.join(value.split()) for field in ('funding_section', 'acknowledgements')
                    if isinstance(value := getattr(paper, field), str) and value.strip()}
        mention = _statement_matches(sections, funder, None)
        # A scheme-specific reference can identify BHF even if its name is missing.
        if not (indexed or award_ids or mention or any(p.search(t) for p in codes.values() for t in sections.values())):
            continue
        row = dict(publication_id=paper.id, title=paper.title, doi=paper.doi, date=paper.date,
                   year=paper.year, journal=parse_dictcol(paper.journal).get('title', ''),
                   publication_url=f'https://doi.org/{paper.doi}' if pd.notna(paper.doi) and paper.doi
                   else paper.dimensions_url, uk_affiliations=paper.uk_affiliations,
                   funder=name, indexed_funder=indexed, funder_grant_ids=' | '.join(award_ids),
                   funder_grant_details=' | '.join(grant_index[g][0] for g in award_ids), funder_mention_excerpt=mention)
        for stage, pattern in patterns.items():
            statement = _statement_matches(sections, pattern, codes.get(stage))
            linked = ' | '.join(grant_index[g][0] for g in award_ids if stage in grant_index[g][1])
            row[stage + '_statement'], row[stage + '_grant'] = statement, linked
            row[stage] = bool(statement or linked)
        statement = any(row[k + '_statement'] for k in patterns)
        grant = any(row[k + '_grant'] for k in patterns)
        row['career_evidence'] = {(True, True): 'Statement and linked award', (True, False): 'Paper statement only',
                                  (False, True): 'Linked award only', (False, False): NO_AWARD}[statement, grant]
        row['funder_match'] = ('Indexed funder or linked grant' if indexed or award_ids else
                               'Explicit award in paper' if statement else TEXT_REVIEW)
        rows.append(row)
    cols = ['publication_id', 'title', 'doi', 'date', 'year', 'journal', 'publication_url', 'uk_affiliations',
            'funder', 'funder_match', 'career_evidence', *patterns,
            *(stage + suffix for stage in patterns for suffix in ('_statement', '_grant')),
            'indexed_funder', 'funder_grant_ids', 'funder_grant_details', 'funder_mention_excerpt']
    result = pd.DataFrame(rows, columns=cols)
    priority = result.career_evidence.map({'Statement and linked award': 0, 'Paper statement only': 1,
                                           'Linked award only': 2, NO_AWARD: 3})
    return (result.assign(priority=priority, review=result.funder_match.eq(TEXT_REVIEW))
            .sort_values(['review', 'priority', 'date', 'publication_id'], ascending=[True, True, False, True])
            .drop(columns=['priority', 'review']).reset_index(drop=True))


def funder_publications():
    """Screen distinct, UK-affiliated publications through the inclusive notebook cutoff."""
    specs = {key: growth.ENDPOINT_SPECS[key] for key in FUNDER_ENDPOINTS}
    arrays = [column for key, spec in specs.items()
              for column in (spec['id_col'], f'{key}__id', spec['event_col'])]
    columns = ['id', 'title', 'doi', 'date', 'year', 'journal', 'dimensions_url', 'research_org_countries', 'authors',
               'funders', 'supporting_grant_ids', 'funding_section', 'acknowledgements', 'times_cited', *arrays]
    papers = filter_analysis_window(load_showcase(columns=columns, parse=arrays, unit='papers'))
    if papers.id.isna().any() or papers.id.duplicated().any():
        raise ValueError('Funder screening requires a unique identifier for every publication.')
    uk = papers[papers.research_org_countries.map(
        lambda raw: any(country.get('id') == 'GB' for country in parse_listcol(raw)))].copy()
    uk['uk_affiliations'] = uk.authors.map(_uk_affiliations)
    uk = growth.restrict_endpoint_dates(uk, specs)
    news = load_altmetric(papers.assign(doi_clean=papers.doi.astype('string').str.strip().str.lower()))
    news = news.groupby('id')['News mentions'].max()
    reach = pd.DataFrame({
        'publication_id': uk.id,
        'snapshot_citations': pd.to_numeric(uk.times_cited, errors='raise').astype('Int64'),
        'snapshot_news_mentions': uk.id.map(news).astype('Int64'),
    })
    for key, spec in specs.items():
        reach[f'{key}_ids'] = uk[spec['id_col']].map(lambda ids: ' | '.join(sorted(set(ids))))
    grants = endpoint_records('grants', fields=['funder_org_name', 'title', 'funding_schemes', 'project_numbers'])
    return {code: _screen_funder(uk, grants, code).merge(reach, on='publication_id', validate='1:1')
            for code in FUNDERS}, len(uk)


def portfolio_outcomes(papers):
    """Summarise a paper cohort, counting a shared endpoint once within its portfolio."""
    counts = {}
    for key in FUNDER_ENDPOINTS:
        ids = papers[f'{key}_ids'].fillna('')
        linked = ids[ids.ne('')]
        counts[key] = (linked.str.split(' | ', regex=False).explode().nunique(), len(linked))
    for key in ('snapshot_citations', 'snapshot_news_mentions'):
        values = papers[key]
        counts[key] = (values.sum(min_count=1), int(values.gt(0).sum()))
    return pd.DataFrame.from_dict(counts, orient='index', columns=['outcomes', 'papers_with_evidence'])


def portfolio_activity_years(papers):
    """Look up event years for the distinct, already date-filtered IDs in each funder portfolio."""
    result = {}
    for key in FUNDER_ENDPOINTS:
        ids = papers[f'{key}_ids'].replace('', pd.NA).dropna().str.split(' | ', regex=False).explode().unique()
        field = growth.ENDPOINT_SPECS[key]['event_col'].split('__')[1]
        records = endpoint_records(key, fields=[field]).set_index('id', verify_integrity=True)
        dates = records.loc[ids, field].astype('string')
        years = dates.str.extract(r'^(\d{4})(?:\b|$)', expand=False).astype('Int64')
        if years.isna().any() or not years.between(ANALYSIS_START_DATE.year, ANALYSIS_END_DATE.year).all():
            raise ValueError(f'Missing or out-of-window {key} event date in the portfolio.')
        result[key] = years.value_counts().sort_index()
    return result
