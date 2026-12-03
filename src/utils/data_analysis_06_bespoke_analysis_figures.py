"""Build, preview and export conference and funder graphics for notebook 06."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd
from PIL import Image

from .data_analysis_06_bespoke_analysis_sources import (
    DEVELOPMENT, EARLY, FUNDERS, NO_AWARD, STUDENT, TEXT_REVIEW, linked_example,
    portfolio_activity_years, portfolio_outcomes, read_evidence,
)
from . import shared_paths as P
from . import shared_style as S
from .shared_analysis_window import ANALYSIS_START_DATE, ANALYSIS_END_DATE, FIRST_FULL_YEAR, LAST_FULL_YEAR


OUT = P.FIG_DATA_ANALYSIS / '06_bespoke_analysis'
WHITE = S.SEPARATOR_COLOR
INK, STEEL_BLUE, CORAL = S.palette('navy', 'steel_blue', 'red')
MUTED, RULE = S.neutral('muted'), S.neutral('light')
BAR_OUTLINE = {'edgecolor': 'black', 'linewidth': S.stroke('edge')}
NON_ACADEMIC = S.load_style('04_non_academic_panels', activate=False)
CONFERENCE_STYLE = S.load_settings()['style']['base']['conference']
FONT = CONFERENCE_STYLE['font_family']
POINTS = CONFERENCE_STYLE['text_points']
LEFT, RIGHT = .052, .948
CASE_LEFT = .605
PAPER_REFERENCE = (
    'Yan J, Liu M, Rahal C, Allen NE, Lewandowski AJ, Rutter MK, Lacey B & Mills MC. '
    'The Evolution and Impact of UK Biobank into a Global Scientific Infrastructure. Work in progress.'
)


def _period():
    if ANALYSIS_START_DATE.dayofyear == 1 and ANALYSIS_END_DATE.strftime('%m-%d') == '12-31':
        return f'{ANALYSIS_START_DATE.year}–{ANALYSIS_END_DATE.year}'
    return (f'{ANALYSIS_START_DATE.day} {ANALYSIS_START_DATE:%b %Y} – '
            f'{ANALYSIS_END_DATE.day} {ANALYSIS_END_DATE:%b %Y}')


def _text(fig, x, y, value, role, color=INK, weight='normal', **kwargs):
    return fig.text(x, y, value, fontsize=POINTS[role], fontfamily=FONT, fontweight=weight,
                    color=color, va='top', linespacing=1.42, **kwargs)


def _rule(fig, x0, x1, y, color, width=.8):
    fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure,
                          color=color, linewidth=width, solid_capstyle='butt'))


def _canvas(section, title, subtitle):
    fig = plt.figure(figsize=CONFERENCE_STYLE['figsize'], facecolor=WHITE)
    _rule(fig, LEFT, LEFT + .024, .936, CORAL, 3)
    _text(fig, LEFT + .038, .950, f'UK BIOBANK   /   {section.upper()}', 'metadata', INK, 'semibold')
    _text(fig, RIGHT, .950, _period(), 'metadata', MUTED, ha='right')
    _text(fig, LEFT, .879, title, 'headline', INK, 'bold')
    _text(fig, LEFT, .777, subtitle, 'subtitle', MUTED)
    _text(fig, LEFT, .060, PAPER_REFERENCE, 'reference', MUTED)
    return fig


def _year_ticks(years):
    count = min(5, len(years))
    return np.unique(np.round(np.linspace(years[0], years[-1], count)).astype(int))


def _ranked_bars(fig, bounds, values, label_format, *, labels=None, category_colors=None,
                 accent=INK, percentages=False):
    """Align names and values in columns. Percentage tracks represent all eligible papers."""
    ax = fig.add_axes(bounds)
    limit = 1 if percentages or values.empty else max(1, values.max())
    category_colors = category_colors or {}
    for rank, (label, value) in enumerate(values.items()):
        row = len(values) - 1 - rank
        color = category_colors.get(label, accent if rank == 0 else STEEL_BLUE)
        ax.text(0, row + .06, (labels or {}).get(label, label), va='bottom', size=POINTS['body'], color=INK)
        ax.text(limit, row + .06, format(value, label_format), ha='right', va='bottom',
                size=POINTS['subtitle'], weight='bold', color=INK)
        if percentages:
            ax.hlines(row - .16, 0, limit, color=RULE, lw=.9, zorder=0)
        if value > 0:
            ax.barh(row - .16, value, height=.18, color=color, clip_on=False, **BAR_OUTLINE)
    ax.set(xlim=(0, limit), ylim=(-.45, len(values) - .36))
    ax.axis('off')


def _time_axis(ax, years):
    ax.set_xlim(years[0] - .48, years[-1] + .55)
    ax.set_xticks(_year_ticks(years))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.tick_params(length=0, labelsize=POINTS['note'], colors=MUTED, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=RULE, linewidth=.7, linestyle=(0, (2, 3)))
    ax.spines[:].set_visible(False)
    ax.spines['bottom'].set_visible(True)
    ax.spines['bottom'].set_color(RULE)


def _case(fig, index, heading, subject, *, swatch=None):
    """Place a source-matched example beside its chart."""
    top = .592 - index * .213
    _rule(fig, CASE_LEFT, RIGHT, top + .022, RULE)
    left = CASE_LEFT
    if swatch:
        _rule(fig, left, left + .016, top - .014, swatch, 4)
        left += .025
    _text(fig, left, top, heading, 'annotation', INK, 'semibold')
    _text(fig, CASE_LEFT, top - .047, subject, 'example', INK, 'semibold')


def footprint(e):
    sectors = e['sectors']
    any_sector = sectors.loc['Any listed sector']
    shares = sectors.drop('Any listed sector').share_of_all_papers_pct.sort_values(ascending=False)
    title = ('Healthcare is the most common partner sector' if shares.index[0] == 'Healthcare'
             else 'Cross-sector teams in UK Biobank research')
    fig = _canvas('Collaboration', title,
                  'UK Biobank publications link education organisations to healthcare, government, nonprofits and companies.')
    _text(fig, LEFT, .682, 'Papers pairing education with another sector', 'compact_section', INK, 'semibold')
    ring = fig.add_axes([LEFT, .261, .408, .37])
    total = int(e['trend'].cumulative_papers.iloc[-1])
    if total:
        ring.pie([any_sector.papers, total - any_sector.papers], startangle=90, counterclock=False,
                 colors=[STEEL_BLUE, RULE], radius=1.16, wedgeprops={'width': .26, 'edgecolor': WHITE})
    ring.text(0, 0, f'{any_sector.share_of_all_papers_pct:.1f}%', ha='center', va='center',
              color=INK, fontsize=POINTS['headline'], weight='bold')
    ring.set_axis_off()
    _text(fig, LEFT + .204, .242, f'{int(any_sector.papers):,} of {total:,} publications', 'subtitle', INK,
          'semibold', ha='center')
    _text(fig, .521, .682, 'Share of all papers by partner sector', 'section', INK, 'semibold')
    sectors_palette = NON_ACADEMIC['sector_colors']
    colors = {'Healthcare': sectors_palette['Hospital/Clinical'],
              'Government': sectors_palette['Government/Public'],
              'Nonprofit': sectors_palette['Nonprofit/Charity'],
              'Company': S.palette('navy')}
    _ranked_bars(fig, [.521, .200, RIGHT - .521, .414], shares / 100, '.1%', category_colors=colors, percentages=True,
                 labels={'Company': 'Companies', 'Nonprofit': 'Nonprofit organisations'})
    _text(fig, LEFT, .153, 'Sector shares can overlap. The overall share counts each paper once.', 'note', MUTED)
    return fig, ()


def _elapsed_label(days):
    months = round(days / (365.2425 / 12))
    if months < 1:
        return f'{days} day' if days == 1 else f'{days} days'
    if months < 36:
        return f'{months} month' if months == 1 else f'{months} months'
    years, remainder = divmod(months, 12)
    label = f'{years} years'
    if remainder:
        label += f' {remainder} month' + ('s' if remainder != 1 else '')
    return label


def _publication_milestones(daily, total):
    step = 5_000
    while total >= 5 * step:
        step *= 2
    milestones = {}
    if daily is not None:
        for count in range(step, total + 1, step):
            milestones[count] = daily.index[daily.searchsorted(count)]
    return step, milestones


def growth_curves(e):
    trend = e['trend']
    total = int(trend.cumulative_papers.iloc[-1])
    daily = e['cumulative_by_day']
    end = ANALYSIS_END_DATE
    start = ANALYSIS_START_DATE
    step, milestones = _publication_milestones(daily, total)
    compare = len(milestones) >= 2
    title = f'{total:,} papers using UK Biobank'
    subtitle = 'Each paper is counted once, in its publication year.'
    if compare:
        last = max(milestones)
        previous = last // 2 if len(milestones) == 4 else last - step
        pivot = milestones[previous]
        elapsed = _elapsed_label((milestones[last] - pivot).days)
        title = f'From {previous:,} to {last:,} papers in {elapsed}'
        subtitle = f'Researchers published {total:,} UK Biobank papers by {end.day} {end:%B %Y}'
        year_start = max(start, pd.Timestamp(end.year, 1, 1))
        rate = trend.annual_papers.iloc[-1] / ((end - year_start).days + 1)
        if rate >= 1:
            subtitle += f', averaging about {rate:,.0f} a day that year'
        subtitle += '.'
    fig = _canvas('Publication growth', title, subtitle)

    chart_right = .597 if compare else RIGHT
    _text(fig, LEFT, .672, 'Cumulative publications', 'section', INK, 'semibold')
    ax = fig.add_axes([LEFT + .058, .205, chart_right - LEFT - .058, .379])
    if daily is None:
        # Annual totals still give a complete curve when individual dates lack day precision.
        dates = [min(pd.Timestamp(year, 12, 31), end) for year in trend.index]
        ax.plot(dates, trend.cumulative_papers, color=STEEL_BLUE, lw=2.8, marker='o', ms=4)
    else:
        early = daily.loc[:pivot] if compare else daily
        ax.fill_between(early.index, 0, early.to_numpy(), step='post', color=STEEL_BLUE, alpha=.09, lw=0)
        ax.step(early.index, early, where='post', color=STEEL_BLUE, lw=2.4)
        if compare:
            later = daily.loc[pivot:]
            ax.fill_between(later.index, 0, later.to_numpy(), step='post', color=CORAL, alpha=.11, lw=0)
            ax.step(later.index, later, where='post', color=CORAL, lw=2.8)
            for count, date in milestones.items():
                color = STEEL_BLUE if count <= previous else CORAL
                ax.scatter(date, daily.at[date], s=54, color=color, edgecolor=WHITE, lw=1.4, zorder=4)
                if count in (previous, last):
                    ax.annotate(f'{count:,}  ·  {date:%b %Y}', (date, daily.at[date]),
                                xytext=(-7, 3), textcoords='offset points', ha='right', va='bottom',
                                color=INK, fontsize=POINTS['annotation'], weight='semibold')
    ax.set_xlim(start, max(end, start + pd.Timedelta(days=1)))
    ax.set_ylim(0, max(total, 1) * 1.11)
    if (end - start).days >= 3 * 365:
        tick_step = max(1, round((end.year - start.year) / 4))
        ax.xaxis.set_major_locator(mdates.YearLocator(base=tick_step))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    else:
        locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.tick_params(length=0, labelsize=POINTS['metadata'], colors=MUTED, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=RULE, lw=.8)
    ax.spines[:].set_visible(False)

    if compare:
        left = .654
        _text(fig, left, .672, f'Time to add {step:,} papers', 'section', INK, 'semibold')
        _text(fig, left, .622, f'Starting on {start.day} {start:%B %Y}', 'annotation', MUTED)
        dates = pd.DatetimeIndex([start, *milestones.values()])
        days = (dates[1:] - dates[:-1]).days
        bars = fig.add_axes([left, .168, RIGHT - left, .397])
        for index, (count, duration) in enumerate(zip(milestones, days)):
            row = len(days) - index - 1
            color = STEEL_BLUE if count <= previous else CORAL
            label = f'{count - step:,} to {count:,}'
            bars.text(0, row + .12, label, color=INK, fontsize=POINTS['body'], va='bottom')
            bars.text(1, row + .12, _elapsed_label(duration), transform=bars.get_yaxis_transform(),
                      color=INK, fontsize=POINTS['body'], weight='bold', ha='right', va='bottom')
            if duration > 0:
                bars.barh(row - .11, duration, height=.20, color=color, clip_on=False, **BAR_OUTLINE)
        bars.set(xlim=(0, max(1, days.max())), ylim=(-.38, len(days) - .35))
        bars.axis('off')
    return fig, ()


def scientific_reach(e):
    from .data_analysis_05_author_plots import load_world_geometries

    fields = e['field_citations'].nlargest(3, 'fractional_citations').set_index('for_name')
    fig = _canvas('Scientific reach', f'{e["countries"]:,} countries and {e["fields"]:,} research fields',
                  'Authors’ affiliations locate participating countries. Each paper’s citations are split equally across its fields.')
    _text(fig, LEFT, .682, 'Papers by country of author affiliation', 'section', INK, 'semibold')
    ax = fig.add_axes([LEFT, .199, .491, .423])
    world = load_world_geometries().to_crs('EPSG:8857')
    map_colors = [RULE, *S.palette('cream', 'light_blue', 'steel_blue', 'navy')]
    counts = world.iso3.map(e['country_papers']).fillna(0)
    bands = np.digitize(counts, [1, 10, 100, 1000])
    world.plot(ax=ax, color=np.array(map_colors)[bands], edgecolor=WHITE, linewidth=.34)
    ax.margins(0)
    ax.axis('off')
    key = [Patch(facecolor=c, label=label) for c, label in
           zip(map_colors, ['0', '1–9', '10–99', '100–999', '1,000+'])]
    fig.legend(handles=key, loc='center', bbox_to_anchor=(LEFT + .245, .144), ncols=5,
               fontsize=POINTS['annotation'], frameon=False, handlelength=1.2, handletextpad=.4, columnspacing=.95)
    _text(fig, .571, .682, 'Fields with the most citations', 'section', INK, 'semibold')
    _ranked_bars(fig, [.571, .211, RIGHT - .571, .395], fields.fractional_citations, ',.0f')
    _text(fig, .571, .153, 'Citations recorded at extraction, rounded.', 'note', MUTED)
    return fig, ()


def trials(e):
    records = e['records']['clinical_trials']
    years = e['trend'].index.to_numpy()
    types = records.study_type.fillna('Unclassified')
    annual = pd.crosstab(records.event_year, types).reindex(years, fill_value=0)
    colors = S.load_style('04_non_academic_01_clinical_trials', activate=False)['trial_type_colors']
    groups = [group for group in colors if group in annual]
    extra = annual.columns.difference(groups)
    if len(extra):
        annual['Other'] = annual[extra].sum(axis=1)
        groups.append('Other')
    fig = _canvas('Clinical research', f'{len(records):,} trial records cite UK Biobank research',
                  'Both interventional and observational studies reference UK Biobank papers in their registry records.')
    _text(fig, LEFT, .682, 'Trials started each year', 'section', INK, 'semibold')
    ax = fig.add_axes([LEFT + .035, .232, .450, .324])
    bottom = np.zeros(len(years))
    handles = []
    for group in groups:
        color = colors.get(group, S.neutral('missing'))
        present = annual[group].to_numpy() > 0
        bars = ax.bar(years[present], annual.loc[present, group], bottom=bottom[present],
                      width=.72, color=color, **BAR_OUTLINE)
        if years[-1] > LAST_FULL_YEAR and present[-1]:
            bars[-1].set_hatch('//')
        bottom += annual[group].to_numpy()
        handles.append(Patch(facecolor=color, label=f'{group} ({annual[group].sum():,})', **BAR_OUTLINE))
    if handles:
        ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0, 1.035),
                  ncols=len(groups), frameon=False, fontsize=POINTS['note'], handlelength=1, columnspacing=1.2,
                  borderaxespad=0, labelcolor=INK)
    ax.set_ylim(0, max(1, bottom.max()) * 1.10)
    _time_axis(ax, years)
    _text(fig, CASE_LEFT, .682, 'Examples from trial registries', 'section', INK, 'semibold')
    examples = [
        ('Interventional', 'NCT06934681', 'Testing exercise before\nweight-loss surgery'),
        ('Observational', 'NCT04440800', 'Using activity trackers to detect\nside effects of cancer treatment'),
    ]
    notes = []
    for i, (group, rid, wording) in enumerate(examples):
        case = linked_example(e, 'clinical_trials', rid, wording)
        if case and records.at[rid, 'study_type'] == group:
            _case(fig, i, f'{group}   ·   {case[1]}   ·   {rid}', case[0], swatch=colors[group])
            notes.append(case[2])
    note = 'Registry references can be added after a trial has started.'
    if years[-1] > LAST_FULL_YEAR:
        note += f' The striped bar covers starts through {ANALYSIS_END_DATE.day} {ANALYSIS_END_DATE:%B %Y}.'
    _text(fig, LEFT, .153, note, 'note', MUTED)
    return fig, notes


def patents(e):
    records = e['records']['patents']
    examples = e['patent_examples']
    n_papers = e['links']['patents'].paper_id.nunique()
    fig = _canvas('Patent citations', f'{len(records):,} patent documents cite UK Biobank research',
                  f'Together, these documents reference {n_papers:,} distinct UK Biobank papers.')
    years = e['trend'].index.to_numpy()
    annual = records.event_year.value_counts().reindex(years, fill_value=0).sort_index()
    if annual.sum() != len(records):
        raise ValueError('Every patent document in the headline must have an in-window publication year.')
    observed = annual[annual.gt(0)]
    _text(fig, LEFT, .682, 'Citing patent documents by publication year', 'compact_section', INK, 'semibold')
    chart_right = .474 if examples else RIGHT
    ax = fig.add_axes([LEFT + .036, .232, chart_right - LEFT - .036, .356])
    if not observed.empty:
        years = annual.loc[observed.index[0]:].index.to_numpy()
    bars = ax.bar(observed.index, observed, color=CORAL, width=.69, **BAR_OUTLINE)
    for bar, (year, count) in zip(bars, observed.items()):
        if year > LAST_FULL_YEAR or year < FIRST_FULL_YEAR:
            bar.set_hatch('//')
        ax.annotate(f'{count:,}', (year, count), xytext=(0, 4), textcoords='offset points',
                    ha='center', color=INK, size=POINTS['small_tick'], weight='semibold')
    ax.set_ylim(0, max(1, annual.max()) * 1.17)
    _time_axis(ax, years)
    if ANALYSIS_END_DATE.year > LAST_FULL_YEAR:
        _text(fig, LEFT, .153, f'{ANALYSIS_END_DATE.year} includes documents published through '
              f'{ANALYSIS_END_DATE.day} {ANALYSIS_END_DATE:%B}.', 'note', MUTED)

    if examples:
        left = .535
        _text(fig, left, .682, 'Examples of patent citations', 'section', INK, 'semibold')
        markers = [Line2D([], [], ls='none', marker=marker, color=color, label=label)
                   for marker, color, label in [('o', STEEL_BLUE, 'Study published'), ('D', CORAL, 'Patent published')]]
        fig.legend(handles=markers, bbox_to_anchor=(left, .630), loc='upper left', ncols=2,
                   frameon=False, borderaxespad=0, fontsize=POINTS['small_legend'], handlelength=.8, columnspacing=1.5)
        first = min(case['paper_year'] for case in examples)
        last = max(case['patent_year'] for case in examples)
        for index, case in enumerate(examples):
            top = .559 - index * .152
            _text(fig, left, top, case['patent_label'], 'patent_subject', INK, 'semibold', url=case['patent_url'])
            _text(fig, left, top - .040, 'Study · ' + case['paper_label'], 'note', MUTED,
                  url=f'https://doi.org/{case["doi"]}')
            timeline = fig.add_axes([left, top - .122, RIGHT - left, .052])
            paper_year, patent_year = case['paper_year'], case['patent_year']
            timeline.set(xlim=(first - 1.35, last + 1.35), ylim=(-1, 1))
            timeline.hlines(0, paper_year, patent_year, color=STEEL_BLUE, lw=1.7)
            for year, marker, color, side in [(paper_year, 'o', STEEL_BLUE, -1), (patent_year, 'D', CORAL, 1)]:
                timeline.plot(year, 0, marker=marker, color=color, markersize=6)
                timeline.annotate(str(year), (year, 0), xytext=(side * 7, 0), textcoords='offset points',
                                  ha='right' if side < 0 else 'left', va='center', size=POINTS['small_legend'], color=INK)
            timeline.set_axis_off()
    return fig, [case['source'] for case in examples]


def policy(e):
    records = e['records']['policy_documents']
    by_publisher = records.publisher.value_counts()
    complete_years = FIRST_FULL_YEAR <= LAST_FULL_YEAR
    coverage = (f'Policy documents are dated by year only. Counts cover {FIRST_FULL_YEAR}–{LAST_FULL_YEAR}.'
                if complete_years else 'The study window contains no complete policy publication years.')
    fig = _canvas('Public policy', f'{len(by_publisher):,} organisations cite UK Biobank research in policy',
                  f'{len(records):,} documents cite UK Biobank papers. {coverage}')
    _text(fig, LEFT, .682, 'Leading publishers by document count', 'section', INK, 'semibold')
    short_names = {
        'Centers for Disease Control and Prevention': 'US Centers for Disease Control and Prevention',
        'National Bureau of Economic Research': 'US National Bureau of Economic Research',
        'Organisation For Economic Co-Operation and Development': 'OECD',
    }
    if len(by_publisher):
        _ranked_bars(fig, [LEFT, .148, .49, .465], by_publisher.head(5), ',d',
                     labels=short_names, accent=NON_ACADEMIC['stream_colors']['policy'])
    _text(fig, CASE_LEFT, .682, 'Policy documents published each year', 'compact_section', INK, 'semibold')
    if complete_years:
        years = np.arange(FIRST_FULL_YEAR, LAST_FULL_YEAR + 1)
        counts = records.event_year.value_counts().reindex(years, fill_value=0)
        ax = fig.add_axes([CASE_LEFT + .032, .452, RIGHT - CASE_LEFT - .032, .157])
        ax.fill_between(years, 0, counts, color=S.palette('light_red'), alpha=.45)
        ax.plot(years, counts, color=CORAL, lw=2, marker='o', ms=3)
        ax.set_ylim(0, max(1, counts.max()) * 1.10)
        _time_axis(ax, years)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))
        ax.tick_params(labelsize=POINTS['small_tick'])
    examples = [
        ('World Health Organization', 'World Health Organization', 'policy.2982146',
         'Managing cardiovascular risk in primary care'),
        ('National Institute for Health and Care Excellence', 'NICE', 'policy.1376063',
         'When to start treatment for high blood pressure'),
    ]
    notes = []
    for i, (publisher, label, rid, wording) in enumerate(examples):
        case = linked_example(e, 'policy_documents', rid, wording)
        if case and records.at[rid, 'publisher'] == publisher:
            top = .351 - i * .117
            _rule(fig, CASE_LEFT, RIGHT, top + .014, RULE)
            _text(fig, CASE_LEFT, top, f'{label}   ·   {case[1]}', 'metadata', MUTED)
            _text(fig, CASE_LEFT, top - .038, case[0], 'body', INK, 'semibold')
            notes.append(case[2])
    return fig, notes


FIGURES = {
    '01_publications': growth_curves,
    '02_countries_and_research_fields': scientific_reach,
    '03_clinical_trials': trials,
    '04_partners': footprint,
    '05_policy_organisations': policy,
    '06_patents': patents,
}


def _publication_points(e):
    trend = e['trend']
    total = int(trend.cumulative_papers.iloc[-1])
    end, start = ANALYSIS_END_DATE, ANALYSIS_START_DATE
    step, milestones = _publication_milestones(e['cumulative_by_day'], total)
    details = []
    since = start
    for count, date in milestones.items():
        elapsed = _elapsed_label((date - since).days).replace(' years ', ' years and ')
        if not details:
            details.append(f'The first {step:,} papers took {elapsed}, from {start:%B %Y} to {date:%B %Y}.')
        elif count == 4 * step:
            doubled_in = _elapsed_label((date - milestones[count // 2]).days)
            details.append(f'The total reached {count:,} in {date:%B %Y}, {doubled_in} after reaching {count // 2:,}.')
        else:
            details.append(f'The next {step:,} took {elapsed}, bringing the total to {count:,} in {date:%B %Y}.')
        since = date
    for year, count in trend.annual_papers.loc[FIRST_FULL_YEAR:LAST_FULL_YEAR].iloc[::-1].items():
        if len(details) == 4:
            break
        details.append(f'Researchers published {count:,} UK Biobank papers in {year}.')
    details.extend(['Each publication enters the curve once.',
                    'The curve accumulates papers from the start of the selected window.',
                    'Papers enter the count according to their indexed publication dates.',
                    'The daily average includes every calendar day in the observed period.'])
    year_start = max(start, pd.Timestamp(end.year, 1, 1))
    rate = trend.annual_papers.iloc[-1] / ((end - year_start).days + 1)
    daily_rate = f'about {rate:,.0f}' if rate >= 1 else f'{rate:.2f}'
    return [f'By {end.day} {end:%B %Y}, researchers had published {total:,} papers using UK Biobank in the study period.',
            *details[:4],
            f'From {year_start.day} {year_start:%B} to {end.day} {end:%B %Y}, researchers published {daily_rate} UK Biobank papers a day.']


def _reach_points(e):
    countries = e['country_papers']
    fields = e['field_citations'].nlargest(3, 'fractional_citations')
    ranked = list(fields.itertuples())
    leader = (f'{ranked[0].for_name} accounted for the largest share of citations, with about {ranked[0].fractional_citations:,.0f}.'
              if ranked else 'The figure ranks fields by the citations allocated to them.')
    others = ' and '.join(f'{r.for_name.lower()} ({r.fractional_citations:,.0f})' for r in ranked[1:])
    return [f'Authors listed affiliations in {e["countries"]:,} countries.',
            f'China appeared on {countries.get("CHN", 0):,} papers, the US on {countries.get("USA", 0):,} '
            f'and the UK on {countries.get("GBR", 0):,}. International papers can count for several countries.',
            f'The papers spanned {e["fields"]:,} research fields.',
            leader, f'The next largest citation totals were in {others}.' if others else 'Citation counts were measured at extraction.',
            'Each paper’s citations were divided equally across its fields. A paper in two fields contributed half to each.']


def _trial_points(e):
    records = e['records']['clinical_trials']
    types = records.study_type.value_counts()
    years = records.event_year.value_counts()
    end = ANALYSIS_END_DATE
    year_start = max(ANALYSIS_START_DATE, pd.Timestamp(end.year, 1, 1))
    last = max(end.year - 1, ANALYSIS_START_DATE.year)
    first = min(last, max(2018, ANALYSIS_START_DATE.year))
    cases = [
        ('NCT06934681', 'One interventional trial studied exercise before weight-loss surgery.',
         'Interventional studies test an intervention.'),
        ('NCT04440800', 'One observational study asked whether wearable activity trackers could help detect side effects during cancer treatment.',
         'Trial registries can add references after a study has started.'),
    ]
    return [f'Registry records for {len(records):,} trials cited {e["links"]["clinical_trials"].paper_id.nunique():,} distinct UK Biobank papers.',
            f'The records included {types.get("Interventional", 0):,} interventional and {types.get("Observational", 0):,} observational studies.',
            (f'Among the linked trials, {years.get(first, 0):,} started in {first} and {years.get(last, 0):,} in {last}.'
             if first < last else 'The bars group trials by their registered start year.'),
            f'From {year_start.day} {year_start:%B} to {end.day} {end:%B %Y}, {years.get(end.year, 0):,} linked trials started.',
            *[description if rid in records.index else fallback for rid, description, fallback in cases]]


def _partner_points(e):
    sectors = e['sectors']
    overall = sectors.loc['Any listed sector']
    details = []
    for sector, subject in [('Healthcare', 'Healthcare organisations'), ('Government', 'Government organisations'),
                            ('Nonprofit', 'Nonprofits'), ('Company', 'Companies')]:
        row = sectors.loc[sector]
        details.append(f'{subject} appeared alongside education on {row.papers:,.0f} papers '
                       f'({row.share_of_all_papers_pct:.1f}% of all papers).')
    return [f'Education organisations appeared alongside another listed sector on {overall.papers:,.0f} papers '
            f'({overall.share_of_all_papers_pct:.1f}% of all papers).', *details,
            'A paper with both healthcare and government partners counts in both sector bars and once in the overall total.']


def _policy_points(e):
    records = e['records']['policy_documents']
    counts = records.publisher.value_counts()
    nber = 'National Bureau of Economic Research'
    oecd = 'Organisation For Economic Co-Operation and Development'
    who = 'World Health Organization'
    nice = 'National Institute for Health and Care Excellence'
    notes = [f'{len(records):,} policy documents cited {e["links"]["policy_documents"].paper_id.nunique():,} distinct UK Biobank papers.',
             f'The documents included {len(counts):,} identifiable publishers. Only complete calendar years within the study window are included.',
             f'The US Centers for Disease Control and Prevention published {counts.get("Centers for Disease Control and Prevention", 0):,} documents.',
             f'The World Health Organization published {counts.get(who, 0):,} documents.',
             f'The US National Bureau of Economic Research published {counts.get(nber, 0):,}, '
             f'the OECD {counts.get(oecd, 0):,} and the Scottish Government {counts.get("Scottish Government", 0):,}.',
             f'NICE published {counts.get(nice, 0):,} documents.']
    if FIRST_FULL_YEAR <= LAST_FULL_YEAR:
        notes[0] = f'Across {FIRST_FULL_YEAR}–{LAST_FULL_YEAR}, ' + notes[0]
    for i, rid, publisher, topic in [(3, 'policy.2982146', who, 'managing cardiovascular risk in primary care'),
                                     (5, 'policy.1376063', nice, 'when to start treatment for high blood pressure')]:
        if rid in records.index and records.at[rid, 'publisher'] == publisher:
            notes[i] = notes[i][:-1] + f', including guidance on {topic}.'
    return notes


def _patent_points(e):
    records = e['records']['patents']
    years = records.event_year.value_counts().sort_index()
    end = ANALYSIS_END_DATE
    prior = years.loc[:end.year - 1]
    history = 'The bars group citing patent documents by publication year.'
    if len(prior) >= 2:
        history = f'The annual count went from {prior.iloc[0]:,} in {prior.index[0]} to {prior.iloc[-1]:,} in {prior.index[-1]}.'
    cases = []
    for case in e['patent_examples']:
        patent, paper = case['patent_label'], case['paper_label']
        cases.append(f'A {case["patent_year"]} patent on {patent[:1].lower() + patent[1:]} cited a '
                     f'{case["paper_year"]} study on {paper[:1].lower() + paper[1:]}.')
    cases.extend(['Each document is counted once, even when it cites several UK Biobank papers.',
                  'A paper cited by several patent documents counts once in the paper total.',
                  'Publication years refer to the patent documents as indexed in Dimensions.'])
    return [f'By {end.day} {end:%B %Y}, {len(records):,} distinct patent documents in the study window had cited '
            f'{e["links"]["patents"].paper_id.nunique():,} UK Biobank papers.', history,
            f'{years.get(end.year, 0):,} were published in the observed part of {end.year}, through {end.day} {end:%B}.',
            *cases[:3]]


SLACK_POINTS = {
    '01_publications': _publication_points,
    '02_countries_and_research_fields': _reach_points,
    '03_clinical_trials': _trial_points,
    '04_partners': _partner_points,
    '05_policy_organisations': _policy_points,
    '06_patents': _patent_points,
}


def _save_graphic(fig, stem, directory=OUT):
    """Save a single geometry to vector PDF/SVG and a 300 dpi PNG."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f'{stem}.{ext}' for ext in ('pdf','png','svg')]
    with TemporaryDirectory(dir=directory) as tmp, mpl.rc_context({
        'savefig.bbox': None, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'svg.hashsalt': 'ukb-conference', 'font.family': FONT,
    }):
        for path in paths:
            fig.savefig(Path(tmp) / path.name, dpi=300, facecolor=fig.get_facecolor(),
                        transparent=False, bbox_inches=None)
        for path in paths:
            (Path(tmp) / path.name).replace(path)
    return paths


def render(stem, evidence):
    """Return the three exported paths and the case citations for one figure."""
    with mpl.rc_context({'font.family': FONT}):
        figure, citations = FIGURES[stem](evidence)
        try:
            paths = _save_graphic(figure, stem)
        finally:
            plt.close(figure)
    return paths, citations


def publish(stem, evidence, exports, *, preview=True, slack_intro=None):
    """Show the figure, its paste-ready Slack copy, then its source citations."""
    paths, citations = render(stem, evidence)
    exports[stem] = paths
    if preview:
        from IPython.display import Image as NotebookImage, display

        png = next(path for path in paths if path.suffix == '.png')
        display(NotebookImage(filename=str(png), width=900))
        if slack_intro:
            markdown = slack_intro + '\n\n' + '\n'.join(f'- {point}' for point in SLACK_POINTS[stem](evidence))
            display({'text/markdown': markdown, 'text/plain': markdown}, raw=True)
    else:
        print(paths[0])
    for citation in citations:
        print(citation)


def _save_overview(exports, path):
    """Show all six figures in two rows in conference order."""
    width, height, gap = 1280, 720, 16
    cols = 3
    rows = (len(FIGURES) + cols - 1) // cols
    size = (cols * width + (cols - 1) * gap, rows * height + (rows - 1) * gap)
    with Image.new('RGB', size, RULE) as overview:
        for index, stem in enumerate(FIGURES):
            png = next(file for file in exports[stem] if file.suffix == '.png')
            row, column = divmod(index, cols)
            with Image.open(png) as picture:
                picture.thumbnail((width, height), Image.Resampling.LANCZOS)
                overview.paste(picture, (column * (width + gap), row * (height + gap)))
        overview.save(path)


def bundle_graphics(exports):
    """Package the full-size figures and save the contact sheet and multi-page PDF."""
    import pymupdf

    missing = [stem for stem in FIGURES if stem not in exports]
    if missing:
        raise ValueError(f'Run the missing figure cells before packaging: {", ".join(missing)}')
    target = OUT / 'UK_Biobank_conference_graphics.zip'
    with TemporaryDirectory(dir=OUT) as tmp:
        archive = Path(tmp) / target.name
        preview = Path(tmp) / 'overview.png'
        _save_overview(exports, preview)
        review = Path(tmp) / 'UK_Biobank_conference_figures.pdf'
        with pymupdf.open() as combined:
            for stem in FIGURES:
                pdf = next(path for path in exports[stem] if path.suffix == '.pdf')
                with pymupdf.open(pdf) as source:
                    if len(source) != 1:
                        raise ValueError(f'{pdf.name} must contain a single conference figure.')
                    combined.insert_pdf(source)
            combined.save(review, garbage=3, deflate=True)
        with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as z:
            for stem in FIGURES:
                for path in exports[stem]:
                    z.write(path, arcname=path.name)
        preview_dir = OUT / 'preview'
        preview_dir.mkdir(exist_ok=True)
        preview.replace(preview_dir / preview.name)
        review.replace(preview_dir / review.name)
        archive.replace(target)
    return target


def export_all():
    """Build the full archive in a Python session configured for notebook 06."""
    evidence = read_evidence()
    exports = {}
    for stem in FIGURES:
        publish(stem, evidence, exports, preview=False)
    return bundle_graphics(exports)


_PORTFOLIO_ROWS = {
    'snapshot_citations': 'Scholarly citations',
    'datasets': 'Associated datasets',
    'clinical_trials': 'Citing trial records',
    'patents': 'Citing patent documents',
    'policy_documents': 'Citing policy documents',
    'snapshot_news_mentions': 'News mentions',
}


def _career_award_timeline(fig, career):
    """Accumulate papers once, with the additional evidence from statements stacked above grant records."""
    dates = pd.to_datetime(career.date, errors='raise')
    from_grants = career.career_evidence.isin(['Linked award only', 'Statement and linked award'])
    from_statements = career.career_evidence.eq('Paper statement only')
    if not (from_grants ^ from_statements).all() or dates.isna().any():
        raise ValueError('Every career-award paper must have a publication date and an evidence source.')
    daily = pd.DataFrame({'grant': from_grants.to_numpy(), 'statement': from_statements.to_numpy()}, index=dates)
    daily = daily.groupby(level=0).sum()
    days = daily.index.union(pd.DatetimeIndex([ANALYSIS_START_DATE, ANALYSIS_END_DATE]))
    curve = daily.reindex(days, fill_value=0).sort_index().cumsum()
    grants = curve.grant
    all_awards = grants + curve.statement

    _text(fig, LEFT, .680, 'Cumulative papers with career awards', 'section', INK, 'semibold')
    handles = [Patch(facecolor=color, label=label) for color, label in (
        (STEEL_BLUE, 'Grant records alone'), (CORAL, 'Grants and funding statements'))]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(LEFT, .624), ncols=2, frameon=False,
               borderaxespad=0, handlelength=1, handletextpad=.4, columnspacing=1, fontsize=POINTS['small_legend'])
    ax = fig.add_axes([LEFT + .045, .238, .397, .304])
    for lower, upper, color in [(grants * 0, grants, STEEL_BLUE), (grants, all_awards, CORAL)]:
        ax.fill_between(days, lower.to_numpy(), upper.to_numpy(), step='post', color=color, alpha=.25, lw=0)
        ax.step(days, upper, where='post', color=color, lw=2)
    for values, color in [(grants, STEEL_BLUE), (all_awards, CORAL)]:
        if color == STEEL_BLUE and grants.iloc[-1] == all_awards.iloc[-1]:
            continue
        count = int(values.iloc[-1])
        ax.plot(days[-1], count, 'o', color=color, ms=4, clip_on=False)
        ax.annotate(f'{count:,}', (days[-1], count), xytext=(5, 0), textcoords='offset points',
                    va='center', weight='semibold', fontsize=POINTS['annotation'], color=INK)
    ax.set(xlim=(ANALYSIS_START_DATE, max(ANALYSIS_END_DATE, ANALYSIS_START_DATE + pd.Timedelta(days=1))),
           ylim=(0, max(1, len(career)) * 1.1))
    ticks = _year_ticks(np.arange(ANALYSIS_START_DATE.year, ANALYSIS_END_DATE.year + 1))
    ax.set_xticks([max(ANALYSIS_START_DATE, pd.Timestamp(int(year), 1, 1)) for year in ticks], labels=ticks)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.tick_params(length=0, labelsize=POINTS['metadata'], colors=MUTED, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=RULE, lw=.8)
    ax.spines[:].set_visible(False)


def _funder_graphic(code, included, career, outcomes):
    extra = int(career.career_evidence.eq('Paper statement only').sum())
    fig = _canvas(FUNDERS[code][0], f'{len(career):,} papers with documented career support',
                  f'Grant records identified {len(career) - extra:,} papers with student, training or career awards. '
                  f'Authors’ funding statements added {extra:,}.')
    _career_award_timeline(fig, career)

    left = .565
    _text(fig, left, .680, f'Reach of all {len(included):,} UK-affiliated papers', 'compact_section', INK, 'semibold')
    _text(fig, left, .619, 'Dots mark active years. Coral marks the busiest.', 'annotation', MUTED)
    years_by_type = portfolio_activity_years(included)
    rows = ['clinical_trials', 'patents', 'policy_documents', 'datasets']
    ax = fig.add_axes([left, .238, RIGHT - left, .320])
    years = np.arange(ANALYSIS_START_DATE.year, ANALYSIS_END_DATE.year + 1)
    ax.set(xlim=(years[0] - .35, years[-1] + .35), ylim=(3.95, -.72))
    for row, key in enumerate(rows):
        annual = years_by_type[key]
        count = int(outcomes.at[key, 'outcomes'])
        if annual.sum() != count:
            raise ValueError(f'{key} calendar and recorded total disagree.')
        ax.text(0, row - .26, _PORTFOLIO_ROWS[key], transform=ax.get_yaxis_transform(),
                fontsize=POINTS['body'], color=INK, va='baseline')
        ax.text(1, row - .26, f'{count:,}', transform=ax.get_yaxis_transform(),
                fontsize=POINTS['body'], color=INK, weight='bold', va='baseline', ha='right')
        ax.hlines(row + .12, years[0], years[-1], color=RULE, lw=.8, zorder=0)
        peak = annual.eq(annual.max())
        ax.scatter(annual.index, np.full(len(annual), row + .12), c=np.where(peak, CORAL, STEEL_BLUE),
                   s=np.where(peak, 64, 27), linewidths=0)
    ticks = _year_ticks(years)
    ax.set_xticks(ticks, labels=ticks)
    ax.set_yticks([])
    ax.tick_params(length=0, labelsize=POINTS['metadata'], colors=MUTED, pad=3)
    ax.spines[:].set_visible(False)
    citations = outcomes.at['snapshot_citations', 'outcomes']
    news = outcomes.at['snapshot_news_mentions', 'outcomes']
    snapshot = [f'{v:,.0f} {label}' for v, label in [(citations, 'scholarly citations'), (news, 'news mentions')]
                if pd.notna(v)]
    _text(fig, left, .161, '   ·   '.join(snapshot), 'annotation', INK, 'semibold')
    if FIRST_FULL_YEAR <= LAST_FULL_YEAR < ANALYSIS_END_DATE.year:
        _text(fig, left, .118, f'Policy and dataset records through {LAST_FULL_YEAR}.', 'small_legend', MUTED)
    return fig


def publish_funder(code, papers, uk_total, *, preview=True):
    """Export one review CSV and its matching infographic, independently of the conference archive."""
    stem = FUNDERS[code][0].lower().replace(' ', '_')
    table_dir = P.TABLE_DATA_ANALYSIS / '06_bespoke_analysis' / 'funders'
    table_dir.mkdir(parents=True, exist_ok=True)
    csv = table_dir / f'{stem}.csv'
    included = papers.loc[papers.funder_match.ne(TEXT_REVIEW)]
    career = included.loc[included.career_evidence.ne(NO_AWARD)]
    all_outcomes = portfolio_outcomes(included)
    with TemporaryDirectory(dir=table_dir) as tmp, mpl.rc_context({'font.family': FONT}):
        staged = Path(tmp) / csv.name
        papers.to_csv(staged, index=False, encoding='utf-8-sig')
        fig = _funder_graphic(code, included, career, all_outcomes)
        try:
            paths = _save_graphic(fig, stem, OUT / 'funders')
        finally:
            plt.close(fig)
        staged.replace(csv)
    if preview:
        from IPython.display import HTML, Image as NotebookImage, display

        print(f'{len(papers):,} CSV rows, including {papers.funder_match.eq(TEXT_REVIEW).sum():,} '
              'additional text mentions for review.')
        for path in [csv, *paths]:
            print(path.relative_to(P.OUTPUT))
        detail = pd.concat({'All papers': all_outcomes, 'Career-award papers': portfolio_outcomes(career)}, axis=1)
        detail = detail.loc[list(_PORTFOLIO_ROWS)].rename(
            index=_PORTFOLIO_ROWS,
            columns={'outcomes': 'Total', 'papers_with_evidence': 'Contributing papers'},
        )
        award_counts = career[[STUDENT, EARLY, DEVELOPMENT]].sum().rename(
            index={STUDENT: 'Studentships and research training', EARLY: 'Postdoctoral and early career',
                   DEVELOPMENT: 'Career development and establishment'},
        )
        display(HTML(f'<details><summary>Supporting counts · {uk_total:,} UK-affiliated papers screened</summary>'
                     + detail.to_html(na_rep='—') + award_counts.to_frame('Papers (groups overlap)').to_html()
                     + '</details>'))
        display(NotebookImage(filename=str(paths[1]), width=900))
    return csv, *paths
