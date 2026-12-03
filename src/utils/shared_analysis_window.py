"""Configured inclusive analysis window, independent of the data snapshot date.

Raw source files and citation/attention snapshot totals are not rewritten. Apply this
filter before deriving metrics, fitting models, or selecting displayed records.
"""

from __future__ import annotations

from datetime import date
import os
from pathlib import Path

import pandas as pd
import yaml


def _configured_date(settings, key):
    value = str(os.environ.get("UKB_ANALYSIS_" + key.upper(), settings[key]))
    try:
        parsed = date.fromisoformat(value)
        if parsed.isoformat() != value:
            raise ValueError(value)
    except ValueError:
        raise ValueError(f"Invalid analysis {key} {value!r}, expected YYYY-MM-DD") from None
    return pd.Timestamp(parsed)


_SETTINGS = Path(__file__).resolve().parents[2] / "universal_settings.yml"
_window = yaml.safe_load(_SETTINGS.read_text())["analysis_window"]
ANALYSIS_START_DATE = _configured_date(_window, "start_date")
ANALYSIS_END_DATE = _configured_date(_window, "end_date")
if ANALYSIS_START_DATE > ANALYSIS_END_DATE:
    raise ValueError("Analysis start_date is later than end_date")
ANALYSIS_START_YEAR = ANALYSIS_START_DATE.year
ANALYSIS_END_YEAR = ANALYSIS_END_DATE.year
WINDOW_NAME = f"{ANALYSIS_START_DATE.date()}_through_{ANALYSIS_END_DATE.date()}"
WINDOW_LABEL = f"{ANALYSIS_START_DATE.date()} to {ANALYSIS_END_DATE.date()}"
FIRST_FULL_YEAR = ANALYSIS_START_YEAR + int(ANALYSIS_START_DATE.dayofyear != 1)
LAST_FULL_YEAR = ANALYSIS_END_YEAR - int(ANALYSIS_END_DATE.strftime("%m-%d") != "12-31")
_START_INCLUSIVE = ANALYSIS_START_DATE.tz_localize("UTC")
_END_EXCLUSIVE = (ANALYSIS_END_DATE + pd.Timedelta(days=1)).tz_localize("UTC")


def filter_analysis_window(
    frame: pd.DataFrame,
    *,
    year_col: str | None = "year",
    date_col: str | None = None,
) -> pd.DataFrame:
    """Copy rows dated within the inclusive configured window.

    When available, both year and date must satisfy the window. An out-of-window year
    cannot be rescued by an in-window date (or vice versa). Missing/unparseable dates
    may fall back to a valid fully covered calendar year. By default the
    date column is detected from ``date`` or ``publication_date``. Specify event
    columns explicitly for trials, patents, and other dated outcomes.
    """
    if date_col is None:
        date_col = next((name for name in ("date", "publication_date") if name in frame), None)
    has_year = year_col is not None and year_col in frame
    has_date = date_col is not None and date_col in frame
    if not has_year and not has_date:
        raise ValueError(
            f"Cannot enforce the analysis window ({WINDOW_NAME}): "
            "no publication/event year or date column is available."
        )

    known = pd.Series(False, index=frame.index)
    within = pd.Series(True, index=frame.index)
    if has_year:
        years = pd.to_numeric(frame[year_col], errors="coerce")
        valid = years.notna() & years.between(1, 9999) & years.mod(1).eq(0)
        known |= valid
        within &= ~valid | years.between(ANALYSIS_START_YEAR, ANALYSIS_END_YEAR)
    exact_date = pd.Series(False, index=frame.index)
    if has_date:
        raw = frame[date_col].astype("string").str.strip()
        dates = pd.to_datetime(raw, errors="coerce", format="mixed", utc=True)
        valid = dates.notna()
        exact_date = valid
        known |= valid
        within &= ~valid | (dates.ge(_START_INCLUSIVE) & dates.lt(_END_EXCLUSIVE))
        # A partial ISO date represents an interval. Require its last day to
        # qualify too, so a month/year string cannot imply a fabricated day.
        for pattern, boundary in ((r"\d{4}", pd.offsets.YearEnd(0)),
                                  (r"\d{4}-\d{2}", pd.offsets.MonthEnd(0))):
            coarse = raw.str.fullmatch(pattern, na=False) & valid
            if coarse.any():
                within.loc[coarse] &= (dates.loc[coarse] + boundary).lt(_END_EXCLUSIVE)
    if has_year:
        within &= exact_date | years.between(FIRST_FULL_YEAR, LAST_FULL_YEAR)

    result = frame.loc[(known & within).fillna(False)].copy()
    result.attrs["analysis_start_date"] = ANALYSIS_START_DATE.date().isoformat()
    result.attrs["analysis_end_date"] = ANALYSIS_END_DATE.date().isoformat()
    return result
