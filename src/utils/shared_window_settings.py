"""Resolve inclusive window dates for manuscript and conference notebooks."""

from datetime import date
import os
from pathlib import Path

import pandas as pd
import yaml


_SETTINGS = Path(__file__).resolve().parents[2] / "universal_settings.yml"
_WINDOW = yaml.safe_load(_SETTINGS.read_text())["analysis_window"]


def _configured_date(settings, key):
    value = str(os.environ.get("UKB_ANALYSIS_" + key.upper(), settings[key]))
    try:
        parsed = date.fromisoformat(value)
        if parsed.isoformat() != value:
            raise ValueError(value)
    except ValueError:
        raise ValueError(f"Invalid analysis {key} {value!r}, expected YYYY-MM-DD") from None
    return pd.Timestamp(parsed)


def configured_window(notebook=None):
    settings = _WINDOW | _WINDOW.get("notebooks", {}).get(notebook, {})
    start = _configured_date(settings, "start_date")
    end = _configured_date(settings, "end_date")
    if start > end:
        raise ValueError("Analysis start_date is later than end_date")
    return start, end


def window_name(start, end):
    return f"{start.date()}_through_{end.date()}"
