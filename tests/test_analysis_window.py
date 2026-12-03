import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils.shared_analysis_window import filter_analysis_window
from utils.shared_window_settings import configured_window


class AnalysisWindowTests(unittest.TestCase):
    def test_conference_default_and_explicit_cutoff(self):
        settings = {"start_date": "2013-01-01", "end_date": "2025-12-31",
                    "notebooks": {"06_bespoke_analysis": {"end_date": "2026-12-01"}}}
        with patch("utils.shared_window_settings._WINDOW", settings), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(configured_window("01_growth")[1], pd.Timestamp("2025-12-31"))
            self.assertEqual(configured_window("06_bespoke_analysis")[1], pd.Timestamp("2026-12-01"))
            os.environ["UKB_ANALYSIS_END_DATE"] = "2024-12-31"
            self.assertEqual(configured_window("06_bespoke_analysis")[1], pd.Timestamp("2024-12-31"))

    def test_partial_window_and_scoped_outputs_in_a_new_kernel(self):
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=str(root / "src"),
                   UKB_ANALYSIS_START_DATE="2013-01-01", UKB_ANALYSIS_END_DATE="2026-12-01")
        code = """
import pandas as pd
from utils.shared_analysis_window import filter_analysis_window
from utils import shared_paths as paths
from utils.shared_style import load_style
data = pd.DataFrame({'year': [2026]*6 + [2025], 'date': [
    '2026-12-01', '2026-12-02', None, '2026', '2026-12', '2026-11', None]})
assert list(filter_analysis_window(data).index) == [0, 5, 6]
assert paths.OUTPUT.name == '2013-01-01_through_2026-12-01'
assert paths.TABLE_NON_ACADEMIC.is_relative_to(paths.OUTPUT)
assert str(load_style('01_growth')['savedir']).startswith(str(paths.OUTPUT) + '/')
"""
        subprocess.run([sys.executable, "-c", code], env=env, cwd=root, check=True)

    def test_inclusive_first_and_final_days_and_outside_records(self):
        frame = pd.DataFrame({
            "id": ["too_early", "first_day", "last_day", "new_year", "later"],
            "date": ["2012-12-31T23:59:59.999Z", "2013-01-01",
                     "2025-12-31T23:59:59.999Z", "2026-01-01", "2027-02-01"],
        })
        result = filter_analysis_window(frame)
        self.assertEqual(result["id"].tolist(), ["first_day", "last_day"])
        self.assertEqual(result.attrs["analysis_start_date"], "2013-01-01")
        self.assertEqual(result.attrs["analysis_end_date"], "2025-12-31")
        self.assertEqual(len(frame), 5)

    def test_lower_boundary_year_fallback_and_conflicting_dates(self):
        frame = pd.DataFrame({
            "id": ["year_only", "date_only", "early_date", "early_year", "too_early"],
            "year": [2013, None, 2013, 2012, 2012],
            "date": [None, "2013-01-01", "2012-12-31", "2013-01-01", None],
        })
        self.assertEqual(filter_analysis_window(frame)["id"].tolist(), ["year_only", "date_only"])

    def test_year_fallback_and_conflicting_dates(self):
        frame = pd.DataFrame({
            "id": ["year_only", "date_only", "future_date", "future_year", "unknown", "bad_year"],
            "year": [2025, None, 2025, 2026, None, 2025.5],
            "date": [None, "2025-12-31", "2026-01-01", "2025-01-01", "bad", None],
        })
        self.assertEqual(filter_analysis_window(frame)["id"].tolist(), ["year_only", "date_only"])

    def test_explicit_event_columns(self):
        frame = pd.DataFrame({"start_year": [2012, 2013, 2025, 2026, 2027, None]})
        self.assertEqual(filter_analysis_window(frame, year_col="start_year").index.tolist(), [1, 2])
        dates = pd.DataFrame({"start_date": ["2012-12-31", "2013-01-01", "2025-12-31", "2026-01-01", None]})
        self.assertEqual(filter_analysis_window(dates, year_col=None, date_col="start_date").index.tolist(), [1, 2])

    def test_missing_time_columns_raise(self):
        with self.assertRaisesRegex(ValueError, "Cannot enforce"):
            filter_analysis_window(pd.DataFrame({"id": ["x"]}))


if __name__ == "__main__":
    unittest.main()
