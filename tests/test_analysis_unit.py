"""Analyses count paper-level works by default (D60); preprint-only works are their own unit."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from utils import shared_showcase as S  # noqa: E402
from utils import data_analysis_03_academic_impact_analysis as AI  # noqa: E402
from utils import data_analysis_04_non_academic_panels as panels  # noqa: E402


def corpus() -> pd.DataFrame:
    """A preprint (pub.1) and its paper (pub.2) as one work; a lone paper (pub.3); a
    preprint-only work (pub.4); a version-link record (pub.5) that joins pub.3's work.
    The patent P1 is linked only to the preprint, with its date on the preprint's row."""
    return pd.DataFrame({
        "id": ["pub.1", "pub.2", "pub.3", "pub.4", "pub.5"],
        "year": [2025, 2026, 2020, 2022, 2019],
        "date": ["2025-05-01", "2026-02-01", "2020-01-01", "2022-01-01", "2019-06-01"],
        "times_cited": [3, 10, 7, 1, 2],
        "patents__linked_ids": ['["P1"]', '["P2"]', "", "", ""],
        "patents__n_links": [1, 1, 0, 0, 0],
        "patents__n_records": [1, 1, 0, 0, 0],
        "patents__id": ['["P1"]', '["P2"]', "", "", ""],
        "patents__publication_date": ['["2024-01-01"]', '["2025-01-01"]', "", "", ""],
        "source__showcase": [False, True, True, False, False],
        "source__search_llm": [True, False, True, True, False],
        "work__id": ["pub.2", "pub.2", "pub.3", "pub.4", "pub.3"],
        "work__is_canonical": [False, True, True, True, False],
        "work__version_role": ["preprint", "published", "published", "preprint", "preprint"],
        "work__first_version_date": ["", "2025-05-01", "2019-06-01", "2022-01-01", ""],
        "work__times_cited_union": [None, 12, None, 1, None],
        "work__patents__linked_ids": ["", '["P1","P2"]', "", "", ""],
        # stage 12 (D61): both papers are publications
        "pub__exclusion": ["", "", "", "preprint_only", ""],
        "pub__is_publication": [False, True, True, False, False],
    })


class UnitChoiceTests(unittest.TestCase):
    def test_default_is_papers_and_the_environment_overrides(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(S.analysis_unit(), "papers")
        with patch.dict(os.environ, {"UKB_ANALYSIS_UNIT": "records"}):
            self.assertEqual(S.analysis_unit(), "records")
            self.assertEqual(S.analysis_unit("works"), "works")
        with self.assertRaises(ValueError):
            S.analysis_unit("articles")


class ApplyUnitTests(unittest.TestCase):
    def test_papers_drop_preprint_only_works_and_preprints_keep_only_them(self):
        self.assertEqual(S.apply_unit(corpus(), "papers")["id"].tolist(), ["pub.2", "pub.3"])
        self.assertEqual(S.apply_unit(corpus(), "preprints")["id"].tolist(), ["pub.4"])
        self.assertEqual(S.unit_base("papers_first_version"), "papers")

    def test_works_keeps_canonical_rows_with_every_versions_links(self):
        out = S.apply_unit(corpus(), "works").set_index("id")
        self.assertEqual(list(out.index), ["pub.2", "pub.3", "pub.4"])
        self.assertEqual(json.loads(out.at["pub.2", "patents__linked_ids"]), ["P1", "P2"])
        self.assertEqual(out.at["pub.2", "patents__n_links"], 2)
        # the date of P1 lives on the preprint's row and travels with it
        self.assertEqual(json.loads(out.at["pub.2", "patents__id"]), ["P1", "P2"])
        self.assertEqual(json.loads(out.at["pub.2", "patents__publication_date"]), ["2024-01-01", "2025-01-01"])
        self.assertEqual(out.at["pub.2", "times_cited"], 12)        # the work's distinct citers
        self.assertEqual(out.at["pub.3", "times_cited"], 7)         # no union pulled: its own

    def test_parsed_blocks_stay_parsed(self):
        frame = corpus()
        for c in ("patents__linked_ids", "patents__id", "patents__publication_date"):
            frame[c] = frame[c].map(S.parse_listcol)
        out = S.apply_unit(frame, "works").set_index("id")
        self.assertEqual(out.at["pub.2", "patents__publication_date"], ["2024-01-01", "2025-01-01"])

    def test_records_are_what_a_source_route_found(self):
        out = S.apply_unit(corpus(), "records")
        self.assertEqual(out["id"].tolist(), ["pub.1", "pub.2", "pub.3", "pub.4"])
        legacy = corpus().drop(columns=["source__showcase", "source__search_llm"])
        self.assertEqual(len(S.apply_unit(legacy, "records")), 5)

    def test_first_version_redates_the_paper(self):
        out = S.apply_unit(corpus(), "papers_first_version").set_index("id")
        self.assertEqual(out.at["pub.2", "date"], "2025-05-01")
        self.assertEqual(out.at["pub.2", "year"], 2025)

    def test_papers_are_publications_only(self):
        frame = corpus()
        frame.loc[frame["id"].eq("pub.3"), ["pub__exclusion", "pub__is_publication"]] = ["retracted", False]
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(S.apply_unit(frame, "papers")["id"].tolist(), ["pub.2"])
            self.assertEqual(S.apply_unit(frame, "works")["id"].tolist(), ["pub.2", "pub.4"])
            self.assertEqual(S.apply_unit(frame, "preprints")["id"].tolist(), ["pub.4"])
            self.assertTrue(S.apply_unit(frame, "papers").attrs["publication_filter"])
            self.assertEqual(S.unit_base("papers"), "papers")
        with patch.dict(os.environ, {"UKB_PUBLICATION_FILTER": "off"}):
            # the sensitivity: the D60 definition, its own count files
            self.assertEqual(S.apply_unit(frame, "papers")["id"].tolist(), ["pub.2", "pub.3"])
            self.assertEqual(S.unit_base("papers"), "papers_unfiltered")
            self.assertEqual(S.unit_base("preprints"), "preprints")

    def test_a_corpus_without_pub_columns_cannot_be_read_as_papers(self):
        legacy = corpus().drop(columns=["pub__exclusion", "pub__is_publication"])
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(KeyError) as caught:
                S.apply_unit(legacy, "papers")
            self.assertIn("stage 12", str(caught.exception))
            self.assertEqual(S.apply_unit(legacy, "preprints")["id"].tolist(), ["pub.4"])
        with patch.dict(os.environ, {"UKB_PUBLICATION_FILTER": "off"}):
            self.assertEqual(S.apply_unit(legacy, "papers")["id"].tolist(), ["pub.2", "pub.3"])

    def test_a_corpus_without_work_columns_cannot_be_read_as_works(self):
        legacy = corpus()[[c for c in corpus() if not c.startswith("work__")]]
        with self.assertRaises(KeyError) as caught:
            S.apply_unit(legacy, "works")
        self.assertIn("UKB_ANALYSIS_UNIT=records", str(caught.exception))


class LoaderTests(unittest.TestCase):
    def test_load_showcase_reads_the_unit_columns_it_needs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.parquet"
            corpus().to_parquet(path, index=False)
            out = S.load_showcase(columns=["id", "times_cited", "patents__linked_ids"],
                                  path=path, unit="works")
            self.assertEqual(S.unit_ids("papers", path), {"pub.2", "pub.3"})
            self.assertEqual(S.unit_ids("preprints", path), {"pub.4"})
            self.assertIsNone(S.unit_ids("records", path))
            raw = S.load_showcase(columns=["id"], path=path)
            with patch.object(S.P, "SHOWCASE_PLUS", path):
                mapping = S.work_id_map(path)
        self.assertEqual(out["id"].tolist(), ["pub.2", "pub.3", "pub.4"])
        self.assertEqual(len(raw), 5)                                   # no unit: every row
        self.assertEqual(mapping["pub.5"], "pub.3")

    def test_works_carry_the_union_unless_own_citations_are_asked_for(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.parquet"
            corpus().to_parquet(path, index=False)
            with patch.dict(os.environ, {}, clear=True):          # corpus reads: union (D60)
                union = S.load_showcase(columns=["id", "times_cited"], path=path, unit="works")
            with patch.dict(os.environ, {"UKB_CITATIONS": "own"}):
                own = S.load_showcase(columns=["id", "times_cited"], path=path, unit="works")
        self.assertEqual(dict(zip(union["id"], union["times_cited"])), {"pub.2": 12, "pub.3": 7, "pub.4": 1})
        self.assertEqual(dict(zip(own["id"], own["times_cited"])), {"pub.2": 10, "pub.3": 7, "pub.4": 1})

    def test_an_artefact_citing_a_preprint_counts_for_its_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.parquet"
            corpus().to_parquet(path, index=False)
            pat = pd.DataFrame({"id": ["P1"], "publication_ids": [["pub.1", "pub.2", "pub.9"]]})
            with patch.object(S.P, "SHOWCASE_PLUS", path), patch.dict(os.environ, {}, clear=True):
                works = panels.to_works(pat)
                counted = panels.unit_ids(path=path)
            with patch.dict(os.environ, {"UKB_ANALYSIS_UNIT": "records"}):
                records = panels.to_works(pat)
        self.assertEqual(works.at[0, "publication_ids"], ["pub.2", "pub.9"])
        self.assertEqual(records.at[0, "publication_ids"], ["pub.1", "pub.2", "pub.9"])
        self.assertEqual(counted, {"pub.2", "pub.3"})                  # papers: pub.4 is preprint-only


class AcademicArmTests(unittest.TestCase):
    def test_unit_files_have_their_own_prefix_so_no_glob_doubles_the_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name in ("counts.for.ukbb.parquet", "counts_works.for.ukbb.parquet",
                         "counts_papers.for.ukbb.parquet", "counts_preprints.for.ukbb.parquet",
                         "counts_papers_unfiltered.for.ukbb.parquet",
                         "counts_papers_own.for.ukbb.parquet",
                         "counts_preprints_own.for.ukbb.parquet",
                         "counts_papers_unfiltered_own.for.ukbb.parquet",
                         "counts.for.background.parquet"):
                (d / name).write_bytes(b"")
            with patch.dict(os.environ, {"UKB_ANALYSIS_UNIT": "records"}):
                self.assertEqual([p.name for p in AI.arm_files(d, "for", "ukbb")], ["counts.for.ukbb.parquet"])
            with patch.dict(os.environ, {"UKB_ANALYSIS_UNIT": "preprints"}, clear=True):
                self.assertEqual([p.name for p in AI.arm_files(d, "for", "ukbb")], ["counts_preprints_own.for.ukbb.parquet"])
            with patch.dict(os.environ, {}, clear=True):          # own citations by default (A4)
                self.assertEqual([p.name for p in AI.arm_files(d, "for", "ukbb")], ["counts_papers_own.for.ukbb.parquet"])
                self.assertEqual([p.name for p in AI.arm_files(d, "for", "background")],
                                 ["counts.for.background.parquet"])
            with patch.dict(os.environ, {"UKB_CITATIONS": "union"}, clear=True):
                self.assertEqual([p.name for p in AI.arm_files(d, "for", "ukbb")], ["counts_papers.for.ukbb.parquet"])
                self.assertEqual([p.name for p in AI.arm_files(d, "for", "background")],
                                 ["counts.for.background.parquet"])
            with patch.dict(os.environ, {"UKB_PUBLICATION_FILTER": "off"}, clear=True):
                self.assertEqual([p.name for p in AI.arm_files(d, "for", "ukbb")],
                                 ["counts_papers_unfiltered_own.for.ukbb.parquet"])

    def test_works_records_are_canonical_and_carry_the_work_union(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "ukbb_papers_ids.txt").write_text("pub.2\npub.3\n")
            pd.DataFrame({"id": ["pub.2", "pub.3"], "times_cited_union": [12, None]}) \
                .to_csv(d / "work_times_cited.csv", index=False)
            pd.DataFrame({"corpus_id": ["pub.3"], "live_id": ["pub.33"], "route": ["doi"]}) \
                .to_csv(d / "id_remap.csv", index=False)
            records = [{"id": "pub.1", "times_cited": 3}, {"id": "pub.2", "times_cited": 10},
                       {"id": "pub.33", "times_cited": 7}]
            with patch.dict(os.environ, {"UKB_CITATIONS": "union"}, clear=True):
                out = AI.unit_records(d, records)
            with patch.dict(os.environ, {}, clear=True):
                own = AI.unit_records(d, records)
            with patch.dict(os.environ, {"UKB_ANALYSIS_UNIT": "records"}):
                same = AI.unit_records(d, records)
        self.assertEqual(out, [{"id": "pub.2", "times_cited": 12}, {"id": "pub.33", "times_cited": 7}])
        self.assertEqual(own, [{"id": "pub.2", "times_cited": 10}, {"id": "pub.33", "times_cited": 7}])
        self.assertIs(same, records)

    def test_the_union_sensitivity_writes_beside_the_headline(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(AI.citation_basis(), "own")
            self.assertEqual(AI.variant_dir(Path("out/03_academic_impact")), Path("out/03_academic_impact"))
        with patch.dict(os.environ, {"UKB_CITATIONS": "union"}):
            self.assertEqual(AI.variant_dir(Path("out/03_academic_impact")),
                             Path("out/03_academic_impact_union_citations"))
        with patch.dict(os.environ, {"UKB_CITATIONS": "both"}):
            with self.assertRaises(ValueError):
                AI.citation_basis()


if __name__ == "__main__":
    unittest.main()
