"""Stage 12 decides per WORK which works are publications (D61) and changes nothing else."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from utils import data_creation_publication_filter as F  # noqa: E402
from utils import data_creation_publication_types as T  # noqa: E402
from utils import data_creation_version_linking as V  # noqa: E402

STAGE = ROOT / "src" / "data_creation" / "12_publication_filter" / "publication_filter.py"
SRC = json.dumps({"id": "jour.1", "title": "Journal"})


def row(rid, work, canonical, role, *, type="article", doc="RESEARCH_ARTICLE", doi=None,
        title="Grip strength and mortality", year=2021, source=SRC, issue=None, date=None):
    return {"id": rid, "type": type, "document_type": doc, "doi": doi, "pmid": None, "title": title,
            "issue": issue, "source_title": source, "year": year, "date": date, "work__id": work,
            "work__is_canonical": canonical, "work__version_role": role, "work__times_cited_union": None}


def corpus() -> pd.DataFrame:
    return pd.DataFrame([
        # a paper with its preprint and its meeting abstract: one publication
        row("pub.1", "pub.2", False, "preprint", type="preprint"),
        row("pub.2", "pub.2", True, "published"),
        row("pub.3", "pub.2", False, "conference_abstract", doc="CONFERENCE_ABSTRACT"),
        # a retracted paper takes its preprint with it
        row("pub.4", "pub.5", False, "preprint", type="preprint"),
        row("pub.5", "pub.5", True, "published", title="RETRACTED: Lithium and lifespan"),
        # its retract-and-replace replacement is its own work and stays
        row("pub.6", "pub.6", True, "published", title="Lithium and lifespan (reanalysis)"),
        # an abstract-only work, a correction notice, a preprint-only work
        row("pub.7", "pub.7", True, "conference_abstract", doc="CONFERENCE_ABSTRACT"),
        row("pub.8", "pub.8", True, "published", doc="CORRECTION_ERRATUM"),
        row("pub.9", "pub.9", True, "preprint", type="preprint"),
        # a withdrawn preprint does not retract its paper
        row("pub.10", "pub.11", False, "preprint", type="preprint", title="WITHDRAWN: Breast cancer ML"),
        row("pub.11", "pub.11", True, "published", title="Breast cancer ML"),
        # an ISMRM record (typed a conference paper) on its own
        row("pub.12", "pub.12", True, "published", type="proceeding", doc="CONFERENCE_PAPER", doi="10.58530/2022/0011"),
    ])


def decide(frame):
    classes = F.classify_records(frame, None)
    return pd.concat([classes, F.decide_works(frame, classes["pub__record_class"])], axis=1).set_index(frame["id"])


class WorkRuleTests(unittest.TestCase):
    def test_the_work_rule(self):
        out = decide(corpus())
        exclusion = out["pub__exclusion"].to_dict()
        self.assertEqual({k for k, v in out["pub__is_publication"].items() if v}, {"pub.2", "pub.6", "pub.11"})
        self.assertEqual(exclusion["pub.5"], T.RETRACTED)
        self.assertEqual(exclusion["pub.7"], T.ABSTRACT)
        self.assertEqual(exclusion["pub.8"], T.CORRECTION)
        self.assertEqual(exclusion["pub.9"], F.PREPRINT_ONLY)
        self.assertEqual(exclusion["pub.12"], T.ABSTRACT)
        self.assertEqual(exclusion["pub.3"], "")                 # non-canonical rows carry no decision
        self.assertEqual(out.at["pub.3", "pub__record_class"], T.ABSTRACT)

    def test_units(self):
        frame = corpus()
        out = decide(frame).reset_index(drop=True)
        units = F.units(frame, out)
        self.assertEqual(units["papers"], ["pub.2", "pub.6", "pub.11"])
        self.assertEqual(units["preprints"], ["pub.9"])
        self.assertEqual(sorted(units["works"]), ["pub.11", "pub.2", "pub.6", "pub.9"])
        self.assertEqual(len(units["papers_unfiltered"]), 7)

    def test_an_abstract_canonical_beside_a_research_version_is_inconsistent(self):
        frame = corpus()
        frame.loc[frame["id"].eq("pub.3"), "work__is_canonical"] = True
        frame.loc[frame["id"].eq("pub.2"), "work__is_canonical"] = False
        classes = F.classify_records(frame, None)["pub__record_class"]
        self.assertEqual(F.check_consistency(frame, classes), ["pub.2"])
        self.assertEqual(F.check_consistency(corpus(), F.classify_records(corpus(), None)["pub__record_class"]), [])


def refine(frame, overrides=None):
    records = F.follow_up_items(frame, F.classify_records(frame, None))
    records, unknown = F.apply_overrides(frame, records, overrides)
    out = pd.concat([records, F.decide_works(frame, records["pub__record_class"])], axis=1)
    return out.set_index(frame["id"]), unknown


OTHER = json.dumps({"id": "jour.2", "title": "Other Journal"})
PAPER = "The relationship between alcohol use and cognitive decline in UK Biobank"


class CorrespondenceTests(unittest.TestCase):
    """Review pairs 8, 19, 24, 35 (letters printed under the paper's title) and 13-15 (news)."""

    def frame(self):
        return pd.DataFrame([
            row("p.1", "p.1", True, "published", title=PAPER, date="2018-01-09"),
            # a letter under the same title, same journal, later, another work: correspondence
            row("p.2", "p.2", True, "published", doc="LETTER_TO_EDITOR", title=PAPER, date="2018-02-16"),
            # an untyped follow-up notice: correspondence too
            row("p.3", "p.3", True, "published", doc=None, title=PAPER, date="2019-05-01"),
            # same title in another journal: a different item, left alone
            row("p.4", "p.4", True, "published", doc="LETTER_TO_EDITOR", title=PAPER, source=OTHER, date="2018-03-01"),
            # a letter dated BEFORE the article: not a follow-up
            row("p.5", "p.5", True, "published", doc="LETTER_TO_EDITOR", title="Lp(a) and stroke", date="2017-01-01"),
            row("p.6", "p.6", True, "published", title="Lp(a) and stroke", date="2018-01-01"),
            # a Nature Genetics "Letter" with its own title is research
            row("p.7", "p.7", True, "published", doc="LETTER_TO_EDITOR", title="Genome-wide polygenic scores for common diseases"),
            # a reply by title
            row("p.8", "p.8", True, "published", doc="LETTER_TO_EDITOR", title="Reply to: Fatty liver and cardiac remodelling"),
            # a duplicate record in the SAME work is a version, not a follow-up
            row("p.9", "p.10", False, "other_version", doc=None, title="Grip strength in PSB", date="2020-02-01"),
            row("p.10", "p.10", True, "published", title="Grip strength in PSB", date="2020-01-01"),
            # a news column, only by override
            row("p.11", "p.11", True, "published", doc="OTHER_JOURNAL_CONTENT", title="In case you haven't heard"),
        ])

    def test_follow_ups_titles_and_overrides(self):
        overrides = pd.DataFrame({"id": ["p.11", "pub.gone"], "record_class": [T.NON_RESEARCH] * 2,
                                  "reason": ["news column"] * 2})
        out, unknown = refine(self.frame(), overrides)
        cls = out["pub__record_class"].to_dict()
        self.assertEqual(cls["p.2"], T.CORRESPONDENCE)
        self.assertIn("p.1", out.at["p.2", "pub__record_reason"])
        self.assertEqual(cls["p.3"], T.CORRESPONDENCE)
        for rid in ("p.1", "p.4", "p.5", "p.6", "p.7", "p.9", "p.10"):
            self.assertEqual(cls[rid], T.RESEARCH, rid)
        self.assertEqual(cls["p.8"], T.CORRESPONDENCE)
        self.assertEqual(cls["p.11"], T.NON_RESEARCH)
        self.assertEqual(out.at["p.11", "pub__record_reason"], "override: news column")
        self.assertEqual(unknown, ["pub.gone"])
        # correspondence is labelled but counted, each as its own work; news is out
        published = set(out.index[out["pub__is_publication"]])
        self.assertEqual(published, {"p.1", "p.2", "p.3", "p.4", "p.5", "p.6", "p.7", "p.8", "p.10"})
        self.assertEqual(out.at["p.2", "pub__exclusion"], "")
        self.assertEqual(out.at["p.11", "pub__exclusion"], T.NON_RESEARCH)

    def test_an_override_can_rescue_or_exclude_a_record(self):
        overrides = pd.DataFrame({"id": ["p.2", "p.7"], "record_class": [T.RESEARCH, T.NON_RESEARCH],
                                  "reason": ["a research letter", "news"]})
        out, _ = refine(self.frame(), overrides)
        self.assertEqual(out.at["p.2", "pub__record_class"], T.RESEARCH)
        self.assertFalse(out.at["p.7", "pub__is_publication"])

    def test_override_file_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(F.read_overrides(Path(tmp) / "none.csv"))
            path = Path(tmp) / "o.csv"
            pd.DataFrame({"id": ["a"], "record_class": ["news"], "reason": [""]}).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                F.read_overrides(path)
            pd.DataFrame({"id": ["a", "a"], "record_class": [T.RESEARCH] * 2, "reason": ["", ""]}).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                F.read_overrides(path)

    def test_a_notice_canonical_beside_research_is_reported(self):
        frame = pd.DataFrame([
            row("q.1", "q.1", True, "published", doc="CORRECTION_ERRATUM", title="Grip strength"),
            row("q.2", "q.1", False, "other_version", title="Grip strength"),
            row("q.3", "q.3", True, "published", doc="LETTER_TO_EDITOR", title="Reply: grip strength"),
            row("q.4", "q.3", False, "other_version", title="Grip strength"),
        ])
        classes = F.classify_records(frame, None)["pub__record_class"]
        self.assertEqual(F.mixed_works(frame, classes), ["q.1"])


class StageTests(unittest.TestCase):
    def run_stage(self, path, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            build = Path(tmp) / "build"
            result = subprocess.run([sys.executable, str(STAGE), "--corpus", str(path), "--build-dir", str(build),
                                     "--counts-dir", str(Path(tmp) / "counts"), "--no-retraction-watch",
                                     "--research-counts-dir", str(Path(tmp) / "research"),
                                     "--overrides", str(Path(tmp) / "no_overrides.csv"), *extra],
                                    capture_output=True, text=True)
            report = pd.read_csv(build / "publication_filter_report.csv") if (build / "publication_filter_report.csv").is_file() else None
            ids = (Path(tmp) / "counts" / "ukbb_papers_ids.txt")
            papers = ids.read_text().split() if ids.is_file() else None
        return result, report, papers

    def test_unit_counts_score_the_union_and_each_records_own_citations(self):
        from unittest.mock import patch
        from utils import data_analysis_03_academic_impact_dimensions_api as API

        def fake_counts(records, out, codes, category, year_min, year_max):
            frame = pd.DataFrame({"cit": [sum(r["times_cited"] for r in records)]})
            return frame, frame

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "api_ukbb_records.json").write_text(json.dumps(
                [{"id": "pub.2", "times_cited": 10}, {"id": "pub.3", "times_cited": 7},
                 {"id": "pub.1", "times_cited": 3}]))
            pd.DataFrame({"x": [0]}).to_parquet(out / "counts.for.ukbb.parquet")
            with patch.object(API, "ukbb_counts", fake_counts), patch.object(API, "load_codes", lambda p: {}):
                written = F.unit_counts({"papers": ["pub.2", "pub.3"]}, {"pub.2": 12, "pub.3": None},
                                        out, log=lambda m: None)
            union = pd.read_parquet(out / "counts_papers.for.ukbb.parquet")["cit"].item()
            own = pd.read_parquet(out / "counts_papers_own.for.ukbb.parquet")["cit"].item()
        self.assertEqual((union, own), (19, 17))
        self.assertIn("totals_papers_own.for.ukbb.parquet", written)

    def test_writes_only_pub_columns_and_the_unit_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.parquet"
            frame = corpus()
            frame["times_cited"] = range(len(frame))
            frame.to_parquet(path, index=False)
            import pyarrow.parquet as pq
            before = V.column_digest(pq.read_table(path), exclude_prefixes=("pub__",))
            result, report, papers = self.run_stage(path)
            self.assertEqual(result.returncode, 0, result.stderr)
            after = pd.read_parquet(path)
            self.assertEqual(V.column_digest(pq.read_table(path), exclude_prefixes=("pub__",)), before)
            self.assertEqual(len(after), len(frame))                 # nothing dropped
            self.assertEqual(set(F.PUB_COLUMNS) - set(after.columns), set())
            self.assertEqual(papers, ["pub.2", "pub.6", "pub.11"])
            self.assertIn("works: publication", set(report["metric"]))
            # a second run replaces the block, it does not stack it
            result, _, _ = self.run_stage(path)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(sorted(c for c in pd.read_parquet(path).columns if c.startswith("pub__")), sorted(F.PUB_COLUMNS))

    def test_no_write_and_inconsistent_corpora_leave_the_file_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.parquet"
            corpus().to_parquet(path, index=False)
            result, _, papers = self.run_stage(path, "--no-write")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(any(c.startswith("pub__") for c in pd.read_parquet(path).columns))
            frame = corpus()
            frame.loc[frame["id"].eq("pub.3"), "work__is_canonical"] = True
            frame.loc[frame["id"].eq("pub.2"), "work__is_canonical"] = False
            frame.to_parquet(path, index=False)
            result, _, _ = self.run_stage(path)
            self.assertEqual(result.returncode, 1)
            self.assertIn("re-run stage 11", result.stderr)
            self.assertFalse(any(c.startswith("pub__") for c in pd.read_parquet(path).columns))

    def test_a_missing_retraction_watch_file_stops_the_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.parquet"
            corpus().to_parquet(path, index=False)
            result = subprocess.run([sys.executable, str(STAGE), "--corpus", str(path), "--build-dir", tmp,
                                     "--retraction-watch", str(Path(tmp) / "none.csv"), "--no-write"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("Retraction Watch", result.stderr)


if __name__ == "__main__":
    unittest.main()
