"""Each record is classed by the D61 rules: abstracts, corrections, retractions, research."""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from utils import data_creation_publication_types as T  # noqa: E402

RW_COLUMNS = ["Record ID", "Title", "RetractionNature", "OriginalPaperDOI", "OriginalPaperPubMedID",
              "RetractionDOI", "RetractionPubMedID"]


def retraction_watch(rows) -> T.RetractionWatch:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "retraction_watch.csv"
        pd.DataFrame(rows, columns=RW_COLUMNS).to_csv(path, index=False)
        return T.load_retraction_watch(path)


def cls(rw=None, **kw):
    record = dict(type="article", document_type="RESEARCH_ARTICLE", doi_n="10.1/x", pmid_n=None,
                  title="A study of grip strength", issue="3", venue="Journal")
    record.update(kw)
    return T.record_class(rw=rw, **record)


class AbstractTests(unittest.TestCase):
    def test_every_abstract_route(self):
        self.assertEqual(cls(document_type="CONFERENCE_ABSTRACT")[0], T.ABSTRACT)
        # ISMRM: Dimensions types them conference papers
        self.assertEqual(cls(type="proceeding", document_type="CONFERENCE_PAPER", doi_n="10.58530/2022/0011")[0], T.ABSTRACT)
        # Proc Nutr Soc meeting issue, untyped or typed research
        self.assertEqual(cls(document_type=None, venue="Proceedings of The Nutrition Society", issue="OCE3")[0], T.ABSTRACT)
        self.assertEqual(cls(venue="Proceedings of The Nutrition Society", issue="OCE1")[0], T.ABSTRACT)
        self.assertEqual(cls(venue="ISEE Conference Abstracts", issue="1")[0], T.ABSTRACT)
        # AAIC abstracts in Alzheimer's & Dementia, untyped; its articles are not
        self.assertEqual(cls(document_type=None, doi_n="10.1002/alz.055905")[0], T.ABSTRACT)
        self.assertEqual(cls(doi_n="10.1002/alz.13512")[0], T.RESEARCH)
        self.assertEqual(cls(doi_n="10.1002/alz.70012")[0], T.RESEARCH)

    def test_full_papers_and_ordinary_supplements_are_research(self):
        self.assertEqual(cls(venue="Proceedings of The Nutrition Society", issue="2")[0], T.RESEARCH)
        self.assertEqual(cls(type="proceeding", document_type="CONFERENCE_PAPER", doi_n="10.1109/embc.1")[0], T.RESEARCH)
        self.assertEqual(cls(venue="BMC Bioinformatics", issue="Suppl 3")[0], T.RESEARCH)
        self.assertEqual(cls(type="chapter", document_type="RESEARCH_CHAPTER")[0], T.RESEARCH)


class CorrectionTests(unittest.TestCase):
    def test_corrections_by_type_only(self):
        self.assertEqual(cls(document_type="CORRECTION_ERRATUM", title="Mental health in UK Biobank")[0], T.CORRECTION)
        # a methods paper about correcting a bias is research
        self.assertEqual(cls(title="Correction for participation bias in the UK Biobank")[0], T.RESEARCH)



class CorrespondenceTitleTests(unittest.TestCase):
    def test_reply_comment_and_note_titles(self):
        for title in ("Reply", "Reply to: \u201cFatty liver disease\u201d", "In reply", "Response to: Enhancing analyses",
                      "Author Response: Associations of Social Isolation", "Authors' reply",
                      "Comment on \u2018Effect of daily sunscreen\u2019", "Editors' Note: Associations of Social Isolation",
                      "Editorial: Crystalising the burden of steatotic liver disease\u2014Authors' reply",
                      "Re: Comment on grip strength"):
            self.assertEqual(cls(document_type="LETTER_TO_EDITOR", title=title)[0], T.CORRESPONDENCE, title)

    def test_research_titles_and_letter_types_stay_research(self):
        for title in ("Commentary: Correction procedures in brain-age prediction",
                      "Response inhibition and ADHD polygenic scores", "Replication of 74 loci",
                      "Comments from GPs on NHS Health Checks: a qualitative study",
                      "Genome-wide polygenic scores for common diseases"):
            self.assertEqual(cls(document_type="LETTER_TO_EDITOR", title=title)[0], T.RESEARCH, title)

    def test_a_retracted_reply_is_retracted_and_a_preprint_stays_a_preprint(self):
        self.assertEqual(cls(title="RETRACTED: Reply to Smith")[0], T.RETRACTED)
        self.assertEqual(cls(type="preprint", title="Reply to Smith")[0], T.PREPRINT)

class RetractionTests(unittest.TestCase):
    def setUp(self):
        self.rw = retraction_watch([
            ["1", "a", "Retraction", "10.1/RETRACTED", "111", "10.1/notice", "999"],
            ["2", "b", "Expression of concern", "10.1/concern", "", "10.1/eoc-notice", ""],
            ["3", "c", "Correction", "10.1/corrected", "", "10.1/corr-notice", ""],
            ["4", "d", "Retraction", "unavailable", "222", "", "0"],
        ])

    def test_retraction_watch_by_doi_and_pmid(self):
        self.assertEqual(cls(self.rw, doi_n="10.1/retracted"), (T.RETRACTED, "Retraction Watch 1"))
        self.assertEqual(cls(self.rw, doi_n=None, pmid_n="222")[0], T.RETRACTED)
        self.assertEqual(cls(self.rw, doi_n="10.1/notice")[0], T.RETRACTION_NOTICE)
        self.assertEqual(self.rw.rows, 4)

    def test_concern_and_correction_do_not_retract(self):
        out = cls(self.rw, doi_n="10.1/concern")
        self.assertEqual(out[0], T.RESEARCH)
        self.assertIn("expression of concern", out[1])
        self.assertEqual(cls(self.rw, doi_n="10.1/corrected")[0], T.RESEARCH)

    def test_retraction_titles(self):
        for title in ("RETRACTED: Non-linear Mendelian randomization", "RETRACTED ARTICLE: Dietary intake",
                      "[Retracted] Measures of Adiposity", "Retracted: Combined effects of inflammation"):
            self.assertEqual(cls(title=title), (T.RETRACTED, "retraction title"), title)
        # withdrawn preprints and papers about retractions are not retracted
        self.assertEqual(cls(type="preprint", title="WITHDRAWN: Machine learning algorithms")[0], T.PREPRINT)
        self.assertEqual(cls(title="Retraction rates in biomedicine")[0], T.RESEARCH)

    def test_without_retraction_watch_titles_still_count(self):
        self.assertEqual(cls(None, title="RETRACTED: X and Y")[0], T.RETRACTED)
        self.assertEqual(cls(None, doi_n="10.1/retracted")[0], T.RESEARCH)

    def test_not_a_retraction_watch_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.csv"
            pd.DataFrame({"a": [1]}).to_csv(path, index=False)
            with self.assertRaises(KeyError):
                T.load_retraction_watch(path)


if __name__ == "__main__":
    unittest.main()
