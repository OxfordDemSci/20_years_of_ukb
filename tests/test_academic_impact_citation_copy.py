"""03's union-citation sensitivity notebook is the main notebook with one setting changed (A4)."""

import sys
import unittest
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "src/data_analysis/03_academic_impact.ipynb"
COPY = ROOT / "src/data_analysis/03_academic_impact_union_citations.ipynb"
OWN = 'os.environ["UKB_CITATIONS"] = "own"'
UNION = 'os.environ["UKB_CITATIONS"] = "union"'


class CitationCopyTests(unittest.TestCase):
    def test_the_copy_differs_only_in_its_banner_and_citation_basis(self):
        main = nbformat.read(MAIN, as_version=4).cells
        copy = nbformat.read(COPY, as_version=4).cells
        self.assertEqual(copy[0].cell_type, "markdown")
        self.assertIn("union", copy[0].source)
        main_sources = [c.source for c in main]
        copy_sources = [c.source.replace(UNION, OWN) for c in copy[1:]]
        self.assertEqual(copy_sources, main_sources,
                         "03_academic_impact_union_citations.ipynb has drifted: recopy it")
        self.assertEqual(sum(OWN in s for s in main_sources), 1)
        self.assertEqual(sum(UNION in c.source for c in copy), 1)


if __name__ == "__main__":
    unittest.main()
