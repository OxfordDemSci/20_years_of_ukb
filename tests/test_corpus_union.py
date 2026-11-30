"""Stage 10 collects every source before anything is linked, and keeps every record."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from utils import data_creation_corpus_union as U  # noqa: E402
from utils import shared_paths as P  # noqa: E402


def record(rid, *, type="article", doi=None, rdoi=None, pmid=None):
    return {"id": rid, "type": type, "doi": doi, "resulting_publication_doi": rdoi, "pmid": pmid,
            "title": f"title {rid}", "year": 2021, "times_cited": 3,
            "authors": [{"last_name": "Smith", "first_name": "J"}],
            "source_title": {"id": "jour.1", "title": "J"}, "supporting_grant_ids": []}


class FakeSource:
    """A PublicationSource over an in-memory record list."""

    def __init__(self, records, filterable=True):
        self.records = records
        self._filterable = filterable
        self.asked = []

    def missing_fields(self):
        return []

    def filterable(self, field):
        return self._filterable

    def by_ids(self, ids):
        return [r for r in self.records if r["id"] in set(ids)]

    def by_field(self, field, values):
        self.asked.append((field, sorted(values)))
        wanted = {U.norm_doi(v) for v in values}
        return [r for r in self.records if U.norm_doi(r.get(field)) in wanted]


def union(showcase, votes):
    labels = pd.DataFrame({"id": list(votes), "year": 2021, "n_true_votes": list(votes.values())})
    return U.union_sources(pd.DataFrame({"id": showcase}), labels), labels


class UnionTests(unittest.TestCase):
    def test_union_keeps_both_routes_and_records_who_found_what(self):
        u, _ = union(["pub.1", "pub.2"], {"pub.2": 3, "pub.3": 3, "pub.4": 2, "pub.1": 0})
        self.assertEqual(u["id"].tolist(), ["pub.1", "pub.2", "pub.3"])
        self.assertEqual(u["source__showcase"].tolist(), [True, True, False])
        self.assertEqual(u["source__search_llm"].tolist(), [False, True, True])
        # a showcase paper the models rejected is kept, and its votes are kept as evidence
        self.assertEqual(int(u.loc[0, "source__llm_votes"]), 0)

    def test_read_showcase_ids_refuses_non_dimensions_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.csv"
            path.write_text("id,title\npub.1,a\n12345,b\n")
            with self.assertRaises(ValueError):
                U.read_showcase_ids(path)


class LabelFileTests(unittest.TestCase):
    """A later search (e.g. 2026) adds its own label file; stage 10 unions them all."""

    def test_several_label_files_are_unioned_and_a_later_file_relabels(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, later = Path(tmp) / "three_model_combined_labels.csv.gz", Path(tmp) / "three_model_combined_labels_2026.csv.gz"
            pd.DataFrame({"id": ["pub.1", "pub.2"], "year": [2024, 2025], "n_true_votes": [3, 1]}).to_csv(base, index=False)
            pd.DataFrame({"id": ["pub.2", "pub.3"], "year": [2025, 2026], "n_true_votes": [3, 3]}).to_csv(later, index=False)
            self.assertEqual(sorted(Path(tmp).glob("three_model_combined_labels*.csv*")), [base, later])
            labels = U.read_llm_labels([base, later])
            self.assertEqual(dict(zip(labels["id"], labels["n_true_votes"])), {"pub.1": 3, "pub.2": 3, "pub.3": 3})
            self.assertEqual(labels.attrs["relabelled"], 1)
            self.assertEqual(int(labels["year"].max()), 2026)          # no year cap in data creation
            self.assertEqual(len(U.read_llm_labels(base)), 2)          # one path still works
            pd.DataFrame({"id": ["pub.1", "pub.1"], "year": [2024, 2024], "n_true_votes": [3, 3]}).to_csv(later, index=False)
            with self.assertRaises(ValueError):
                U.read_llm_labels([base, later])

    def test_the_default_includes_the_2013_2025_labels(self):
        self.assertIn(P.LLM_LABELS, P.LLM_LABEL_FILES)


class CollectTests(unittest.TestCase):
    def test_outward_inward_and_chains_are_followed_and_marked(self):
        records = [
            record("pub.1", type="preprint", doi="10.1101/1", rdoi="10.1/A"),        # union, points out
            record("pub.2", doi="10.1/a"),                                           # outward, round 1
            record("pub.3", doi="10.2/b"),                                           # union paper
            record("pub.4", type="preprint", doi="10.1101/4", rdoi="10.2/b"),        # inward, round 1
            record("pub.5", type="preprint", doi="10.1101/5", rdoi="10.1101/4"),     # inward of pub.4, round 2
            record("pub.6", doi="10.6/x"),                                           # unrelated, never fetched
        ]
        u, labels = union(["pub.1", "pub.3", "pub.9"], {"pub.2": 1})
        pubs, unresolved, report = U.collect(u, FakeSource(records), labels, log=lambda *_: None)
        kind = dict(zip(pubs["id"], pubs["source__version_link"]))
        rounds = dict(zip(pubs["id"], pubs["source__version_round"]))
        self.assertEqual(kind, {"pub.1": "", "pub.2": "outward", "pub.3": "", "pub.4": "inward", "pub.5": "inward"})
        self.assertEqual((rounds["pub.4"], rounds["pub.5"]), (1, 2))
        self.assertEqual(unresolved["id"].tolist(), ["pub.9"])
        self.assertEqual(int(pubs.set_index("id").at["pub.2", "source__llm_votes"]), 1)
        self.assertFalse(pubs.set_index("id").at["pub.2", "source__showcase"])
        self.assertEqual(report["records added by version links"], 3)

    def test_inward_is_reported_not_silently_skipped_when_unavailable(self):
        u, labels = union(["pub.3"], {})
        records = [record("pub.3", doi="10.2/b"), record("pub.4", type="preprint", rdoi="10.2/b")]
        pubs, _, report = U.collect(u, FakeSource(records, filterable=False), labels, log=lambda *_: None)
        self.assertEqual(pubs["id"].tolist(), ["pub.3"])
        self.assertIn("unavailable", report["inward version links"])

    def test_outward_only(self):
        u, labels = union(["pub.3"], {})
        records = [record("pub.3", doi="10.2/b"), record("pub.4", type="preprint", rdoi="10.2/b")]
        pubs, _, _ = U.collect(u, FakeSource(records), labels, inward=False, log=lambda *_: None)
        self.assertEqual(pubs["id"].tolist(), ["pub.3"])

    def test_records_are_encoded_and_typed_as_the_corpus(self):
        frame = U.records_frame([record("pub.1")])
        self.assertEqual(frame.at[0, "authors"], '[{"last_name":"Smith","first_name":"J"}]')
        self.assertEqual(frame.at[0, "source_title"], '{"id":"jour.1","title":"J"}')
        u, labels = union(["pub.1"], {})
        pubs, _, _ = U.collect(u, FakeSource([record("pub.1")]), labels, log=lambda *_: None)
        table = U.to_arrow(pubs)
        self.assertEqual(str(table.schema.field("abstract").type), "string")     # all-null, still string
        self.assertEqual(str(table.schema.field("year").type), "int64")
        self.assertEqual(str(table.schema.field("source__showcase").type), "bool")

    def test_written_file_reads_back_with_the_corpus_numpy_types(self):
        recs = [dict(record("pub.1"), altmetric_id=None, times_cited=4),
                dict(record("pub.2"), altmetric_id=123, times_cited=0)]
        u, labels = union(["pub.1", "pub.2"], {})
        pubs, _, _ = U.collect(u, FakeSource(recs), labels, log=lambda *_: None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.parquet"
            U.write_publications(pubs, path)
            back = pd.read_parquet(path)
        self.assertEqual(str(back["altmetric_id"].dtype), "float64")     # NaN, never pd.NA
        self.assertEqual(str(back["times_cited"].dtype), "int64")
        self.assertTrue(back["altmetric_id"].isna().iloc[0])


class ApiPublicationsTests(unittest.TestCase):
    class FakeApi:
        def __init__(self, pages, warn_first=False):
            self.pages, self.dsl, self.warn_first = pages, [], warn_first

        def query(self, dsl):
            self.dsl.append(dsl)
            if dsl.startswith("describe"):
                return {"fields": {"id": {}, "doi": {"is_filter": True}, "type": {},
                                   "resulting_publication_doi": {"is_filter": True},
                                   "concepts_relevant": {"deprecated": True}}}
            if self.warn_first:
                self.warn_first = False
                return {"_warnings": ["truncated"], "publications": []}
            return self.pages.pop(0) if self.pages else {"publications": []}

    def test_fields_offered_filters_and_paging(self):
        api = self.FakeApi([{"publications": [{"id": f"pub.{i}"} for i in range(1000)], "_stats": {"total_count": 1001}},
                            {"publications": [{"id": "pub.1000"}], "_stats": {"total_count": 1001}}])
        source = U.ApiPublications(api, verbose=False)
        self.assertIn("concepts_relevant", source.missing_fields())
        self.assertNotIn("concepts_relevant", source.fields)
        self.assertTrue(source.filterable("resulting_publication_doi"))
        got = source.by_field("doi", ["10.1/a"])
        self.assertEqual(len(got), 1001)
        self.assertIn('where doi in ["10.1/a"]', api.dsl[1])
        self.assertIn("skip 1000", api.dsl[2])

    def test_a_truncation_warning_halves_the_page(self):
        api = self.FakeApi([{"publications": [{"id": "pub.1"}]}], warn_first=True)
        U.ApiPublications(api, verbose=False).by_field("doi", ["10.1/a"])
        self.assertIn("limit 500", api.dsl[-1])


class ShowcaseTests(unittest.TestCase):
    TSV = ("pub_id\ttitle\tpubmed_id\tdoi\tyear_pub\n"
           "1\tA\t111\t10.1/A\t2020\n"
           "2\tA again\t111\t\t2020\n"                       # repeats PMID 111
           "3\tB\t0\thttps://doi.org/10.2/b\t2021\n"          # DOI only, both same-DOI records
           "4\tC\t\t10.3/c\t2026\n")                          # matches nothing

    def test_every_row_kept_pmid_then_doi_and_unmatched_reported(self):
        rows = U.parse_showcase_list(self.TSV)
        self.assertEqual(len(rows), 4)
        pubs = pd.DataFrame({"id": ["pub.1", "pub.2", "pub.3"], "pmid": ["111", None, None],
                             "doi": ["10.1/a", "10.2/B", "10.2/b"]})
        column, unmatched = U.attach_showcase_pub_ids(pubs, rows)
        self.assertEqual(column, ['["1","2"]', '["3"]', '["3"]'])
        self.assertEqual(unmatched["pub_id"].tolist(), ["4"])
        self.assertIn("no corpus record", unmatched["reason"].iloc[0])


class SchemaTests(unittest.TestCase):
    @unittest.skipUnless(P.SHOWCASE_PLUS.is_file(), "needs a corpus on disk")
    def test_publication_fields_are_the_corpus_publication_columns(self):
        names = [n for n in pq.read_schema(P.SHOWCASE_PLUS).names
                 if "__" not in n and n != "research_org_country_names"]
        self.assertEqual(list(U.PUBLICATION_FIELDS), names)


class OfflineCorpusTests(unittest.TestCase):
    def test_offline_step_01_keeps_archive_rows_for_union_ids_with_their_sources(self):
        spec = importlib.util.spec_from_file_location("run_data_creation", P.DATA_CREATION / "run_data_creation.py")
        runner = importlib.util.module_from_spec(spec)
        sys.modules["run_data_creation"] = runner
        spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pd.DataFrame({"id": ["pub.1", "pub.2", "pub.3"], "x": [1, 2, 3],
                          "patents__linked_ids": ['["P"]', "", ""]}).to_parquet(tmp / "archive.parquet", index=False)
            pd.DataFrame({"id": ["pub.3", "pub.1"], "source__showcase": [True, False],
                          "source__version_link": ["", "outward"]}).to_parquet(tmp / "pubs.parquet", index=False)
            n = runner.offline_corpus_from_union(tmp / "archive.parquet", tmp / "pubs.parquet", tmp / "out.parquet")
            out = pd.read_parquet(tmp / "out.parquet")
        self.assertEqual(n, 2)
        self.assertEqual(out["id"].tolist(), ["pub.1", "pub.3"])
        self.assertEqual(out["source__showcase"].tolist(), [False, True])
        self.assertEqual(out["source__version_link"].tolist(), ["outward", ""])
        self.assertEqual(out["patents__linked_ids"].tolist(), ['["P"]', ""])


if __name__ == "__main__":
    unittest.main()
