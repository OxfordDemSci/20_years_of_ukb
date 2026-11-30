"""Stage 11 links versions into works by the agreed rules, and never changes anything else.

Each test builds a handful of publication records shaped like the corpus's (JSON text in
the nested columns) and checks one situation from the plan's preprint table.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from utils import data_creation_version_linking as V  # noqa: E402
from utils.shared_showcase import write_corpus_columns  # noqa: E402

SMITH = [("Smith", "John"), ("Jones", "Ann"), ("Brown", "Lee")]


def pub(rid, *, type="article", doc="RESEARCH_ARTICLE", doi=None, rdoi=None, pmid=None,
        pmcid=None, title="Grip strength and mortality in middle aged adults", authors=SMITH,
        date="2021-06-01", server="Journal", showcase=False):
    return {
        "id": rid, "type": type, "document_type": doc, "doi": doi,
        "resulting_publication_doi": rdoi, "pmid": pmid, "pmcid": pmcid, "arxiv_id": None,
        "title": title,
        "authors": json.dumps([{"last_name": s, "first_name": g} for s, g in authors]) if authors is not None else None,
        "date": date, "source_title": json.dumps({"id": "jour.1", "title": server}),
        "source__showcase": showcase,
    }


def link(records, decisions=None):
    frame = pd.DataFrame(records)
    attrs = V.record_attributes(frame)
    edges = V.apply_decisions(V.find_pairs(attrs), decisions)
    return attrs, edges, V.cluster_works(attrs, edges)


def work_of(works, rid):
    return set(works.loc[works["work__id"].eq(works.at[rid, "work__id"])].index)


class NormaliserTests(unittest.TestCase):
    def test_identifiers(self):
        self.assertEqual(V.norm_doi(" https://doi.org/10.1101/ABC. "), "10.1101/abc")
        self.assertEqual(V.norm_doi("doi: 10.1/x"), "10.1/x")
        self.assertEqual(V.norm_pmid("123.0"), "123")
        self.assertIsNone(V.norm_pmid("0"))
        self.assertEqual(V.norm_pmcid("PMC 123"), "pmc123")
        self.assertEqual(V.norm_arxiv("arXiv:2101.00001v3"), "2101.00001")

    def test_versioned_doi_stems(self):
        self.assertEqual(V.doi_stem("10.21203/rs.3.rs-16812/v4"), "10.21203/rs.3.rs-16812")
        self.assertEqual(V.doi_stem("10.12688/wellcomeopenres.16097.2"), "10.12688/wellcomeopenres.16097")
        self.assertEqual(V.doi_stem("10.20944/preprints202003.0001.v1"), "10.20944/preprints202003.0001")
        self.assertIsNone(V.doi_stem("10.1101/2020.01.01.123"))
        self.assertEqual(V.doi_stem("10.7554/elife.94064.2"), "10.7554/elife.94064")
        self.assertEqual(V.doi_stem("10.7554/elife.94064"), "10.7554/elife.94064")   # the version of record
        self.assertIsNone(V.doi_stem("10.7554/elife.01234.001"))                     # a figure DOI

    def test_elife_reviewed_preprints_join_their_version_of_record(self):
        # live 2026-11-25: medRxiv + eLife v1 + v2 + VoR split into two works by title alone
        title = "Predicting a causal relationship from a Mendelian randomization study"
        records = [pub("pub.1", type="preprint", doi="10.1101/2023.11.15.1", server="medRxiv", date="2023-11-16", title=title),
                   pub("pub.2", type="preprint", doi="10.7554/elife.94064.1", server="eLife", date="2024-03-05", title=title),
                   pub("pub.3", type="preprint", doi="10.7554/elife.94064.2", server="eLife", date="2024-12-27", title=title),
                   pub("pub.4", type="preprint", doi="10.7554/elife.94064", server="eLife", date="2024-12-27", title=title)]
        attrs, edges, works = link(records)
        self.assertEqual(len(work_of(works, "pub.1")), 4)
        checks = {c.name: c.ok for c in V.check_works(works, attrs, edges, {}, {})}
        self.assertTrue(checks["no unexplained duplicates among canonicals"])

    def test_swapped_and_initialled_authors_match(self):
        a = V.record_attributes(pd.DataFrame([pub("pub.1", authors=[("Smith", "John"), ("Jones", "Ann")])]))["pub.1"]
        b = V.record_attributes(pd.DataFrame([pub("pub.2", authors=[("John", "Smith"), ("Jones", "A")])]))["pub.2"]
        j, first = V.author_overlap(a, b)
        self.assertTrue(first)
        self.assertEqual(j, 1.0)

    def test_missing_author_list_is_unknown_not_disagreement(self):
        a = V.record_attributes(pd.DataFrame([pub("pub.1")]))["pub.1"]
        b = V.record_attributes(pd.DataFrame([pub("pub.2", authors=None)]))["pub.2"]
        d = V.describe_pair(a, b)
        self.assertFalse(d["authors_known"])
        self.assertNotEqual(d["author_jaccard"], d["author_jaccard"])     # NaN


class SituationTests(unittest.TestCase):
    def test_1_lone_preprint_is_its_own_work(self):
        _, edges, works = link([pub("pub.1", type="preprint", server="medRxiv")])
        self.assertTrue(edges.empty)
        self.assertTrue(works.at["pub.1", "work__is_canonical"])
        self.assertEqual(works.at["pub.1", "work__version_role"], "preprint")

    def test_2_dimensions_link_joins_preprint_and_paper(self):
        _, edges, works = link([
            pub("pub.1", type="preprint", doi="10.1101/1", rdoi="10.1/a", date="2020-01-01", server="medRxiv"),
            pub("pub.2", doi="10.1/A", date="2020-08-01", title="A different published title entirely"),
        ])
        self.assertEqual(edges["rule"].tolist(), ["D2_resulting_doi"])
        self.assertEqual(works.at["pub.1", "work__id"], "pub.2")
        self.assertEqual(works.at["pub.2", "work__version_role"], "published")
        self.assertIn("title differs", edges["reason"].iloc[0])

    def test_5_title_and_authors_join_without_a_link(self):
        _, edges, works = link([
            pub("pub.1", type="preprint", doi="10.1101/1", date="2020-01-01", server="bioRxiv"),
            pub("pub.2", doi="10.1/a", date="2020-09-01"),
        ])
        self.assertEqual(edges["rule"].tolist(), ["D3_title_exact"])
        self.assertEqual(work_of(works, "pub.1"), {"pub.1", "pub.2"})

    def test_5_fuzzy_title_needs_both_author_lists(self):
        _, edges, works = link([
            pub("pub.1", type="preprint", title="Grip strength and mortality in middle aged adults a cohort"),
            pub("pub.2", title="Grip strength and mortality in middle aged adults cohort", date="2021-09-01"),
        ])
        self.assertEqual(edges["rule"].tolist(), ["D3_title_fuzzy"])
        self.assertEqual(edges["status"].tolist(), ["accepted"])
        self.assertEqual(works.at["pub.1", "work__id"], "pub.2")

    def test_6_one_paper_two_preprints_on_two_servers(self):
        attrs, _, works = link([
            pub("pub.1", type="preprint", doi="10.1101/1", rdoi="10.1/a", server="medRxiv", date="2020-01-01"),
            pub("pub.2", type="preprint", doi="10.21203/rs.3.rs-9/v1", rdoi="10.1/a", server="Research Square", date="2020-02-01"),
            pub("pub.3", doi="10.1/a", date="2020-09-01"),
        ])
        self.assertEqual(work_of(works, "pub.3"), {"pub.1", "pub.2", "pub.3"})
        meta = V.version_meta(works, attrs)
        row = list(works.index).index("pub.3")
        self.assertEqual(json.loads(meta["work__preprint_ids"][row]), ["pub.1", "pub.2"])
        self.assertEqual(json.loads(meta["work__preprint_servers"][row]), ["Research Square", "medRxiv"])
        self.assertEqual(meta["work__first_version_date"][row], "2020-01-01")

    def test_7_research_square_versions_join_by_doi_stem(self):
        records = [pub("pub.0", type="preprint", doi="10.1101/565671", rdoi="10.1/a", server="bioRxiv", date="2019-03-01")]
        records += [pub(f"pub.{k}", type="preprint", doi=f"10.21203/rs.3.rs-16812/v{k}", server="Research Square",
                        date=f"2020-0{k}-01", title=f"Version {k} of a study on grip and death risk") for k in (1, 2, 3, 4)]
        records.append(pub("pub.9", doi="10.1/a", date="2020-11-01"))
        records[1]["resulting_publication_doi"] = "10.1/a"
        _, edges, works = link(records)
        self.assertIn("D1_versioned_doi", set(edges["rule"]))
        self.assertEqual(len(work_of(works, "pub.9")), 6)
        self.assertEqual(works.at["pub.4", "work__id"], "pub.9")

    def test_8_preprint_chain_canonical_is_the_link_target(self):
        _, _, works = link([
            pub("pub.1", type="preprint", doi="10.1101/354951", rdoi="10.7554/elife.39725", server="bioRxiv", date="2018-06-01"),
            pub("pub.2", type="preprint", doi="10.7554/eLife.39725", server="eLife", date="2019-01-01"),
        ])
        self.assertEqual(works.at["pub.1", "work__id"], "pub.2")

    def test_9_two_records_one_doi_canonical_is_the_showcase_one(self):
        _, edges, works = link([
            pub("pub.1", doi="10.1016/x", date="2021-01-01"),
            pub("pub.2", doi="10.1016/X", date="2021-01-01", showcase=True),
        ])
        self.assertIn("D1_same_doi", set(edges["rule"]))
        self.assertEqual(works.at["pub.1", "work__id"], "pub.2")
        self.assertEqual(works.at["pub.1", "work__version_role"], "other_version")

    def test_10_conference_abstract_joins_its_article(self):
        _, _, works = link([
            pub("pub.1", doc="CONFERENCE_ABSTRACT", date="2020-03-01"),
            pub("pub.2", date="2021-01-01"),
        ])
        self.assertEqual(works.at["pub.1", "work__id"], "pub.2")
        self.assertEqual(works.at["pub.1", "work__version_role"], "conference_abstract")

    def test_12_work_keeps_its_earliest_date(self):
        attrs, _, works = link([
            pub("pub.1", type="preprint", doi="10.1101/1", rdoi="10.1/a", date="2025-10-01"),
            pub("pub.2", doi="10.1/a", date="2026-02-01"),
        ])
        meta = V.version_meta(works, attrs)
        self.assertEqual(meta["work__first_version_date"][list(works.index).index("pub.2")], "2025-10-01")


class BorderlineTests(unittest.TestCase):
    def test_exact_title_without_authors_is_reviewed_not_linked(self):
        _, edges, works = link([pub("pub.1", type="preprint", authors=None), pub("pub.2")])
        self.assertEqual(edges["status"].tolist(), ["borderline"])
        self.assertEqual(edges["reason"].tolist(), ["author list missing"])
        self.assertEqual(works["work__id"].nunique(), 2)

    def test_reviewer_accept_links_and_reject_unlinks(self):
        records = [pub("pub.1", type="preprint", authors=None), pub("pub.2")]
        accept = pd.DataFrame({"id_a": ["pub.2"], "id_b": ["pub.1"], "decision": ["accept"]})
        _, edges, works = link(records, accept)
        self.assertEqual(edges["status"].tolist(), ["accepted_by_review"])
        self.assertEqual(works["work__id"].nunique(), 1)
        records = [pub("pub.1", type="preprint", doi="10.1101/1", rdoi="10.1/a"), pub("pub.2", doi="10.1/a")]
        reject = pd.DataFrame({"id_a": ["pub.1"], "id_b": ["pub.2"], "decision": ["reject"]})
        _, edges, works = link(records, reject)
        self.assertEqual(edges["status"].tolist(), ["rejected_by_review"])
        self.assertEqual(works["work__id"].nunique(), 2)

    def test_title_jaccard_between_070_and_080_is_reviewed(self):
        _, edges, _ = link([
            pub("pub.1", type="preprint", title="grip strength mortality adults cohort uk biobank alpha"),
            pub("pub.2", title="grip strength mortality adults cohort uk biobank beta gamma"),
        ])
        self.assertEqual(edges["status"].tolist(), ["borderline"])
        self.assertIn("0.70-0.80", edges["reason"].iloc[0])

    def test_paper_dated_well_before_its_preprint_is_reviewed(self):
        _, edges, _ = link([pub("pub.1", type="preprint", date="2021-06-01"), pub("pub.2", date="2021-01-01")])
        self.assertEqual(edges["reason"].tolist(), ["paper dated before preprint"])

    def test_disagreeing_authors_make_no_pair(self):
        title = "Grip strength and mortality risk"          # under 8 tokens: R2 does not apply
        _, edges, _ = link([pub("pub.1", type="preprint", title=title),
                            pub("pub.2", title=title, authors=[("Wang", "Li"), ("Chen", "Yu"), ("Zhao", "Q")])])
        self.assertTrue(edges.empty)

    def test_r2_long_identical_title_with_disagreeing_authors_is_reviewed(self):
        # Regeneron: the Nat Commun record lists a consortium, the preprint the authors
        title = "NOTCH3 p.Arg1231Cys is markedly enriched in South Asians and associated with stroke"
        _, edges, works = link([pub("pub.1", type="preprint", title=title, doi="10.1101/1"),
                                pub("pub.2", title=title, authors=[("Regeneron Genetics Center", "")])])
        self.assertEqual(edges["status"].tolist(), ["borderline"])
        self.assertEqual(edges["reason"].tolist(), [V.IDENTICAL_TITLE_AUTHORS_DISAGREE])
        self.assertEqual(works["work__id"].nunique(), 2)

    def test_r2_also_reviews_two_published_records(self):
        _, edges, _ = link([pub("pub.1", doi="10.1/a"),
                            pub("pub.2", doi="10.2/b", authors=[("Wang", "Li"), ("Chen", "Yu")])])
        self.assertEqual(edges["rule"].tolist(), ["D3_title_nonpreprint"])
        self.assertEqual(edges["reason"].tolist(), [V.IDENTICAL_TITLE_AUTHORS_DISAGREE])

    def test_r1_same_lab_preprint_series_stays_apart(self):
        _, edges, works = link([
            pub("pub.1", type="preprint", doi="10.1101/1", title="Precision Breast Cancer Screening with a Polygenic Risk Score"),
            pub("pub.2", type="preprint", doi="10.1101/2", title="Precision Prostate Cancer Screening with a Polygenic Risk Score"),
        ])
        self.assertEqual(edges["status"].tolist(), ["borderline"])
        self.assertEqual(edges["reason"].tolist(), [V.SAME_KIND_SUBSTITUTION])
        self.assertEqual(works["work__id"].nunique(), 2)

    def test_r1_same_meeting_abstract_series_stays_apart(self):
        doc = "CONFERENCE_ABSTRACT"
        _, edges, works = link([
            pub("pub.1", doc=doc, title="Racial differences in atrial fibrillation-related bleeding and mortality"),
            pub("pub.2", doc=doc, title="Racial differences in atrial fibrillation-related strokes and mortality"),
        ])
        self.assertEqual(edges["reason"].tolist(), [V.SAME_KIND_SUBSTITUTION])
        self.assertEqual(works["work__id"].nunique(), 2)

    def test_r1_leaves_typos_and_retitled_papers_linked(self):
        # a typo between two preprints is formatting, not a content word
        _, edges, works = link([
            pub("pub.1", type="preprint", doi="10.1101/1",
                title="Polynomial Mendelian randomization reveals widespread non-linear causal effects in the UK Biobank"),
            pub("pub.2", type="preprint", doi="10.21203/rs.3.rs-1/v1",
                title="Polynomial Mendelian radomization reveals widespread non-linear causal effects in the UK Biobank"),
        ])
        self.assertEqual(edges["status"].tolist(), ["accepted"])
        # a preprint retitled in peer review is a different kind of record: R1 does not apply
        _, edges, works = link([
            pub("pub.1", type="preprint", title="Accurate genetic profiling of anthropometric traits using a big data approach"),
            pub("pub.2", title="Improved genetic profiling of anthropometric traits using a big data approach"),
        ])
        self.assertEqual(edges["status"].tolist(), ["accepted"])
        self.assertEqual(works["work__id"].nunique(), 1)

    def test_content_substitution_ignores_formatting(self):
        n = V.norm_title
        self.assertEqual(V.content_substitution(n("gene-environment interaction in randomisation studies"),
                                                n("geneenvironment interactions in randomization studies")),
                         (frozenset(), frozenset()))
        self.assertEqual(V.content_substitution(n("P2249Does pregnancy loss identify women at risk"),
                                                n("Does pregnancy loss identify women at risk")),
                         (frozenset(), frozenset()))
        self.assertEqual(V.content_substitution(n("effect of baseline atherogenic index of plasma on Lp(a)"),
                                                n("effect of baseline prediabetes on Lp(a)")),
                         (frozenset({"atherogenic", "index", "plasma"}), frozenset({"prediabete"})))

    def test_r3_near_identical_published_records_are_reviewed(self):
        _, edges, works = link([
            pub("pub.1", doi="10.1/a", title="Frequency and phenotype of type 1 diabetes in the first six decades of life"),
            pub("pub.2", doi="10.2/b", title="Frequency and phenotype of type 1 diabetes in the first six decades of life a study"),
        ])
        self.assertEqual(edges["rule"].tolist(), ["D3_title_nonpreprint_fuzzy"])
        self.assertEqual(edges["status"].tolist(), ["borderline"])
        self.assertEqual(works["work__id"].nunique(), 2)

    def test_untyped_meeting_abstract_joins_its_paper_and_ranks_below_it(self):
        records = [pub("pub.1", doc=None, server="Proceedings of The Nutrition Society", date="2023-01-01",
                       title="The plasma proteome of plant-based diets: analyses in the UK Biobank"),
                   pub("pub.2", date="2024-01-01", title="The plasma proteome of plant-based diets: analyses in the UK Biobank")]
        records[0]["issue"] = "OCE3"
        records[1]["issue"] = "4"
        attrs, edges, works = link(records)
        self.assertTrue(attrs["pub.1"]["is_abstract"])
        self.assertEqual(works.at["pub.1", "work__id"], "pub.2")
        self.assertEqual(works.at["pub.1", "work__version_role"], "conference_abstract")
        # an ISMRM record typed CONFERENCE_PAPER is an abstract too
        attrs = V.record_attributes(pd.DataFrame([pub("pub.3", type="proceeding", doc="CONFERENCE_PAPER", doi="10.58530/2022/0011")]))
        self.assertTrue(attrs["pub.3"]["is_abstract"])

    def test_two_articles_sharing_a_title_are_reviewed(self):
        _, edges, works = link([pub("pub.1", doi="10.1/a"), pub("pub.2", doi="10.2/b")])
        self.assertEqual(edges["rule"].tolist(), ["D3_title_nonpreprint"])
        self.assertEqual(works["work__id"].nunique(), 2)

    def test_errata_never_join_by_title(self):
        _, edges, _ = link([pub("pub.1", type="preprint"), pub("pub.2", doc="CORRECTION_ERRATUM")])
        self.assertTrue(edges.empty)

    def test_title_match_against_the_dimensions_link_is_a_conflict(self):
        _, edges, works = link([
            pub("pub.1", type="preprint", doi="10.1101/1", rdoi="10.1/a"),
            pub("pub.2", doi="10.1/a", title="Some other title of the published version here"),
            pub("pub.3", doi="10.9/z"),
        ])
        conflict = edges[edges["reason"].eq(V.CONFLICT)]
        self.assertEqual(conflict[["id_a", "id_b"]].values.tolist(), [["pub.1", "pub.3"]])
        self.assertEqual(works.at["pub.1", "work__id"], "pub.2")

    def test_decisions_matching_no_pair_are_reported(self):
        edges = pd.DataFrame({"id_a": ["pub.1"], "id_b": ["pub.2"], "status": ["borderline"]})
        decisions = pd.DataFrame({"id_a": ["pub.2", "pub.7"], "id_b": ["pub.1", "pub.8"],
                                  "decision": ["accept", "reject"]})
        stale = V.unmatched_decisions(edges, decisions)
        self.assertEqual(stale[["id_a", "id_b"]].values.tolist(), [["pub.7", "pub.8"]])
        self.assertTrue(V.unmatched_decisions(edges, None).empty)

    def test_the_review_queue_skips_pairs_already_in_one_work(self):
        # pub.1-pub.2 accepted, pub.2-pub.3 accepted: a borderline pub.1-pub.3 needs no review
        edges = pd.DataFrame({"id_a": ["pub.1", "pub.2", "pub.1", "pub.1"],
                              "id_b": ["pub.2", "pub.3", "pub.3", "pub.4"],
                              "status": ["accepted", "accepted", "borderline", "borderline"]})
        works = pd.DataFrame({"work__id": ["pub.2", "pub.2", "pub.2", "pub.4"]},
                             index=["pub.1", "pub.2", "pub.3", "pub.4"])
        self.assertEqual(V.open_borderline(edges, works).tolist(), [False, False, False, True])


class RollupTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            pub("pub.1", type="preprint", doi="10.1101/1", rdoi="10.1/a", server="medRxiv"),
            pub("pub.2", doi="10.1/a"),
            pub("pub.3", doi="10.9/z", title="An unrelated paper about something else entirely"),
        ]
        self.attrs, self.edges, self.works = link(self.records)

    def test_a_link_held_only_by_the_preprint_reaches_the_work(self):
        links = {"patents": {"pub.1": ["PAT1", "PAT2"], "pub.2": ["PAT2"], "pub.3": []}}
        out = V.endpoint_rollup(self.works, links)
        row = list(self.works.index).index("pub.2")
        self.assertEqual(json.loads(out["work__patents__linked_ids"][row]), ["PAT1", "PAT2"])
        self.assertEqual(out["work__patents__n_links"][row], 2)
        self.assertEqual(json.loads(out["work__patents__other_version_ids"][row]), ["PAT1"])
        self.assertIsNone(out["work__patents__n_links"][list(self.works.index).index("pub.1")])
        checks = {c.name: c.ok for c in V.check_works(self.works, self.attrs, self.edges, links, out)}
        self.assertTrue(checks["links are only added"])

    def test_citations_sum_union_and_bounds(self):
        tc = {"pub.1": 3, "pub.2": 10, "pub.3": 4}
        citing = {"pub.1": {"c1", "c2", "c3"}, "pub.2": {"c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10", "c11", "c12"}}
        out = V.citation_rollup(self.works, tc, {"pub.1": 1, "pub.2": 2, "pub.3": 0}, citing)
        index = list(self.works.index)
        self.assertEqual(out["work__times_cited_sum"][index.index("pub.2")], 13)
        self.assertEqual(out["work__times_cited_union"][index.index("pub.2")], 12)
        self.assertEqual(out["work__times_cited_union"][index.index("pub.3")], 4)   # single version
        checks = {c.name: c.ok for c in V.check_works(self.works, self.attrs, self.edges, {}, out, citing)}
        self.assertTrue(checks["citation bounds max <= union <= sum"])
        no_pull = V.citation_rollup(self.works, tc, {}, {})
        self.assertIsNone(no_pull["work__times_cited_union"][index.index("pub.2")])

    def test_one_altmetric_record_on_two_versions_is_counted_once(self):
        alt = pd.DataFrame({"id": ["pub.1", "pub.2"], "score": [5.0, 40.0], "news": [3, 3],
                            "policy": [1, 1], "altmetric_id": ["777", "777"]})
        out = V.altmetric_rollup(self.works, alt, {})
        row = list(self.works.index).index("pub.2")
        self.assertEqual(out["work__news_mentions_sum"][row], 3)
        self.assertEqual(out["work__altmetric_score_max"][row], 5.0)    # first record's values kept once
        alt["altmetric_id"] = ["777", "888"]
        out = V.altmetric_rollup(self.works, alt, {})
        self.assertEqual(out["work__news_mentions_sum"][row], 6)
        self.assertEqual(out["work__altmetric_score_max"][row], 40.0)
        self.assertEqual(json.loads(out["work__altmetric_by_version"][row]), {"pub.1": 5.0, "pub.2": 40.0})

    def test_nullable_missing_values_are_missing_not_an_error(self):
        # a live stage-10 file read back with nullable dtypes holds pd.NA, not NaN
        alt = pd.DataFrame({"id": ["pub.1", "pub.2"], "score": [5.0, 40.0], "news": [3, 3],
                            "policy": [1, 1], "altmetric_id": [None, None]})
        out = V.altmetric_rollup(self.works, alt, {"pub.1": pd.NA, "pub.2": 777.0})
        self.assertEqual(out["work__news_mentions_sum"][list(self.works.index).index("pub.2")], 6)
        tc = {"pub.1": pd.NA, "pub.2": 10, "pub.3": pd.NA}
        cit = V.citation_rollup(self.works, tc, {"pub.1": pd.NA}, {})
        index = list(self.works.index)
        self.assertEqual(cit["work__times_cited_sum"][index.index("pub.2")], 10)
        self.assertIsNone(cit["work__times_cited_union"][index.index("pub.3")])
        self.assertEqual(V.citing_batches(["pub.1", "pub.2"], tc)[0], [["pub.1", "pub.2"]])

    def test_unexplained_canonical_duplicates_fail_the_check(self):
        edges = self.edges[~self.edges["rule"].eq("D2_resulting_doi")]
        works = V.cluster_works(self.attrs, edges)
        self.attrs["pub.1"]["doi_n"] = "10.1/a"            # same DOI, no pair recorded
        names = {c.name: c.ok for c in V.check_works(works, self.attrs, edges, {}, {})}
        self.assertFalse(names["no unexplained duplicates among canonicals"])


class WriteTests(unittest.TestCase):
    def test_digest_sees_any_change_outside_work_columns(self):
        import pyarrow as pa
        t = pa.table({"id": ["a", "b"], "x": [1, 2], "work__id": ["a", "a"]})
        same = pa.table({"id": ["a", "b"], "x": [1, 2], "work__id": ["b", "b"]})
        other = pa.table({"id": ["a", "b"], "x": [1, 3], "work__id": ["a", "a"]})
        self.assertEqual(V.column_digest(t), V.column_digest(same))
        self.assertNotEqual(V.column_digest(t), V.column_digest(other))

    def test_a_failed_check_leaves_the_corpus_as_it_was(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.parquet"
            pd.DataFrame({"id": ["a", "b"], "x": [1, 2], "work__old": ["", ""]}).to_parquet(path, index=False)
            before = path.read_bytes()

            def refuse(table):
                raise RuntimeError("no")

            with self.assertRaises(RuntimeError):
                write_corpus_columns({"work__id": ["a", "a"]}, path, drop=["work__old"], check=refuse)
            self.assertEqual(path.read_bytes(), before)
            write_corpus_columns({"work__id": ["a", "a"]}, path, drop=["work__old"])
            self.assertEqual(list(pd.read_parquet(path).columns), ["id", "x", "work__id"])


class CitingBatchTests(unittest.TestCase):
    def test_batches_stay_under_the_paging_limit(self):
        tc = {f"pub.{i}": 20_000 for i in range(5)} | {"pub.big": 60_000}
        batches, too_big = V.citing_batches(list(tc), tc)
        self.assertEqual(too_big, ["pub.big"])
        self.assertTrue(all(sum(tc[i] for i in b) <= V.CITING_BATCH_CITATIONS for b in batches))

    def test_pull_maps_each_citer_to_the_versions_it_cites(self):
        class FakeApi:
            def query(self, dsl):
                return {"publications": [{"id": "c1", "reference_ids": ["pub.1", "pub.2", "x"]},
                                         {"id": "c2", "reference_ids": ["pub.2"]}],
                        "_stats": {"total_count": 2}}
        out, too_big = V.pull_citing_ids(FakeApi(), ["pub.1", "pub.2"], {"pub.1": 1, "pub.2": 2}, log=lambda *_: None)
        self.assertEqual(out, {"pub.1": {"c1"}, "pub.2": {"c1", "c2"}})
        self.assertEqual(too_big, [])


ARCHIVE = (ROOT / "data" / "archive" / "20261125-215259_corpus-2026-06-09" / "showcase" / "showcase+"
           / "showcase_plus_all_endpoints_wide.parquet")   # the 2026-10-13 corpus the notebook ran on
NOTEBOOK_PAIRS = ROOT / "output" / "tables" / "data_check" / "preprint_sensitivity" / "preprint_published_pairs.csv"


@unittest.skipUnless(ARCHIVE.is_file() and NOTEBOOK_PAIRS.is_file(), "needs the 2026-10-13 corpus and the notebook's pairs")
class NotebookParityTest(unittest.TestCase):
    def test_notebook_rules_reproduce_the_notebook_pairs(self):
        corpus = pd.read_parquet(ARCHIVE, columns=list(V.ATTRIBUTE_COLUMNS))
        edges = V.find_pairs(V.record_attributes(corpus), V.Rules.notebook())
        notebook = pd.read_csv(NOTEBOOK_PAIRS)
        tiers = {"T1_dimensions_link": "D2_resulting_doi", "T2_title_exact": "D3_title_exact",
                 "T3_title_fuzzy": "D3_title_fuzzy"}
        mine = set(zip(edges["id_a"], edges["id_b"], edges["rule"]))
        theirs = set(zip(notebook["preprint_id"], notebook["published_id"], notebook["tier"].map(tiers)))
        self.assertEqual(mine, theirs)


if __name__ == "__main__":
    unittest.main()
