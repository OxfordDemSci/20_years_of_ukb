"""Offline tests for policy full-text fetching (stage 09) and Layer-1 passage location.

No network: a fake session serves canned responses; extraction is exercised on HTML and,
where an extractor exists, on a PDF written by mutool itself."""

import json
import shutil
import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest

from utils import data_analysis_04_non_academic_policy_passages as L1
from utils import data_creation_policy_fulltext as FT
from utils import shared_paths as P


# ---------------------------------------------------------------- fake HTTP
class FakeResponse:
    def __init__(self, url, status=200, body=b"", ctype="application/pdf"):
        self.url, self.status_code, self._body = url, status, body
        self.headers = {"content-type": ctype}
        self.text = body.decode("utf-8", "replace")

    def iter_content(self, size):
        for i in range(0, len(self._body), size):
            yield self._body[i:i + size]

    def close(self):
        pass


class FakeSession:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, **kw):
        self.calls.append(url)
        if url.endswith("/robots.txt"):
            return FakeResponse(url, 404, b"", "text/plain")
        route = self.routes.get(url)
        if isinstance(route, Exception):
            raise route
        return route if route is not None else FakeResponse(url, 404, b"", "text/html")


PDF = b"%PDF-1.4 fake"
LANDING = (b"<!doctype html><html><body><h1>Report</h1>"
           b"<a href='/files/report.pdf'>Download PDF</a></body></html>")


def _rec(i, url):
    return SimpleNamespace(id=f"policy.{i}", linkout=url)


def test_download_pdf_landing_page_hop_and_failures(tmp_path):
    routes = {
        "https://a.org/doc.pdf": FakeResponse("https://a.org/doc.pdf", 200, PDF),
        "https://b.org/page": FakeResponse("https://b.org/page", 200, LANDING, "text/html"),
        "https://b.org/files/report.pdf": FakeResponse("https://b.org/files/report.pdf", 200, PDF),
        "https://c.org/x": FakeResponse("https://c.org/x", 403, b"no"),
        "https://d.org/y": FakeResponse("https://d.org/y", 500, b"err"),
    }
    s = FakeSession(routes)
    ok = FT.download_one(s, _rec(1, "https://a.org/doc.pdf"), tmp_path)
    assert ok["status"] == "downloaded" and ok["kind"] == "pdf"
    assert (tmp_path / ok["raw_path"]).read_bytes() == PDF and len(ok["sha256"]) == 64
    hop = FT.download_one(s, _rec(2, "https://b.org/page"), tmp_path)
    assert hop["kind"] == "pdf" and hop["followed_pdf"] == "https://b.org/files/report.pdf"
    assert FT.download_one(s, _rec(3, "https://c.org/x"), tmp_path)["status"] == "blocked"
    assert FT.download_one(s, _rec(4, "https://d.org/y"), tmp_path)["status"] == "http_error"
    assert FT.download_one(s, _rec(5, None), tmp_path)["status"] == "error"


def test_download_timeout_and_size_cap(tmp_path):
    class ReadTimeout(Exception):
        pass

    s = FakeSession({"https://t.org/a": ReadTimeout("slow"),
                     "https://t.org/big": FakeResponse("https://t.org/big", 200, b"%PDF-" + b"x" * 100)})
    assert FT.download_one(s, _rec(1, "https://t.org/a"), tmp_path)["status"] == "timeout"
    assert FT.download_one(s, _rec(2, "https://t.org/big"), tmp_path, max_bytes=50)["status"] == "too_large"


def test_robots_disallow_is_honoured(tmp_path):
    class RobotsSession(FakeSession):
        def get(self, url, **kw):
            if url.endswith("/robots.txt"):
                return FakeResponse(url, 200, b"User-agent: *\nDisallow: /private/", "text/plain")
            return super().get(url, **kw)

    s = RobotsSession({})
    row = FT.download_one(s, _rec(1, "https://r.org/private/doc.pdf"), tmp_path, FT.Robots(s))
    assert row["status"] == "blocked" and "robots" in row["error"]
    assert "https://r.org/private/doc.pdf" not in s.calls


def test_fetch_writes_manifest_and_todo_skips_what_is_cached(tmp_path):
    targets = pd.DataFrame({"id": ["p1", "p2", "p3"],
                            "linkout": ["https://a.org/1.pdf", "https://a.org/2.pdf", "https://b.org/3.pdf"],
                            "title": ["t1", "t2", "t3"]})
    routes = {u: FakeResponse(u, 200, PDF) for u in targets.linkout[:2]}
    routes["https://b.org/3.pdf"] = FakeResponse("https://b.org/3.pdf", 503, b"")
    FT.fetch(targets, tmp_path, session_factory=lambda: FakeSession(routes), delay=0, log=lambda *_: None)
    man = FT.read_manifest(tmp_path).set_index("id")
    assert man.loc["p1", "status"] == "downloaded" and man.loc["p3", "status"] == "http_error"
    # cached ok -> skipped; failure retried only when asked; changed linkout -> refetched
    assert FT.todo(targets, FT.read_manifest(tmp_path), tmp_path).id.tolist() == ["p3"]
    assert FT.todo(targets, FT.read_manifest(tmp_path), tmp_path, retry_failed=False).empty
    moved = targets.assign(linkout=["https://a.org/NEW.pdf", "https://a.org/2.pdf", "https://b.org/3.pdf"])
    assert FT.todo(moved, FT.read_manifest(tmp_path), tmp_path, retry_failed=False).id.tolist() == ["p1"]
    # a deleted file is fetched again
    (tmp_path / man.loc["p2", "raw_path"]).unlink()
    assert "p2" in FT.todo(targets, FT.read_manifest(tmp_path), tmp_path).id.tolist()


def test_extract_html_statuses_and_title_check(tmp_path):
    body = "<html><body><script>x()</script><h1>Healthy ageing in Scotland: a strategy</h1>" \
           + "<p>" + "Words about policy. " * 200 + "</p></body></html>"
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "p1.html").write_text(body)
    (tmp_path / "raw" / "p2.html").write_text("<html><body>Cookie banner</body></html>")
    for pid in ("p1", "p2"):
        FT.append_manifest(tmp_path, {"id": pid, "status": "downloaded", "kind": "html",
                                      "raw_path": f"raw/{pid}.html", "linkout": "u"})
    targets = pd.DataFrame({"id": ["p1", "p2"], "title": ["Healthy ageing in Scotland: a strategy", "Other"]})
    man = FT.extract(tmp_path, targets, log=lambda *_: None).set_index("id")
    assert man.loc["p1", "extract_status"] == "ok" and bool(man.loc["p1", "title_found"])
    assert "x()" not in FT.load_text("p1", tmp_path)
    assert man.loc["p2", "extract_status"] == "thin"
    # current texts are not re-extracted
    before = len(FT.manifest_path(tmp_path).read_text().splitlines())
    FT.extract(tmp_path, targets, log=lambda *_: None)
    assert len(FT.manifest_path(tmp_path).read_text().splitlines()) == before


@pytest.mark.skipif(FT.mutool_path() is None, reason="no PDF extractor on this machine")
def test_extract_pdf_pages(tmp_path):
    src = tmp_path / "in.txt"
    src.write_text("First page about UK Biobank and alcohol.")
    pdf = tmp_path / "raw" / "p.pdf"
    pdf.parent.mkdir()
    # mutool can build a PDF from a page-description script
    script = tmp_path / "page.txt"
    script.write_text("%%MediaBox 0 0 300 200\nBT /F1 12 Tf 20 100 Td (Alcohol and UK Biobank) Tj ET\n"
                      "%%Font F1 Helvetica\n")
    res = subprocess.run([FT.mutool_path(), "create", "-o", str(pdf), str(script)], capture_output=True)
    if res.returncode != 0 or not pdf.exists():
        pytest.skip("mutool create unavailable")
    pages, extractor = FT.pdf_pages(pdf)
    assert len(pages) == 1 and "UK Biobank" in pages[0] and extractor in ("pymupdf", "mutool")


def test_fulltext_cache_is_never_archived():
    assert P.POLICY_FULLTEXT not in P.DATA_CREATION_OUTPUTS
    assert all(P.POLICY_FULLTEXT != p and P.POLICY_FULLTEXT not in p.parents
               for p in P.DATA_CREATION_OUTPUTS)


# ---------------------------------------------------------------- Layer 1
PAPER = {"doi": "10.1136/oemed-2020-106731", "surname": "Mutambudzi", "year": 2020,
         "title": "Occupation and risk of severe COVID-19: prospective cohort study of 120 075 UK Biobank participants"}

FILLER = "The section reviews further considerations for workplace policy and its implementation. " * 12

NUMBERED = (
    "Executive summary.\f Healthcare workers had a sevenfold higher risk of severe disease [3, 12-14]. "
    "Employers must assess exposure. Other text [2]. " + FILLER + "\f References\n"
    "11. Smith J. Something else. 2019.\n"
    "12. Mutambudzi M, Niedzwiedz C, Macdonald EB, et al. Occupation and risk of se-\nvere COVID-19: "
    "prospective cohort study of 120 075 UK Biobank participants. Occup Environ Med 2020.\n"
)
AUTHOR_YEAR = (
    "Background. Essential workers faced higher risk (Mutambudzi et al., 2020). "
    "The committee therefore recommends priority access. " + FILLER + "\f"
    "References. Mutambudzi, M. et al. (2020) Occupation and risk of severe COVID-19: prospective cohort "
    "study of 120 075 UK Biobank participants. doi:10.1136/oemed-2020-106731"
)


def test_locate_numbered_style():
    out = L1.locate(NUMBERED, PAPER)
    assert out["ref_found"] and out["ref_method"] == "title10" and out["ref_number"] == 12
    assert out["method"] == "numbered" and out["n_numbered"] == 1
    assert out["passages"][0]["page"] == 2 and "sevenfold" in out["passages"][0]["text"]


def test_locate_author_year_style_ignores_the_reference_entry():
    out = L1.locate(AUTHOR_YEAR, PAPER)
    assert out["ref_method"] == "doi" and out["method"] == "author_year"
    assert out["n_author_year"] == 1            # the entry's own "Mutambudzi ... (2020)" is excluded
    assert "recommends" in out["passages"][0]["text"] and out["passages"][0]["page"] == 1


def test_locate_keyword_fallback_and_none():
    text = ("Section 4. In a large UK Biobank cohort, occupation was linked to severe COVID-19 among "
            "participants working in healthcare. " * 3)
    out = L1.locate(text, {**PAPER, "doi": None, "surname": None})
    assert out["method"] == "keyword" and out["n_passages"] >= 1 and not out["ref_found"]
    assert L1.locate("Nothing relevant here at all.", PAPER)["method"] == "none"


def test_superscript_style_and_year_is_not_a_reference_number():
    text = ("Healthcare workers had higher risk of severe COVID-19.12,13 SARS-CoV-2 spread in wards. "
            + FILLER + "\f References 12. Mutambudzi M, et al. Occupation and risk of severe COVID-19: "
            "prospective cohort study of 120 075 UK Biobank participants. 2020.")
    out = L1.locate(text, {**PAPER, "doi": None})
    assert out["ref_number"] == 12 and out["method"] == "superscript" and out["n_superscript"] == 1
    assert "COVID-19.12" in out["passages"][0]["text"]
    # an author-year document: a stray number before the entry must not trigger superscripts
    ay = ("Workers faced risk (Mutambudzi et al., 2020). Table: affected 2.12 million. " + FILLER
          + "\f 12. Mutambudzi M, et al. (2020) Occupation and risk of severe COVID-19: "
          "prospective cohort study of 120 075 UK Biobank participants.")
    out = L1.locate(ay, {**PAPER, "doi": None})
    assert out["method"] == "author_year" and out["n_superscript"] == 0
    low = L1._lower("smith j, jones k. 2016. occupation and risk")
    assert L1.reference_number(low, low.index("occupation")) is None


def test_bracket_ranges_expand():
    assert L1._expand("3, 12-14") == {3, 12, 13, 14}
    assert L1._expand("10–12; 20") == {10, 11, 12, 20}
    assert L1._expand("1-500") == set()          # implausible range ignored


def test_folding_keeps_positions():
    text = "Café İstanbul Müller (2020)"
    low = L1._lower(text)
    assert len(low) == len(text) and "muller" in low
    pos = L1.author_year_markers(low, "Müller", 2020)
    assert pos and text[pos[0]:pos[0] + 6] == "Müller"


def test_locate_all_and_mentions():
    links = pd.DataFrame({"policy_id": ["d1", "d1", "d2"], "paper_id": ["p", "p", "p"]})
    meta = pd.DataFrame([{"id": "p", **PAPER}])
    out = L1.locate_all(links, {"d1": AUTHOR_YEAR}, meta)
    assert len(out) == 1 and out.loc[0, "method"] == "author_year"   # d2 has no text
    assert L1.ukb_mentions(AUTHOR_YEAR) == 1 and L1.ukb_mentions("UKBiobank and UK Biobank") == 2
