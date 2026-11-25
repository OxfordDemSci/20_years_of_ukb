"""Full texts of the policy documents that cite UK Biobank (data-creation stage 09).

WHY
---
The corpus's `policy_documents__*` block says *that* a policy document cites a UK Biobank
paper; only the document's text says *where* and *for what*. Every record carries a
`linkout` (the publisher's PDF or landing page), and none needs an API key.

ONE IMPLEMENTATION, TWO CALLERS
-------------------------------
* `src/data_creation/09_policy_fulltext/policy_fulltext.py` — the stage, run right after
  the endpoints (01) by `run_data_creation.py`. The normal path.
* `ensure_policy_fulltexts()` — the analysis notebooks' fallback: it reads the manifest
  and fetches only the records not yet on disk, printing how many and when, so a text's
  retrieval date is always on record whichever path fetched it.

THE CACHE IS KEPT ACROSS RUNS (`P.POLICY_FULLTEXT`, not in `P.DATA_CREATION_OUTPUTS`).
A published document does not change, so a run fetches new ids, retries failures and
re-fetches a record only if its `linkout` changed.

LAYOUT
------
    fulltext/raw/<id>.pdf|.html   the bytes as served
    fulltext/text/<id>.txt        extracted text, pages separated by form feeds (\\f)
    fulltext/manifest.jsonl       one JSON row per attempt; the LAST row per id is current

Two passes: `fetch` (download) and `extract` (text), so a machine without a PDF extractor
still caches the files and extracts later. Extraction uses PyMuPDF if installed, else the
`mutool` CLI (the same library), else records `no_extractor`.

Politeness: a generic research user agent (no personal details), robots.txt honoured, one
request at a time per host with a delay, a few hosts in parallel.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import threading
import time
import urllib.robotparser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd

from utils import shared_paths as P

USER_AGENT = "Mozilla/5.0 (compatible; policy-fulltext-fetcher/1.0; academic research use)"
DELAY = 1.5                 # seconds between two requests to one host
TIMEOUT = 90                # seconds per request
MAX_BYTES = 300_000_000     # refuse anything larger
WORKERS = 6                 # hosts fetched in parallel
EXTRACTOR_VERSION = 1       # bump to force re-extraction of every text

#: Download outcomes that leave a file on disk.
FETCHED = {"downloaded"}
#: Outcomes worth retrying on the next run.
RETRY = {"http_error", "timeout", "error", "blocked"}
#: Extraction thresholds: below THIN chars a text is a landing page or a stub; a PDF
#: averaging under OCR_CHARS_PER_PAGE characters a page is a scan.
THIN = 2000
OCR_CHARS_PER_PAGE = 100

_LOCK = threading.Lock()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_name(policy_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(policy_id))


# =============================================================================
# Targets and manifest
# =============================================================================
def policy_targets(source: Path | None = None) -> pd.DataFrame:
    """Every policy record in the corpus block (all years): id, linkout, title, publisher, year."""
    from utils.data_analysis_04_non_academic_sources import endpoint_frame

    raw = endpoint_frame("policy_documents", P.POLICY_CSV, source=source)

    def _publisher(value):
        if isinstance(value, str) and value[:1] == "{":
            value = json.loads(value)
        return value.get("name") if isinstance(value, dict) else None

    out = pd.DataFrame({"id": raw["id"].astype(str), "linkout": raw["linkout"],
                        "title": raw["title"], "publisher": raw["publisher_org"].map(_publisher),
                        "year": raw["year"]})
    return out.drop_duplicates("id").reset_index(drop=True)


def manifest_path(cache: Path) -> Path:
    return Path(cache) / "manifest.jsonl"


def read_manifest(cache: Path = P.POLICY_FULLTEXT) -> pd.DataFrame:
    """The current row per id (the last one written)."""
    path = manifest_path(cache)
    if not path.exists():
        return pd.DataFrame(columns=["id", "status", "extract_status"])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    frame = pd.DataFrame(rows)
    return frame.drop_duplicates("id", keep="last").reset_index(drop=True)


def append_manifest(cache: Path, row: dict) -> None:
    path = manifest_path(cache)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def todo(targets: pd.DataFrame, manifest: pd.DataFrame, cache: Path, retry_failed: bool = True) -> pd.DataFrame:
    """Targets that need a download: never fetched, file missing, linkout changed, or (with
    `retry_failed`) a retryable failure last time."""
    current = manifest.set_index("id") if len(manifest) else pd.DataFrame()
    need = []
    for rec in targets.itertuples(index=False):
        if rec.id not in current.index:
            need.append(True)
            continue
        row = current.loc[rec.id]
        if row.get("linkout") != rec.linkout:
            need.append(True)
        elif row.get("status") in FETCHED:
            need.append(not (Path(cache) / str(row.get("raw_path"))).exists())
        else:
            need.append(retry_failed and row.get("status") in RETRY)
    return targets.loc[need].reset_index(drop=True)


# =============================================================================
# Download
# =============================================================================
class Robots:
    """robots.txt per host, fetched once; an unreadable robots.txt allows."""

    def __init__(self, session):
        self.session, self.cache = session, {}

    def allowed(self, url: str) -> bool:
        parts = urlparse(url)
        base = f"{parts.scheme}://{parts.netloc}"
        if base not in self.cache:
            parser = urllib.robotparser.RobotFileParser()
            try:
                resp = self.session.get(base + "/robots.txt", timeout=20)
                parser.parse(resp.text.splitlines() if resp.status_code == 200 else [])
            except Exception:
                parser.parse([])
            self.cache[base] = parser
        return self.cache[base].can_fetch(USER_AGENT, url)


def sniff_kind(body: bytes, content_type: str) -> str:
    head = body[:1024].lstrip().lower()
    if body[:5] == b"%PDF-":
        return "pdf"
    if head.startswith((b"<!doctype html", b"<html")) or "html" in (content_type or "").lower():
        return "html"
    return "other"


def pdf_link_in_page(html: bytes, base_url: str) -> str | None:
    """The first link on an HTML landing page that points at a PDF (one hop only)."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if re.search(r"\.pdf($|\?)", href, re.I):
            return urljoin(base_url, href)
    return None


def _get(session, url: str, timeout: int, max_bytes: int):
    resp = session.get(url, timeout=timeout, stream=True, allow_redirects=True)
    chunks, size = [], 0
    for chunk in resp.iter_content(1 << 16):
        size += len(chunk)
        if size > max_bytes:
            resp.close()
            raise ValueError("too_large")
        chunks.append(chunk)
    return resp, b"".join(chunks)


def download_one(session, rec, cache: Path, robots: Robots | None = None,
                 timeout: int = TIMEOUT, max_bytes: int = MAX_BYTES) -> dict:
    """Fetch one record's linkout; follow one hop from an HTML landing page to its PDF."""
    row = {"id": rec.id, "linkout": rec.linkout, "retrieved_at": now(), "status": None,
           "http_status": None, "final_url": None, "content_type": None, "followed_pdf": None,
           "kind": None, "bytes": None, "sha256": None, "raw_path": None, "error": None}
    url = rec.linkout if isinstance(rec.linkout, str) else ""
    if not url.startswith("http"):
        return {**row, "status": "error", "error": "no linkout"}
    if robots is not None and not robots.allowed(url):
        return {**row, "status": "blocked", "error": "robots.txt disallows"}
    try:
        resp, body = _get(session, url, timeout, max_bytes)
        row.update(http_status=resp.status_code, final_url=resp.url,
                   content_type=resp.headers.get("content-type", ""))
        if resp.status_code in (401, 403, 429):
            return {**row, "status": "blocked", "error": f"HTTP {resp.status_code}"}
        if resp.status_code >= 400:
            return {**row, "status": "http_error", "error": f"HTTP {resp.status_code}"}
        kind = sniff_kind(body, row["content_type"])
        if kind == "html":
            pdf = pdf_link_in_page(body, resp.url)
            if pdf and (robots is None or robots.allowed(pdf)):
                try:
                    resp2, body2 = _get(session, pdf, timeout, max_bytes)
                    if resp2.status_code < 400 and sniff_kind(body2, resp2.headers.get("content-type", "")) == "pdf":
                        row["followed_pdf"], body, kind = pdf, body2, "pdf"
                except Exception:  # keep the landing page
                    pass
        ext = {"pdf": "pdf", "html": "html"}.get(kind, "bin")
        rel = f"raw/{safe_name(rec.id)}.{ext}"
        dest = Path(cache) / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        return {**row, "status": "downloaded", "kind": kind, "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(), "raw_path": rel}
    except ValueError as exc:
        return {**row, "status": "too_large" if str(exc) == "too_large" else "error", "error": str(exc)}
    except Exception as exc:  # requests' exceptions, without importing requests here
        name = type(exc).__name__
        return {**row, "status": "timeout" if "Timeout" in name else "error", "error": f"{name}: {exc}"[:300]}


def make_session():
    import requests

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.5"})
    return session


def fetch(targets: pd.DataFrame, cache: Path = P.POLICY_FULLTEXT, *, session_factory=make_session,
          workers: int = WORKERS, delay: float = DELAY, respect_robots: bool = True,
          log=print) -> pd.DataFrame:
    """Download every target, hosts in parallel, one request at a time per host."""
    cache = Path(cache)
    hosts: dict[str, list] = {}
    for rec in targets.itertuples(index=False):
        hosts.setdefault(urlparse(str(rec.linkout)).netloc, []).append(rec)
    done = {"n": 0}

    def _host(recs):
        session = session_factory()
        robots = Robots(session) if respect_robots else None
        rows = []
        for i, rec in enumerate(recs):
            if i:
                time.sleep(delay)
            row = download_one(session, rec, cache, robots)
            append_manifest(cache, row)
            rows.append(row)
            with _LOCK:
                done["n"] += 1
                if done["n"] % 25 == 0 or done["n"] == len(targets):
                    log(f"  fetched {done['n']}/{len(targets)}")
        return rows

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(hosts) or 1))) as pool:
        results = [r for rows in pool.map(_host, hosts.values()) for r in rows]
    return pd.DataFrame(results)


# =============================================================================
# Extraction
# =============================================================================
def mutool_path() -> str | None:
    found = shutil.which("mutool")
    if found:
        return found
    for candidate in (Path.home() / "miniforge3" / "bin" / "mutool", Path("/opt/homebrew/bin/mutool")):
        if candidate.exists():
            return str(candidate)
    return None


def pdf_pages(path: Path) -> tuple[list[str], str]:
    """Page texts and the extractor used ('pymupdf', 'mutool'); raises if neither exists."""
    try:
        import fitz  # PyMuPDF

        with fitz.open(path) as doc:
            return [page.get_text() for page in doc], "pymupdf"
    except ImportError:
        pass
    tool = mutool_path()
    if tool is None:
        raise FileNotFoundError("no_extractor")
    out = subprocess.run([tool, "draw", "-q", "-F", "txt", "-o", "-", str(path)],
                         capture_output=True, timeout=600)
    text = out.stdout.decode("utf-8", errors="replace")
    pages = text.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    return pages, "mutool"


def html_text(path: Path) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(Path(path).read_bytes(), "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "form"]):
        tag.decompose()
    text = soup.get_text("\n")
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def _norm_title(title) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(title or "").lower()).strip()


def title_found(text: str, title) -> bool:
    """The record's title (first eight words) appears in the text: the check that the file
    is the document and not a landing page, a cover or something else at that URL."""
    words = _norm_title(title).split()[:8]
    if len(words) < 3:
        return False
    return " ".join(words) in _norm_title(text)


def extract_one(row: dict, cache: Path, title=None) -> dict:
    cache = Path(cache)
    raw = cache / str(row["raw_path"])
    out = {"text_path": None, "pages": None, "n_chars": None, "extractor": None,
           "extract_status": None, "title_found": None, "extractor_version": EXTRACTOR_VERSION}
    try:
        if row.get("kind") == "pdf":
            pages, extractor = pdf_pages(raw)
        elif row.get("kind") == "html":
            pages, extractor = [html_text(raw)], "bs4"
        else:
            return {**out, "extract_status": "unsupported"}
    except FileNotFoundError as exc:
        return {**out, "extract_status": "no_extractor" if str(exc) == "no_extractor" else "missing_file"}
    except Exception as exc:
        return {**out, "extract_status": "extract_error", "extract_error": f"{type(exc).__name__}: {exc}"[:300]}
    text = "\f".join(pages)
    rel = f"text/{safe_name(row['id'])}.txt"
    dest = cache / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    n_chars = len(text.strip())
    if row.get("kind") == "pdf" and pages and n_chars / len(pages) < OCR_CHARS_PER_PAGE:
        status = "needs_ocr"
    elif n_chars < THIN:
        status = "thin"
    else:
        status = "ok"
    return {**out, "text_path": rel, "pages": len(pages), "n_chars": n_chars, "extractor": extractor,
            "extract_status": status, "title_found": title_found(text, title)}


def extract(cache: Path = P.POLICY_FULLTEXT, targets: pd.DataFrame | None = None,
            force: bool = False, log=print) -> pd.DataFrame:
    """Extract text for every downloaded record whose text is missing or out of date."""
    cache = Path(cache)
    manifest = read_manifest(cache)
    if not len(manifest):
        return manifest
    titles = targets.set_index("id")["title"] if targets is not None else pd.Series(dtype=object)
    n = 0
    for row in manifest.to_dict("records"):
        if row.get("status") not in FETCHED:
            continue
        current = (row.get("extractor_version") == EXTRACTOR_VERSION
                   and row.get("extract_status") not in (None, "no_extractor", "extract_error")
                   and row.get("text_path") and (cache / str(row["text_path"])).exists())
        if current and not force:
            continue
        append_manifest(cache, {**row, **extract_one(row, cache, titles.get(row["id"]))})
        n += 1
    log(f"  extracted {n} text(s)")
    return read_manifest(cache)


# =============================================================================
# The two entry points
# =============================================================================
def run_stage(source: Path | None = None, cache: Path = P.POLICY_FULLTEXT, *, download: bool = True,
              retry_failed: bool = True, limit: int | None = None, log=print, **fetch_kw) -> pd.DataFrame:
    """Stage 09: fetch what is missing, then extract. Returns the current manifest."""
    targets = policy_targets(source)
    need = todo(targets, read_manifest(cache), cache, retry_failed)
    if limit is not None:
        need = need.head(limit)
    log(f"policy records: {len(targets):,}; to fetch: {len(need):,}"
        + ("" if download else " (download disabled: extraction only)"))
    if download and len(need):
        fetch(need, cache, log=log, **fetch_kw)
    return extract(cache, targets, log=log)


def ensure_policy_fulltexts(targets: pd.DataFrame | None = None, cache: Path = P.POLICY_FULLTEXT,
                            download: bool = True, log=print) -> pd.DataFrame:
    """The notebooks' fallback: the manifest, fetching only records not yet on disk.

    Stage 09 is the normal path. When this has to fetch, it says how many records and the
    manifest records when, so a notebook run never changes its inputs silently."""
    targets = policy_targets() if targets is None else targets
    need = todo(targets, read_manifest(cache), cache, retry_failed=False)
    if len(need):
        if download:
            log(f"!! {len(need)} policy full text(s) not on disk: fetching them NOW "
                f"({now()}); stage 09 of run_data_creation.py is the normal path")
            fetch(need, cache, log=log)
        else:
            log(f"!! {len(need)} policy full text(s) not on disk; download disabled")
    manifest = extract(cache, targets, log=log)
    return targets.merge(manifest.drop(columns=["linkout"], errors="ignore"), on="id", how="left")


def load_text(policy_id: str, cache: Path = P.POLICY_FULLTEXT) -> str | None:
    path = Path(cache) / "text" / f"{safe_name(policy_id)}.txt"
    return path.read_text(encoding="utf-8") if path.exists() else None
