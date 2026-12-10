#!/usr/bin/env python3
"""
Download and update EU court case law (CJEU, General Court, Civil Service Tribunal)
via the EU Publications Office SPARQL endpoint and Cellar REST API.

Scope: CELEX Sector 6 decisions with an ECLI (judgments, orders, Advocate General
opinions, Court opinions, rulings), excluding duplicate summary/abstract cards
(_INF, _SUM, _RES).

Uses only the Python standard library. Both `fetch` and `update` are safe to
interrupt and rerun.

Usage:
    python3 eurlex/sync.py fetch  [--data-dir PATH] [--lang eng] [--workers 6] [--rate 6]
    python3 eurlex/sync.py update [--data-dir PATH]
    python3 eurlex/sync.py status [--data-dir PATH]
"""

import argparse
import concurrent.futures
import gzip
import json
import os
import re
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

SPARQL_ENDPOINT = "https://publications.europa.eu/webapi/rdf/sparql"
CELLAR_CELEX_URL = "https://publications.europa.eu/resource/celex/{celex}"
USER_AGENT = "dutch-law-data/1.0 (EU Publications Office Cellar sync)"
ACCEPT_HTML = (
    "application/xhtml+xml, text/html;q=0.9, "
    "text/html;type=simplified;q=0.8, application/xhtml+xml;type=simplified;q=0.8"
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_WORKERS = 6
DEFAULT_RATE = 6.0  # requests/sec across all workers
MAX_RETRIES = 5

EU_LANGUAGES = [
    "eng", "nld", "fra", "deu", "spa", "ita", "pol", "por",
    "ces", "ron", "ell", "hun", "swe", "bul", "dan", "fin",
    "slk", "hrv", "lit", "slv", "lav", "est", "gle", "mlt",
]

LICENSE_NAME = "EU Publications Office / CURIA Open Reuse (source acknowledgement required)"
LICENSE_URL = "https://eur-lex.europa.eu/content/legal-notice/legal-notice.html"
ATTRIBUTION = "European Union (https://eur-lex.europa.eu / https://curia.europa.eu)"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_accept_language(primary: str) -> str:
    primary = primary.lower().strip()
    ordered = [primary] + [lang for lang in EU_LANGUAGES if lang != primary]
    parts = [ordered[0]]
    q = 0.95
    for lang in ordered[1:]:
        parts.append(f"{lang};q={q:.2f}")
        q = max(0.05, round(q - 0.04, 2))
    return ", ".join(parts)


class RateLimiter:
    def __init__(self, rate_per_sec: float):
        self.min_interval = 1.0 / rate_per_sec if rate_per_sec > 0 else 0.0
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            if now < self._next_slot:
                delay = self._next_slot - now
                self._next_slot += self.min_interval
            else:
                delay = 0.0
                self._next_slot = now + self.min_interval
        if delay > 0:
            time.sleep(delay)


def sparql_query(query: str, timeout: int = 120) -> list[dict]:
    body = urllib.parse.urlencode({"query": query}).encode("utf-8")
    backoff = 3.0
    for attempt in range(1, MAX_RETRIES + 1):
        req = urllib.request.Request(
            SPARQL_ENDPOINT,
            data=body,
            method="POST",
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/sparql-results+json",
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept-Encoding": "gzip",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8"))["results"]["bindings"]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            if attempt == MAX_RETRIES:
                raise
            print(f"SPARQL error ({exc}); retrying in {backoff:.1f}s ({attempt}/{MAX_RETRIES})", file=sys.stderr)
            time.sleep(backoff)
            backoff = min(backoff * 2, 60.0)
    raise RuntimeError("SPARQL retries exhausted")


def init_db(data_dir: Path) -> sqlite3.Connection:
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "cases").mkdir(exist_ok=True)
    conn = sqlite3.connect(data_dir / "index.sqlite")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS catalog_years (
            year_key TEXT PRIMARY KEY,
            row_count INTEGER NOT NULL,
            indexed_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS cases (
            celex TEXT PRIMARY KEY,
            ecli TEXT,
            court TEXT,
            doc_type TEXT,
            resource_type TEXT,
            decision_date TEXT,
            origin_country TEXT,
            cellar_uri TEXT,
            modified_at TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            http_status INTEGER,
            content_type TEXT,
            content_lang TEXT,
            content_bytes INTEGER,
            etag TEXT,
            file_path TEXT,
            attempts INTEGER NOT NULL DEFAULT 0,
            error TEXT,
            fetched_at TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_cases_status ON cases(status);
        CREATE INDEX IF NOT EXISTS idx_cases_ecli ON cases(ecli);
        CREATE INDEX IF NOT EXISTS idx_cases_court ON cases(court);
        CREATE INDEX IF NOT EXISTS idx_cases_date ON cases(decision_date);
        """
    )
    conn.executemany(
        "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
        [
            ("source", "EUR-Lex / Publications Office Cellar (EU Court Case Law)"),
            ("source_url", "https://publications.europa.eu"),
            ("license", LICENSE_NAME),
            ("license_url", LICENSE_URL),
            ("attribution", ATTRIBUTION),
        ],
    )
    conn.commit()
    return conn


def preferred_language(conn: sqlite3.Connection, requested: str | None) -> str:
    """A copy keeps the language it was first fetched in unless --lang says otherwise."""
    if requested is None:
        row = conn.execute("SELECT value FROM meta WHERE key = 'preferred_language'").fetchone()
        requested = row[0] if row else "eng"
    set_meta(conn, "preferred_language", requested)
    conn.commit()
    return requested


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))


def court_from_ecli(ecli: str | None) -> str | None:
    if not ecli:
        return None
    parts = ecli.split(":")
    if len(parts) >= 3:
        code = parts[2]
        return {"C": "CJEU", "T": "General Court", "F": "Civil Service Tribunal"}.get(code, code)
    return None


def doc_type_from_celex(celex: str) -> str | None:
    m = re.match(r"^6\d{4}([A-Z]{2})", celex)
    return m.group(1) if m else None


def case_relpath(celex: str) -> str:
    year = celex[1:5] if len(celex) >= 5 and celex[1:5].isdigit() else "other"
    safe = re.sub(r'[<>:"/\\|?*]', "_", celex)
    return f"cases/{year}/{safe}.html"


def parse_sparql_rows(bindings: list[dict]) -> list[tuple]:
    rows = []
    for b in bindings:
        celex = b.get("celex", {}).get("value", "").strip()
        if not celex:
            continue
        ecli = b.get("ecli", {}).get("value")
        date = b.get("date", {}).get("value")
        mod = b.get("mod", {}).get("value")
        origin = b.get("origin", {}).get("value")
        if origin and "/" in origin:
            origin = origin.rsplit("/", 1)[-1]
        rtype = b.get("rtype", {}).get("value")
        if rtype and "/" in rtype:
            rtype = rtype.rsplit("/", 1)[-1]
        work = b.get("work", {}).get("value")
        rows.append(
            (
                celex,
                ecli,
                court_from_ecli(ecli),
                doc_type_from_celex(celex),
                rtype,
                date,
                origin,
                work,
                mod,
            )
        )
    return rows


def upsert_cases(conn: sqlite3.Connection, rows: list[tuple], mark_modified_pending: bool) -> int:
    if not rows:
        return 0
    if mark_modified_pending:
        sql = """
            INSERT INTO cases (
                celex, ecli, court, doc_type, resource_type,
                decision_date, origin_country, cellar_uri, modified_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(celex) DO UPDATE SET
                ecli = COALESCE(excluded.ecli, cases.ecli),
                court = COALESCE(excluded.court, cases.court),
                doc_type = COALESCE(excluded.doc_type, cases.doc_type),
                resource_type = COALESCE(excluded.resource_type, cases.resource_type),
                decision_date = COALESCE(excluded.decision_date, cases.decision_date),
                origin_country = COALESCE(excluded.origin_country, cases.origin_country),
                cellar_uri = COALESCE(excluded.cellar_uri, cases.cellar_uri),
                status = CASE
                    WHEN excluded.modified_at IS NOT NULL
                         AND (cases.modified_at IS NULL OR excluded.modified_at > cases.modified_at)
                         AND cases.status != 'pending'
                    THEN 'pending'
                    ELSE cases.status
                END,
                modified_at = COALESCE(excluded.modified_at, cases.modified_at)
        """
    else:
        sql = """
            INSERT INTO cases (
                celex, ecli, court, doc_type, resource_type,
                decision_date, origin_country, cellar_uri, modified_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(celex) DO UPDATE SET
                ecli = COALESCE(excluded.ecli, cases.ecli),
                court = COALESCE(excluded.court, cases.court),
                doc_type = COALESCE(excluded.doc_type, cases.doc_type),
                resource_type = COALESCE(excluded.resource_type, cases.resource_type),
                decision_date = COALESCE(excluded.decision_date, cases.decision_date),
                origin_country = COALESCE(excluded.origin_country, cases.origin_country),
                cellar_uri = COALESCE(excluded.cellar_uri, cases.cellar_uri),
                modified_at = COALESCE(excluded.modified_at, cases.modified_at)
        """
    conn.executemany(sql, rows)
    return len(rows)


def query_source_count(conn: sqlite3.Connection) -> int:
    res = sparql_query(
        """
        PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
        SELECT (COUNT(DISTINCT ?celex) AS ?n) WHERE {
          ?work cdm:case-law_ecli ?ecli .
          ?work cdm:resource_legal_id_celex ?celex .
          FILTER(STRSTARTS(STR(?celex), "6"))
          FILTER(!REGEX(STR(?celex), "_(INF|SUM|RES)$"))
        }
        """
    )
    count = int(res[0]["n"]["value"]) if res else 0
    set_meta(conn, "source_reported_count", str(count))
    conn.commit()
    return count


def index_full_catalog(conn: sqlite3.Connection) -> int:
    """Index all Sector 6 ECLI decisions partitioned by CELEX year (1953..current+1)."""
    source_total = query_source_count(conn)
    print(f"SPARQL reports {source_total} EU court case law documents.", flush=True)

    done_years = {r[0] for r in conn.execute("SELECT year_key FROM catalog_years").fetchall()}
    current_year = datetime.now(timezone.utc).year
    years = [str(y) for y in range(1953, current_year + 2)]
    total_indexed = 0

    for year in years:
        # Always re-check the current and next year on resume; skip finished historical years.
        if year in done_years and int(year) < current_year:
            continue
        prefix = f"6{year}"
        query = f"""
        PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
        PREFIX cmr: <http://publications.europa.eu/ontology/cdm/cmr#>
        SELECT ?celex
               (SAMPLE(?ecli) AS ?ecli)
               (MIN(?date) AS ?date)
               (MAX(?mod) AS ?mod)
               (SAMPLE(?origin) AS ?origin)
               (SAMPLE(?rtype) AS ?rtype)
               (SAMPLE(?work) AS ?work)
        WHERE {{
          ?work cdm:case-law_ecli ?ecli .
          ?work cdm:resource_legal_id_celex ?celex .
          FILTER(STRSTARTS(STR(?celex), "{prefix}"))
          FILTER(!REGEX(STR(?celex), "_(INF|SUM|RES)$"))
          OPTIONAL {{ ?work cdm:work_date_document ?date }}
          OPTIONAL {{ ?work cmr:lastModificationDate ?mod }}
          OPTIONAL {{ ?work cdm:case-law_originates_in_country ?origin }}
          OPTIONAL {{ ?work cdm:work_has_resource-type ?rtype }}
        }}
        GROUP BY ?celex
        ORDER BY ?celex
        """
        rows = parse_sparql_rows(sparql_query(query))
        upsert_cases(conn, rows, mark_modified_pending=False)
        conn.execute(
            "INSERT OR REPLACE INTO catalog_years (year_key, row_count, indexed_at) VALUES (?, ?, ?)",
            (year, len(rows), utc_now()),
        )
        conn.commit()
        total_indexed += len(rows)
        if rows:
            print(f"Indexed CELEX year {year}: {len(rows)} cases", flush=True)

    # Catch-all for any unusual Sector 6 CELEX outside 6[0-9]{4}
    other_rows = parse_sparql_rows(
        sparql_query(
            """
            PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
            PREFIX cmr: <http://publications.europa.eu/ontology/cdm/cmr#>
            SELECT ?celex
                   (SAMPLE(?ecli) AS ?ecli)
                   (MIN(?date) AS ?date)
                   (MAX(?mod) AS ?mod)
                   (SAMPLE(?origin) AS ?origin)
                   (SAMPLE(?rtype) AS ?rtype)
                   (SAMPLE(?work) AS ?work)
            WHERE {
              ?work cdm:case-law_ecli ?ecli .
              ?work cdm:resource_legal_id_celex ?celex .
              FILTER(STRSTARTS(STR(?celex), "6"))
              FILTER(!REGEX(STR(?celex), "^6[0-9]{4}"))
              FILTER(!REGEX(STR(?celex), "_(INF|SUM|RES)$"))
              OPTIONAL { ?work cdm:work_date_document ?date }
              OPTIONAL { ?work cmr:lastModificationDate ?mod }
              OPTIONAL { ?work cdm:case-law_originates_in_country ?origin }
              OPTIONAL { ?work cdm:work_has_resource-type ?rtype }
            }
            GROUP BY ?celex
            """
        )
    )
    if other_rows:
        upsert_cases(conn, other_rows, mark_modified_pending=False)
        total_indexed += len(other_rows)

    set_meta(conn, "last_index_at", utc_now())
    conn.commit()
    local_total = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
    print(f"Catalog complete: {local_total} cases indexed (SPARQL reported {source_total}).", flush=True)
    return local_total


def index_incremental(conn: sqlite3.Connection) -> int:
    """Query SPARQL for cases added or modified since the last sync (with 2-day overlap)."""
    row = conn.execute("SELECT value FROM meta WHERE key = 'last_index_at'").fetchone()
    local_count = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
    if not row or local_count == 0:
        print("No existing catalog found; running full catalog index.", flush=True)
        return index_full_catalog(conn)

    query_source_count(conn)
    last_dt = datetime.strptime(row[0], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    since = (last_dt - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"Checking SPARQL for cases modified since {since}...", flush=True)

    offset = 0
    batch_size = 5000
    total_touched = 0
    while True:
        query = f"""
        PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
        PREFIX cmr: <http://publications.europa.eu/ontology/cdm/cmr#>
        PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
        SELECT ?celex
               (SAMPLE(?ecli) AS ?ecli)
               (MIN(?date) AS ?date)
               (MAX(?mod) AS ?mod)
               (SAMPLE(?origin) AS ?origin)
               (SAMPLE(?rtype) AS ?rtype)
               (SAMPLE(?work) AS ?work)
        WHERE {{
          ?work cdm:case-law_ecli ?ecli .
          ?work cdm:resource_legal_id_celex ?celex .
          ?work cmr:lastModificationDate ?mod .
          FILTER(STRSTARTS(STR(?celex), "6"))
          FILTER(!REGEX(STR(?celex), "_(INF|SUM|RES)$"))
          FILTER(?mod >= "{since}"^^xsd:dateTime)
          OPTIONAL {{ ?work cdm:work_date_document ?date }}
          OPTIONAL {{ ?work cdm:case-law_originates_in_country ?origin }}
          OPTIONAL {{ ?work cdm:work_has_resource-type ?rtype }}
        }}
        GROUP BY ?celex
        ORDER BY ?celex
        OFFSET {offset}
        LIMIT {batch_size}
        """
        rows = parse_sparql_rows(sparql_query(query))
        if not rows:
            break
        upsert_cases(conn, rows, mark_modified_pending=True)
        conn.commit()
        total_touched += len(rows)
        print(f"  Incremental batch: +{len(rows)} cases (total touched: {total_touched})", flush=True)
        if len(rows) < batch_size:
            break
        offset += len(rows)

    set_meta(conn, "last_index_at", utc_now())
    conn.commit()
    return total_touched


def detect_html_lang(body: bytes) -> str | None:
    head = body[:2048].decode("utf-8", errors="ignore")
    for pat in (
        r'<meta[^>]+name=["\']DC\.language["\'][^>]+content=["\']([A-Za-z-]{2,5})["\']',
        r'<html[^>]+lang=["\']([A-Za-z-]{2,5})["\']',
        r"Style_[A-Z0-9_]+_([A-Z]{2})\.css",
    ):
        m = re.search(pat, head, re.IGNORECASE)
        if m:
            return m.group(1).lower()
    return None


def parse_multiple_choice(html_bytes: bytes) -> list[list[tuple[int, str, str]]]:
    """Parse Cellar's HTTP 300 HTML into manifestations of (stream_order, stream_name, url)."""
    text = html_bytes.decode("utf-8", errors="replace")
    manifestations: list[list[tuple[int, str, str]]] = []
    blocks = re.split(r'<li\s+title="manifestation">', text)[1:]
    if not blocks:
        blocks = [text]
    for block in blocks:
        items: list[tuple[int, str, str]] = []
        for idx, item_chunk in enumerate(re.split(r'<li\s+title="item">', block)[1:], 1):
            href_m = re.search(r'href="(https?://[^"]+)"', item_chunk)
            if not href_m:
                continue
            name_m = re.search(r'<li\s+title="stream_name">([^<]*)</li>', item_chunk)
            order_m = re.search(r'<li\s+title="stream_order"[^>]*>(\d+)</li>', item_chunk)
            order = int(order_m.group(1)) if order_m else idx
            name = name_m.group(1).strip() if name_m else f"DOC_{order}"
            items.append((order, name, href_m.group(1)))
        if items:
            items.sort(key=lambda t: (t[0], t[2]))
            manifestations.append(items)
    return manifestations


def choose_manifestation(manifestations: list[list[tuple[int, str, str]]]) -> list[tuple[int, str, str]]:
    """Pick one manifestation from HTTP 300 choices, preferring published ECR editions."""
    for items in manifestations:
        if any(name.upper().startswith("ECR") for _, name, _ in items):
            return items
    return manifestations[0]


def merge_html_streams(streams: list[tuple[str, bytes]]) -> bytes:
    """Combine ordered HTML/XHTML streams of one manifestation into a single HTML document."""
    if len(streams) == 1:
        return streams[0][1]
    base = streams[0][1].decode("utf-8", errors="replace")
    extra_parts: list[str] = []
    for label, raw in streams[1:]:
        part = raw.decode("utf-8", errors="replace")
        body_m = re.search(r"<body\b[^>]*>(.*)</body>", part, re.IGNORECASE | re.DOTALL)
        inner = body_m.group(1) if body_m else part
        safe_label = re.sub(r'[^A-Za-z0-9._-]', "_", label)
        extra_parts.append(f'\n<hr data-cellar-stream="{safe_label}"/>\n{inner}\n')
    joined = "".join(extra_parts)
    close_m = re.search(r"</body\s*>", base, re.IGNORECASE)
    if close_m:
        merged = base[: close_m.start()] + joined + base[close_m.start() :]
    else:
        merged = base + joined
    return merged.encode("utf-8")


def fetch_raw_url(
    url: str,
    headers: dict[str, str],
    limiter: RateLimiter,
    timeout: int = 45,
) -> tuple[int, dict[str, str], bytes]:
    """Fetch a URL once (with retries on transient 429/5xx/network errors). Returns (status, headers, body)."""
    backoff = 2.0
    last_code = 0
    last_hdrs: dict[str, str] = {}
    last_body = b""
    for attempt in range(1, MAX_RETRIES + 1):
        limiter.wait()
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return resp.status, {k.lower(): v for k, v in resp.headers.items()}, raw
        except urllib.error.HTTPError as exc:
            last_code = exc.code
            last_hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            try:
                last_body = exc.read()
                if last_hdrs.get("content-encoding") == "gzip" and last_body:
                    last_body = gzip.decompress(last_body)
            except Exception:
                last_body = b""
            if exc.code in (300, 404, 406, 410):
                return exc.code, last_hdrs, last_body
            if exc.code == 500 and attempt < min(2, MAX_RETRIES):
                time.sleep(backoff)
                backoff = min(backoff * 2, 60.0)
                continue
            if exc.code in (429, 502, 503, 504) and attempt < MAX_RETRIES:
                retry_after = last_hdrs.get("retry-after")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else backoff
                time.sleep(delay)
                backoff = min(backoff * 2, 60.0)
                continue
            return exc.code, last_hdrs, last_body
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == MAX_RETRIES:
                raise
            time.sleep(backoff)
            backoff = min(backoff * 2, 60.0)
    return last_code, last_hdrs, last_body


def fetch_items_merged(
    items: list[tuple[int, str, str]],
    limiter: RateLimiter,
) -> tuple[bytes, str, str | None, str | None] | None:
    """Download every ordered item stream of one manifestation and merge into one HTML document."""
    streams: list[tuple[str, bytes]] = []
    first_ct = "application/xhtml+xml"
    first_lang = None
    first_etag = None
    item_headers = {
        "User-Agent": USER_AGENT,
        "Accept": "*/*",
        "Accept-Encoding": "gzip",
    }
    for idx, (order, name, item_url) in enumerate(items):
        url = item_url.replace("http://", "https://", 1)
        code, hdrs, raw = fetch_raw_url(url, item_headers, limiter)
        if code != 200 or not raw:
            return None
        if idx == 0:
            first_ct = (hdrs.get("content-type") or first_ct).split(";")[0].strip().lower()
            first_lang = (hdrs.get("content-language") or "").strip().lower() or None
            first_etag = hdrs.get("etag")
        streams.append((name or f"DOC_{order}", raw))
    merged = merge_html_streams(streams)
    lang = first_lang or detect_html_lang(merged)
    return merged, first_ct, lang, first_etag


def fetch_via_sparql_items(
    celex: str,
    primary_lang: str,
    limiter: RateLimiter,
) -> tuple[bytes, str, str | None, str | None] | None:
    """Fallback when Cellar negotiation returns 500: look up HTML/XHTML item URIs via SPARQL."""
    safe_celex = celex.replace("\\", "\\\\").replace('"', '\\"')
    query = f"""
    PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
    SELECT DISTINCT ?lang ?mtype ?manif ?item ?fname WHERE {{
      ?work cdm:resource_legal_id_celex "{safe_celex}"^^<http://www.w3.org/2001/XMLSchema#string> .
      ?expr cdm:expression_belongs_to_work ?work .
      OPTIONAL {{ ?expr cdm:expression_uses_language ?lang }}
      ?manif cdm:manifestation_manifests_expression ?expr .
      ?manif cdm:manifestation_type ?mtype .
      ?item cdm:item_belongs_to_manifestation ?manif .
      OPTIONAL {{ ?item cdm:item_name ?fname }}
      FILTER(STR(?mtype) IN ("xhtml", "html", "xhtml_simpl", "html_simpl"))
    }}
    """
    rows = sparql_query(query)
    if not rows:
        return None

    lang_order = [primary_lang.lower()] + [l for l in EU_LANGUAGES if l != primary_lang.lower()]
    lang_rank = {l: i for i, l in enumerate(lang_order)}
    mtype_rank = {"xhtml": 0, "html": 1, "xhtml_simpl": 2, "html_simpl": 3}

    by_manif: dict[str, tuple[int, int, str, list[tuple[int, str, str]]]] = {}
    for r in rows:
        manif = r["manif"]["value"]
        item_url = r["item"]["value"]
        lang = r.get("lang", {}).get("value", "").rsplit("/", 1)[-1].lower()
        mtype = r["mtype"]["value"].lower()
        fname = r.get("fname", {}).get("value", "") or item_url.rsplit("/", 1)[-1]
        doc_m = re.search(r"/DOC_(\d+)$", item_url)
        order = int(doc_m.group(1)) if doc_m else 1
        if manif not in by_manif:
            by_manif[manif] = (
                lang_rank.get(lang, len(lang_order)),
                mtype_rank.get(mtype, 9),
                lang,
                [],
            )
        by_manif[manif][3].append((order, fname, item_url))

    candidates = sorted(by_manif.values(), key=lambda x: (x[0], x[1]))
    for _, _, lang, items in candidates:
        items.sort(key=lambda t: (t[0], t[2]))
        res = fetch_items_merged(items, limiter)
        if res is not None:
            raw, ct, detected_lang, etag = res
            return raw, ct, detected_lang or lang or None, etag
    return None


def save_case_html(
    celex: str,
    data_dir: Path,
    raw: bytes,
    ct: str,
    lang: str | None,
    etag: str | None,
    http_status: int = 200,
) -> dict:
    rel = case_relpath(celex)
    dest = data_dir / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".html.tmp")
    with open(tmp, "wb") as fh:
        fh.write(raw)
    os.replace(tmp, dest)
    return {
        "celex": celex,
        "status": "ok",
        "http_status": http_status,
        "content_type": ct,
        "content_lang": lang or detect_html_lang(raw),
        "content_bytes": len(raw),
        "etag": etag,
        "file_path": rel,
        "error": None,
    }


def download_one(
    celex: str,
    cellar_uri: str | None,
    data_dir: Path,
    primary_lang: str,
    accept_language: str,
    limiter: RateLimiter,
) -> dict:
    neg_headers = {
        "User-Agent": USER_AGENT,
        "Accept": ACCEPT_HTML,
        "Accept-Language": accept_language,
        "Accept-Encoding": "gzip",
    }
    urls = [CELLAR_CELEX_URL.format(celex=urllib.parse.quote(celex, safe=""))]
    if cellar_uri:
        urls.append(cellar_uri.replace("http://", "https://", 1))

    last_code: int | None = None
    last_err: str | None = None
    saw_500 = False

    for url in urls:
        try:
            code, hdrs, raw = fetch_raw_url(url, neg_headers, limiter)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = str(exc)
            continue

        last_code = code
        last_err = f"HTTP {code}"

        if code == 200:
            ct = (hdrs.get("content-type") or "").split(";")[0].strip().lower()
            lang = (hdrs.get("content-language") or "").strip().lower() or None
            return save_case_html(celex, data_dir, raw, ct, lang, hdrs.get("etag"), 200)

        if code == 300:
            manifestations = parse_multiple_choice(raw)
            if manifestations:
                chosen = choose_manifestation(manifestations)
                res = fetch_items_merged(chosen, limiter)
                if res is not None:
                    merged, ct, lang, etag = res
                    return save_case_html(celex, data_dir, merged, ct, lang, etag, 200)
            last_err = "HTTP 300 unresolved"
            break

        if code == 500:
            saw_500 = True
            break

        if code not in (404, 406, 410):
            break

    # Cellar content negotiation occasionally throws HTTP 500 (Java bug) even when
    # HTML/XHTML items exist; bypass negotiation via direct SPARQL item lookup.
    if saw_500:
        try:
            res = fetch_via_sparql_items(celex, primary_lang, limiter)
            if res is not None:
                raw, ct, lang, etag = res
                return save_case_html(celex, data_dir, raw, ct, lang, etag, 200)
        except Exception as exc:
            last_err = f"HTTP 500; SPARQL fallback failed: {exc}"

    if last_code in (404, 406, 410):
        return {
            "celex": celex,
            "status": "unavailable",
            "http_status": last_code,
            "content_type": None,
            "content_lang": None,
            "content_bytes": None,
            "etag": None,
            "file_path": None,
            "error": last_err,
        }

    return {
        "celex": celex,
        "status": "error",
        "http_status": last_code,
        "content_type": None,
        "content_lang": None,
        "content_bytes": None,
        "etag": None,
        "file_path": None,
        "error": last_err,
    }


def download_pending(
    conn: sqlite3.Connection,
    data_dir: Path,
    primary_lang: str,
    workers: int,
    rate: float,
    retry_unavailable: bool = False,
) -> tuple[int, int, int]:
    # Reconcile rows marked ok whose file is missing on disk.
    missing = []
    for celex, fpath in conn.execute("SELECT celex, file_path FROM cases WHERE status = 'ok'"):
        if not fpath or not (data_dir / fpath).exists():
            missing.append((celex,))
    if missing:
        conn.executemany("UPDATE cases SET status = 'pending' WHERE celex = ?", missing)
        conn.commit()

    statuses = ("pending", "error", "unavailable") if retry_unavailable else ("pending", "error")
    placeholders = ",".join("?" for _ in statuses)
    pending = list(
        conn.execute(
            f"SELECT celex, cellar_uri FROM cases WHERE status IN ({placeholders}) ORDER BY decision_date DESC, celex DESC",
            statuses,
        )
    )
    if not pending:
        print("No pending cases to download.", flush=True)
        return 0, 0, 0

    accept_language = build_accept_language(primary_lang)
    limiter = RateLimiter(rate)
    total = len(pending)
    ok = unavail = errs = 0
    started = time.monotonic()
    pending_writes: list[tuple] = []

    print(
        f"Downloading {total} cases via Cellar (lang={primary_lang}, workers={workers}, rate={rate}/s)...",
        flush=True,
    )

    def flush() -> None:
        if not pending_writes:
            return
        conn.executemany(
            """
            UPDATE cases SET
                status = ?,
                http_status = ?,
                content_type = ?,
                content_lang = ?,
                content_bytes = ?,
                etag = ?,
                file_path = ?,
                attempts = attempts + 1,
                error = ?,
                fetched_at = ?
            WHERE celex = ?
            """,
            pending_writes,
        )
        conn.commit()
        pending_writes.clear()

    interrupted = False
    it = iter(pending)
    max_in_flight = max(workers * 4, 16)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        in_flight: set[concurrent.futures.Future] = set()

        def submit_more() -> None:
            while len(in_flight) < max_in_flight:
                try:
                    c, uri = next(it)
                except StopIteration:
                    break
                in_flight.add(pool.submit(download_one, c, uri, data_dir, primary_lang, accept_language, limiter))

        submit_more()
        try:
            while in_flight:
                done_set, in_flight = concurrent.futures.wait(
                    in_flight, return_when=concurrent.futures.FIRST_COMPLETED
                )
                now = utc_now()
                for fut in done_set:
                    res = fut.result()
                    st = res["status"]
                    if st == "ok":
                        ok += 1
                    elif st == "unavailable":
                        unavail += 1
                    else:
                        errs += 1
                    pending_writes.append(
                        (
                            st,
                            res["http_status"],
                            res["content_type"],
                            res["content_lang"],
                            res["content_bytes"],
                            res["etag"],
                            res["file_path"],
                            res["error"],
                            now,
                            res["celex"],
                        )
                    )
                    processed = ok + unavail + errs
                    if len(pending_writes) >= 50:
                        flush()
                    if processed % 250 == 0 or processed == total:
                        elapsed = max(time.monotonic() - started, 0.1)
                        rps = processed / elapsed
                        eta_min = (total - processed) / max(rps, 0.01) / 60.0
                        print(
                            f"Progress: {processed}/{total} "
                            f"(ok={ok}, unavailable={unavail}, err={errs}) "
                            f"[{rps:.1f}/s, ETA {eta_min:.1f}m]",
                            flush=True,
                        )
                submit_more()
        except KeyboardInterrupt:
            interrupted = True
            for fut in in_flight:
                fut.cancel()
        finally:
            flush()

    if interrupted:
        raise KeyboardInterrupt
    return ok, unavail, errs


def write_license_file(data_dir: Path) -> None:
    text = (
        "EUR-Lex / EU Court Case Law Reuse Notice\n"
        "========================================\n\n"
        "Source:      Publications Office of the European Union (Cellar / EUR-Lex) & CURIA\n"
        "URLs:        https://publications.europa.eu/ | https://eur-lex.europa.eu/ | https://curia.europa.eu/\n"
        f"Legal notice: {LICENSE_URL}\n\n"
        "Documents and metadata from EUR-Lex / Cellar are published by the European Union\n"
        "and may be reused free of charge under Commission Decision 2011/833/EU and CURIA's\n"
        "legal notice, provided the source is acknowledged (© European Union) and the\n"
        "original meaning of the documents is not distorted.\n"
    )
    (data_dir / "LICENSE.txt").write_text(text, encoding="utf-8")


def show_status(conn: sqlite3.Connection, data_dir: Path) -> None:
    meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    total = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
    counts = dict(conn.execute("SELECT status, COUNT(*) FROM cases GROUP BY status").fetchall())
    by_court = conn.execute(
        """
        SELECT COALESCE(court, 'unknown'), COUNT(*),
               SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END)
        FROM cases GROUP BY court ORDER BY COUNT(*) DESC
        """
    ).fetchall()
    bytes_sum = conn.execute("SELECT COALESCE(SUM(content_bytes), 0) FROM cases WHERE status = 'ok'").fetchone()[0]
    date_range = conn.execute("SELECT MIN(decision_date), MAX(decision_date) FROM cases WHERE decision_date IS NOT NULL").fetchone()

    print("EUR-Lex EU court case law status")
    print(f"  Data dir:            {data_dir}")
    print(f"  License:             {meta.get('license', LICENSE_NAME)}")
    print(f"  Preferred language:  {meta.get('preferred_language', 'eng')}")
    print(f"  Last index:          {meta.get('last_index_at', 'never')}")
    print(f"  Last sync:           {meta.get('last_sync_at', 'never')}")
    print(f"  SPARQL reported:     {meta.get('source_reported_count', 'unknown')}")
    print(f"  Indexed total:       {total}")
    print(f"  Downloaded (ok):     {counts.get('ok', 0)}")
    print(f"  Unavailable (404/6): {counts.get('unavailable', 0)}")
    print(f"  Transient errors:    {counts.get('error', 0)}")
    print(f"  Pending:             {counts.get('pending', 0)}")
    if date_range and date_range[0]:
        print(f"  Decision dates:      {date_range[0]} .. {date_range[1]}")
    print(f"  Content size:        {bytes_sum / (1024 * 1024):.1f} MiB")
    if by_court:
        print("\nBy court (downloaded / total):")
        for court, tot, ok in by_court:
            print(f"  {court:24s} {ok:6d} / {tot:6d}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and update EU court case law via Cellar & SPARQL.")
    parser.add_argument("command", choices=["fetch", "update", "status"], help="Action to perform")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help=f"Data directory (default: {DEFAULT_DATA_DIR})")
    parser.add_argument("--lang", help="Preferred ISO 639-2 language code (default: the copy's own, else eng; falls back across EU languages)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help=f"Concurrent download threads (default: {DEFAULT_WORKERS})")
    parser.add_argument("--rate", type=float, default=DEFAULT_RATE, help=f"Max Cellar requests/sec (default: {DEFAULT_RATE})")
    parser.add_argument("--retry-unavailable", action="store_true", help="Retry cases previously marked 404/406 unavailable")
    args = parser.parse_args()

    conn = init_db(args.data_dir)
    try:
        if args.command == "status":
            show_status(conn, args.data_dir)
            return 0

        if args.command == "fetch":
            index_full_catalog(conn)
        else:
            index_incremental(conn)

        ok, unavail, errs = download_pending(
            conn,
            args.data_dir,
            primary_lang=preferred_language(conn, args.lang),
            workers=args.workers,
            rate=args.rate,
            retry_unavailable=args.retry_unavailable,
        )
        write_license_file(args.data_dir)
        set_meta(conn, "last_sync_at", utc_now())
        conn.commit()
        print(f"Done: ok={ok}, unavailable={unavail}, errors={errs}", flush=True)
        show_status(conn, args.data_dir)
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted; progress saved. Rerun the same command to resume.", file=sys.stderr)
        return 130
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
