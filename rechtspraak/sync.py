#!/usr/bin/env python3
"""Download and keep current all Dutch court decisions with full text from Rechtspraak Open Data.

Source:  https://data.rechtspraak.nl/ (public domain / CC0)
Docs:    https://www.rechtspraak.nl/uitspraken/open-data
Limit:   10 requests/second stated by Rechtspraak; defaults here are 7 req/s and 2 workers.

Data directory layout:
    <data-dir>/
      index.sqlite          SQLite state (all indexed ECLIs, timestamps, sync watermark)
      xml/<year>/<ECLI>.xml Full open-rechtspraak XML (colons replaced by underscores)

Usage:
    python3 rechtspraak/sync.py fetch           [--data-dir data/rechtspraak] [--purge-withdrawn]
    python3 rechtspraak/sync.py update          [--data-dir data/rechtspraak] [--purge-withdrawn]
    python3 rechtspraak/sync.py status          [--data-dir data/rechtspraak] [--verify] [--offline]
    python3 rechtspraak/sync.py purge-withdrawn [--data-dir data/rechtspraak]

Withdrawn decisions are marked status='withdrawn' and their local XML files are
retained by default; pass --purge-withdrawn (or run purge-withdrawn) to delete
withdrawn XML files while keeping tombstone rows in index.sqlite.

Python 3.10+ standard library only. Safe to interrupt (SIGINT/SIGTERM) and rerun.
"""

from __future__ import annotations

import argparse
import gzip
import http.client
import logging
import os
import random
import re
import signal
import sqlite3
import ssl
import sys
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HOST = "data.rechtspraak.nl"
SEARCH_PATH = "/uitspraken/zoeken"
CONTENT_PATH = "/uitspraken/content"
USER_AGENT = "dutch-law-data/1.0 (Python stdlib; Rechtspraak Open Data mirror)"

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
AMSTERDAM = ZoneInfo("Europe/Amsterdam")

PAGE_SIZE = 1000
PAGE_OVERLAP = 20  # overlap between consecutive offset pages to tolerate live index shifts
DEFAULT_RATE = 7.0
DEFAULT_WORKERS = 2
DEFAULT_TIMEOUT = 20.0
MAX_RETRIES = 8
COMMIT_EVERY = 100
CHUNK_SIZE = 2000

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    ecli            TEXT PRIMARY KEY,
    updated         TEXT NOT NULL,
    fetched_updated TEXT,
    has_doc         INTEGER,
    seen_run        INTEGER NOT NULL DEFAULT 0,
    failed_at       TEXT,
    last_error      TEXT,
    status          TEXT NOT NULL DEFAULT 'active',
    withdrawn_at    TEXT
);

CREATE INDEX IF NOT EXISTS idx_decisions_pending
    ON decisions(ecli)
    WHERE status = 'active'
      AND (fetched_updated IS NULL OR fetched_updated != updated);

CREATE INDEX IF NOT EXISTS idx_decisions_withdrawn
    ON decisions(ecli)
    WHERE status = 'withdrawn';

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

META_DEFAULTS = {
    "source": "Rechtspraak Open Data (https://data.rechtspraak.nl/)",
    "license": "Public domain / CC0 1.0",
    "license_url": "https://data.overheid.nl/dataset/uitspraken-rechtspraak-nl",
    "attribution": "Raad voor de Rechtspraak (Open Data van de Rechtspraak)",
}

log = logging.getLogger("rechtspraak")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp (UTC Z or offset) into an aware UTC datetime."""
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def utc_to_amsterdam_param(utc_iso: str, overlap_hours: int = 2) -> str:
    """Convert a UTC timestamp to the naive Europe/Amsterdam datetime expected by ?modified=."""
    dt = parse_utc(utc_iso) - timedelta(hours=overlap_hours)
    return dt.astimezone(AMSTERDAM).strftime("%Y-%m-%dT%H:%M:%S")


def ecli_rel_path(ecli: str) -> str:
    parts = ecli.split(":")
    year = parts[3] if len(parts) >= 4 and parts[3].isdigit() else "unknown"
    safe = ecli.replace(":", "_")
    return f"{year}/{safe}.xml"


def ecli_to_path(xml_dir: Path, ecli: str) -> Path:
    return xml_dir / ecli_rel_path(ecli)


def xml_has_full_text(xml_bytes: bytes) -> bool:
    """Validate XML well-formedness and confirm it contains an <uitspraak> or <conclusie> body."""
    root = ET.fromstring(xml_bytes)
    for child in root:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag in ("uitspraak", "conclusie"):
            return True
    return False


class RateLimiter:
    """Thread-safe token bucket with shared cooldown on throttling."""

    def __init__(self, rate: float) -> None:
        self.base_rate = max(0.5, float(rate))
        self.rate = self.base_rate
        self.tokens = 1.0
        self.last = time.monotonic()
        self.blocked_until = 0.0
        self._ok_streak = 0
        self._lock = threading.Lock()

    def acquire(self, stop_event: threading.Event) -> bool:
        while not stop_event.is_set():
            with self._lock:
                now = time.monotonic()
                if now < self.blocked_until:
                    wait_s = self.blocked_until - now
                else:
                    elapsed = now - self.last
                    self.last = now
                    self.tokens = min(self.rate, self.tokens + elapsed * self.rate)
                    if self.tokens >= 1.0:
                        self.tokens -= 1.0
                        return True
                    wait_s = (1.0 - self.tokens) / self.rate
            stop_event.wait(min(wait_s, 0.5))
        return False

    def backoff(self, seconds: float) -> None:
        with self._lock:
            self._ok_streak = 0
            self.rate = max(2.0, self.rate * 0.8)
            self.blocked_until = max(self.blocked_until, time.monotonic() + seconds)

    def note_success(self) -> None:
        with self._lock:
            self._ok_streak += 1
            if self._ok_streak >= 200 and self.rate < self.base_rate:
                self.rate = min(self.base_rate, self.rate + 0.5)
                self._ok_streak = 0


class RechtspraakClient:
    """Per-thread persistent HTTPS keep-alive client with retry and polite rate limiting."""

    def __init__(self, rate_limiter: RateLimiter, stop_event: threading.Event, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.limiter = rate_limiter
        self.stop_event = stop_event
        self.timeout = timeout
        self._ssl_ctx = ssl.create_default_context()
        self._local = threading.local()
        self._conns: list[http.client.HTTPSConnection] = []
        self._conns_lock = threading.Lock()

    def _get_conn(self) -> http.client.HTTPSConnection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = http.client.HTTPSConnection(HOST, timeout=self.timeout, context=self._ssl_ctx)
            self._local.conn = conn
            with self._conns_lock:
                self._conns.append(conn)
        return conn

    def _reset_conn(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
            self._local.conn = None

    def close(self) -> None:
        with self._conns_lock:
            for conn in self._conns:
                try:
                    conn.close()
                except OSError:
                    pass
            self._conns.clear()

    def get(self, path: str, params: list[tuple[str, str]] | dict[str, str] | None = None) -> tuple[int, bytes]:
        if params:
            query = urllib.parse.urlencode(params, doseq=True)
            full_path = f"{path}?{query}"
        else:
            full_path = path

        headers = {
            "Host": HOST,
            "User-Agent": USER_AGENT,
            "Accept": "application/xml, application/atom+xml, text/xml;q=0.9, */*;q=0.1",
            "Accept-Encoding": "gzip",
            "Connection": "keep-alive",
        }

        last_exc: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            if not self.limiter.acquire(self.stop_event):
                raise InterruptedError("Stopped by signal")

            try:
                conn = self._get_conn()
                conn.request("GET", full_path, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = resp.status
                encoding = (resp.getheader("Content-Encoding") or "").lower()
                if (resp.getheader("Connection") or "").lower() == "close":
                    self._reset_conn()
            except (http.client.HTTPException, OSError, TimeoutError) as exc:
                self._reset_conn()
                last_exc = exc
                if attempt == 1 and isinstance(exc, (http.client.RemoteDisconnected, BrokenPipeError)):
                    continue
                delay = min(30.0, (2 ** (attempt - 1)) + random.uniform(0.0, 0.5))
                if attempt >= 2:
                    log.warning("Network error on %s (attempt %d/%d): %s; retrying in %.1fs", full_path, attempt, MAX_RETRIES, exc, delay)
                else:
                    log.debug("Network error on %s (attempt %d/%d): %s; retrying in %.1fs", full_path, attempt, MAX_RETRIES, exc, delay)
                if attempt >= 3:
                    self.limiter.backoff(delay)
                self.stop_event.wait(delay)
                continue

            if status == 200:
                if encoding == "gzip":
                    raw = gzip.decompress(raw)
                self.limiter.note_success()
                return status, raw

            if status in (404, 410):
                self.limiter.note_success()
                return status, raw

            if status in (403, 429, 500, 502, 503, 504):
                self._reset_conn()
                delay = min(60.0, (2 ** attempt) + random.uniform(0.0, 1.0))
                log.warning("HTTP %d on %s (attempt %d/%d); backing off %.1fs", status, full_path, attempt, MAX_RETRIES, delay)
                self.limiter.backoff(delay)
                last_exc = RuntimeError(f"HTTP {status}")
                self.stop_event.wait(delay)
                continue

            raise RuntimeError(f"HTTP {status} for {full_path}")

        raise RuntimeError(f"Failed after {MAX_RETRIES} attempts for {full_path}: {last_exc}")


def parse_atom_feed(xml_bytes: bytes) -> tuple[int, str | None, list[tuple[str, str, str | None]]]:
    """Parse a Rechtspraak Atom search feed.

    Returns (reported_total, feed_updated_utc, entries) where each entry is
    (ecli, entry_updated_utc, deleted_attr_or_None).
    """
    text = xml_bytes.decode("utf-8").lstrip("\ufeff")
    root = ET.fromstring(text)

    total = 0
    subtitle = root.find("atom:subtitle", ATOM_NS)
    if subtitle is not None and subtitle.text:
        m = re.search(r"(\d+)", subtitle.text)
        if m:
            total = int(m.group(1))

    feed_updated = None
    updated_el = root.find("atom:updated", ATOM_NS)
    if updated_el is not None and updated_el.text:
        feed_updated = parse_utc(updated_el.text.strip()).strftime("%Y-%m-%dT%H:%M:%SZ")

    entries: list[tuple[str, str, str | None]] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        ecli_el = entry.find("atom:id", ATOM_NS)
        upd_el = entry.find("atom:updated", ATOM_NS)
        if ecli_el is None or not ecli_el.text:
            continue
        ecli = ecli_el.text.strip()
        updated = upd_el.text.strip() if (upd_el is not None and upd_el.text) else ""
        deleted = entry.attrib.get("deleted")
        entries.append((ecli, updated, deleted))

    return total, feed_updated, entries


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _migrate_schema(conn: sqlite3.Connection) -> None:
    """Idempotently upgrade pre-revocation index.sqlite databases in place."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'decisions'"
    ).fetchone()
    if not exists:
        return

    cols = _table_columns(conn, "decisions")
    if "status" not in cols:
        conn.execute("ALTER TABLE decisions ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")
    if "withdrawn_at" not in cols:
        conn.execute("ALTER TABLE decisions ADD COLUMN withdrawn_at TEXT")

    idx_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'idx_decisions_pending'"
    ).fetchone()
    if idx_row and idx_row[0] and "status" not in idx_row[0]:
        conn.execute("DROP INDEX idx_decisions_pending")


def open_db(data_dir: Path, readonly: bool = False) -> sqlite3.Connection:
    db_path = data_dir / "index.sqlite"
    if readonly:
        if not db_path.exists():
            raise FileNotFoundError(f"No database at {db_path}")
        return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30.0)
    data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    _migrate_schema(conn)
    conn.executescript(SCHEMA)
    conn.executemany(
        "INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)",
        META_DEFAULTS.items(),
    )
    conn.commit()
    return conn


def close_db(conn: sqlite3.Connection, readonly: bool = False) -> None:
    try:
        if not readonly:
            conn.commit()
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute("PRAGMA journal_mode=DELETE")
    except sqlite3.Error:
        pass
    finally:
        conn.close()


def get_state(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


def set_state(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))


def del_state(conn: sqlite3.Connection, key: str) -> None:
    conn.execute("DELETE FROM meta WHERE key = ?", (key,))


def iter_search_pages(
    client: RechtspraakClient,
    base_params: list[tuple[str, str]],
    start_offset: int = 0,
):
    """Yield (offset, total, feed_updated, entries) across all pages of a search query.

    Uses a small page overlap and detects sudden backward index shifts so live
    modifications or deletions during pagination do not skip entries.
    """
    offset = start_offset
    prev_ids: set[str] = set()

    while True:
        params = list(base_params) + [
            ("max", str(PAGE_SIZE)),
            ("from", str(offset)),
            ("sort", "ASC"),
        ]
        status, body = client.get(SEARCH_PATH, params=params)
        if status != 200:
            raise RuntimeError(f"Unexpected HTTP {status} from search API at offset {offset}")

        total, feed_updated, entries = parse_atom_feed(body)
        if not entries:
            if offset == 0:
                yield offset, total, feed_updated, entries
            break

        cur_ids = {e[0] for e in entries}
        # If the previous page was full and we stepped with overlap, verify we still overlap.
        # If more than PAGE_OVERLAP entries shifted out behind us, step back once to avoid a gap.
        if offset > start_offset and prev_ids and not (cur_ids & prev_ids):
            back = max(start_offset, offset - 200)
            if back < offset:
                log.info("Index shifted by >%d entries around offset %d; stepping back to %d", PAGE_OVERLAP, offset, back)
                offset = back
                prev_ids = set()
                continue

        yield offset, total, feed_updated, entries

        if len(entries) < PAGE_SIZE:
            break
        if total and offset + len(entries) >= total:
            # One final check past total isn't needed when we already reached total.
            break

        prev_ids = cur_ids
        offset += max(1, len(entries) - PAGE_OVERLAP)


def mark_withdrawn(
    conn: sqlite3.Connection,
    eclis: set[str],
    withdrawn_at: str | None = None,
) -> int:
    """Mark decisions as withdrawn while retaining their rows and local XML files."""
    if not eclis:
        return 0
    ts = withdrawn_at or utc_now_iso()
    marked = 0
    for ecli in sorted(eclis):
        cur = conn.execute(
            """UPDATE decisions
               SET status = 'withdrawn',
                   withdrawn_at = COALESCE(withdrawn_at, ?),
                   failed_at = NULL,
                   last_error = NULL
               WHERE ecli = ? AND status != 'withdrawn'""",
            (ts, ecli),
        )
        if cur.rowcount:
            marked += 1
    conn.commit()
    return marked


def purge_withdrawn(conn: sqlite3.Connection, xml_dir: Path) -> int:
    """Delete local XML files for withdrawn decisions while keeping tombstone rows."""
    rows = conn.execute(
        "SELECT ecli, has_doc FROM decisions WHERE status = 'withdrawn'"
    ).fetchall()
    if not rows:
        return 0
    purged_files = 0
    updated_rows = 0
    for ecli, has_doc in rows:
        path = ecli_to_path(xml_dir, ecli)
        try:
            path.unlink()
            purged_files += 1
        except FileNotFoundError:
            pass
        if has_doc != 0:
            conn.execute("UPDATE decisions SET has_doc = 0 WHERE ecli = ?", (ecli,))
            updated_rows += 1
    if updated_rows:
        conn.commit()
    return purged_files


def full_index_scan(
    conn: sqlite3.Connection,
    xml_dir: Path,
    client: RechtspraakClient,
    purge: bool = False,
) -> None:
    """Index every ECLI that currently has a full-text document (return=DOC) and mark withdrawals."""
    in_progress = get_state(conn, "index_in_progress")
    if in_progress:
        run_id = int(in_progress)
        start_offset = int(get_state(conn, "index_offset", "0") or "0")
        run_start_utc = get_state(conn, "index_run_start_utc") or utc_now_iso()
        log.info("Resuming full index scan (run %d) from offset %d", run_id, start_offset)
    else:
        run_id = int(get_state(conn, "full_index_run", "0") or "0") + 1
        start_offset = 0
        run_start_utc = utc_now_iso()
        set_state(conn, "full_index_run", str(run_id))
        set_state(conn, "index_in_progress", str(run_id))
        set_state(conn, "index_offset", "0")
        set_state(conn, "index_run_start_utc", run_start_utc)
        conn.commit()
        log.info("Starting full index scan (run %d)", run_id)

    upsert_sql = """
        INSERT INTO decisions (ecli, updated, seen_run, status, withdrawn_at)
        VALUES (?, ?, ?, 'active', NULL)
        ON CONFLICT(ecli) DO UPDATE SET
            updated         = excluded.updated,
            seen_run        = excluded.seen_run,
            status          = 'active',
            withdrawn_at    = NULL,
            fetched_updated = CASE
                WHEN decisions.status = 'withdrawn' THEN NULL
                ELSE decisions.fetched_updated
            END,
            failed_at       = CASE
                WHEN decisions.status = 'withdrawn' OR decisions.updated != excluded.updated THEN NULL
                ELSE decisions.failed_at
            END,
            last_error      = CASE
                WHEN decisions.status = 'withdrawn' OR decisions.updated != excluded.updated THEN NULL
                ELSE decisions.last_error
            END
    """

    remote_total = 0
    max_updated = get_state(conn, "last_sync_utc") or ""
    last_log = time.monotonic()
    pages = 0

    for offset, total, _feed_upd, entries in iter_search_pages(client, [("return", "DOC")], start_offset=start_offset):
        remote_total = total
        pages += 1
        rows = [(ecli, upd, run_id) for ecli, upd, _deleted in entries]
        conn.executemany(upsert_sql, rows)
        for _ecli, upd, _deleted in entries:
            if upd > max_updated:
                max_updated = upd
        next_offset = offset + max(1, len(entries) - PAGE_OVERLAP)
        set_state(conn, "index_offset", str(next_offset))
        conn.commit()

        now = time.monotonic()
        if now - last_log >= 15.0 or offset == start_offset:
            pct = (min(offset + len(entries), total) / total * 100.0) if total else 0.0
            log.info("Indexing: %d / %d (%.1f%%, %d pages)", min(offset + len(entries), total), total, pct, pages)
            last_log = now

    # Tail catch-up: any decision added or modified while the full scan ran.
    since_param = utc_to_amsterdam_param(run_start_utc, overlap_hours=1)
    tail_count = 0
    for _offset, _total, _feed_upd, entries in iter_search_pages(
        client, [("return", "DOC"), ("modified", since_param)]
    ):
        rows = [(ecli, upd, run_id) for ecli, upd, _deleted in entries]
        conn.executemany(upsert_sql, rows)
        tail_count += len(rows)
        for _ecli, upd, _deleted in entries:
            if upd > max_updated:
                max_updated = upd
        conn.commit()
    if tail_count:
        log.info("Tail catch-up indexed %d recently modified entries", tail_count)

    # Reconcile: any active ECLI not seen in this complete scan has been withdrawn.
    withdrawn = {
        row[0]
        for row in conn.execute(
            "SELECT ecli FROM decisions WHERE status = 'active' AND seen_run != ?",
            (run_id,),
        )
    }
    if withdrawn:
        marked = mark_withdrawn(conn, withdrawn)
        log.info("Marked %d withdrawn/replaced decisions no longer in return=DOC", marked)
    if purge:
        purged = purge_withdrawn(conn, xml_dir)
        if purged:
            log.info("Purged %d local XML files for withdrawn decisions", purged)

    if max_updated:
        set_state(conn, "last_sync_utc", max_updated)
    now_iso = utc_now_iso()
    set_state(conn, "last_sync_at", now_iso)
    set_state(conn, "last_full_index_at", now_iso)
    set_state(conn, "last_remote_total", str(remote_total))
    del_state(conn, "index_in_progress")
    del_state(conn, "index_offset")
    del_state(conn, "index_run_start_utc")
    conn.commit()

    active_total = conn.execute("SELECT COUNT(*) FROM decisions WHERE status = 'active'").fetchone()[0]
    withdrawn_total = conn.execute("SELECT COUNT(*) FROM decisions WHERE status = 'withdrawn'").fetchone()[0]
    pending = conn.execute(
        "SELECT COUNT(*) FROM decisions WHERE status = 'active' AND (fetched_updated IS NULL OR fetched_updated != updated)"
    ).fetchone()[0]
    log.info(
        "Full index complete: %d active, %d withdrawn (remote reported %d), %d pending download",
        active_total,
        withdrawn_total,
        remote_total,
        pending,
    )


def incremental_index_update(
    conn: sqlite3.Connection,
    xml_dir: Path,
    client: RechtspraakClient,
    purge: bool = False,
) -> None:
    """Apply additions, modifications, and withdrawals since last_sync_utc."""
    last_sync = get_state(conn, "last_sync_utc")
    if not last_sync:
        raise RuntimeError("No existing sync watermark in index.sqlite; run 'fetch' first.")

    since_param = utc_to_amsterdam_param(last_sync, overlap_hours=2)
    log.info("Checking Rechtspraak updates since %s Europe/Amsterdam (watermark %s)", since_param, last_sync)

    # Pass 1: all modified entries (without return=DOC) so we receive deleted="doc" / deleted="ecli"
    # tombstones as well as any previously active decision that silently lost its document.
    deleted_eclis: set[str] = set()
    touched_local_eclis: set[str] = set()
    pass1_max_upd = ""

    active_eclis = {
        row[0] for row in conn.execute("SELECT ecli FROM decisions WHERE status = 'active'")
    }

    for _offset, total, _feed_upd, entries in iter_search_pages(client, [("modified", since_param)]):
        for ecli, upd, deleted in entries:
            if upd > pass1_max_upd:
                pass1_max_upd = upd
            if deleted in ("doc", "ecli"):
                deleted_eclis.add(ecli)
            elif ecli in active_eclis:
                touched_local_eclis.add(ecli)
        if total:
            log.debug("All-changes feed total=%d", total)

    # Pass 2: live return=DOC modified entries (run second so anything republished between
    # Pass 1 and Pass 2 is kept or re-activated rather than marked withdrawn).
    live_doc_eclis: set[str] = set()
    pass2_max_upd = ""
    new_or_changed = 0
    current_run = int(get_state(conn, "full_index_run", "0") or "0")

    upsert_sql = """
        INSERT INTO decisions (ecli, updated, seen_run, status, withdrawn_at)
        VALUES (?, ?, ?, 'active', NULL)
        ON CONFLICT(ecli) DO UPDATE SET
            updated         = excluded.updated,
            status          = 'active',
            withdrawn_at    = NULL,
            fetched_updated = CASE
                WHEN decisions.status = 'withdrawn' THEN NULL
                ELSE decisions.fetched_updated
            END,
            failed_at       = CASE
                WHEN decisions.status = 'withdrawn' OR decisions.updated != excluded.updated THEN NULL
                ELSE decisions.failed_at
            END,
            last_error      = CASE
                WHEN decisions.status = 'withdrawn' OR decisions.updated != excluded.updated THEN NULL
                ELSE decisions.last_error
            END
    """

    for _offset, _total, _feed_upd, entries in iter_search_pages(
        client, [("return", "DOC"), ("modified", since_param)]
    ):
        rows = []
        for ecli, upd, _deleted in entries:
            live_doc_eclis.add(ecli)
            if upd > pass2_max_upd:
                pass2_max_upd = upd
            rows.append((ecli, upd, current_run))
        conn.executemany(upsert_sql, rows)
        new_or_changed += len(rows)
        conn.commit()

    # Anything flagged deleted, or previously active in our corpus and modified in Pass 1 but
    # absent from Pass 2 (return=DOC), no longer has a full-text document.
    to_withdraw = ((deleted_eclis | touched_local_eclis) & active_eclis) - live_doc_eclis
    marked = mark_withdrawn(conn, to_withdraw)
    if purge:
        purged = purge_withdrawn(conn, xml_dir)
        if purged:
            log.info("Purged %d local XML files for withdrawn decisions", purged)

    # Advance watermark conservatively to the earlier of Pass 1 and Pass 2 max timestamps.
    candidates = [t for t in (pass1_max_upd, pass2_max_upd) if t]
    new_watermark = min(candidates) if len(candidates) == 2 else (candidates[0] if candidates else last_sync)
    if new_watermark > last_sync:
        set_state(conn, "last_sync_utc", new_watermark)
    set_state(conn, "last_sync_at", utc_now_iso())
    conn.commit()

    pending = conn.execute(
        "SELECT COUNT(*) FROM decisions WHERE status = 'active' AND (fetched_updated IS NULL OR fetched_updated != updated)"
    ).fetchone()[0]
    log.info(
        "Update index complete: %d live-doc entries scanned, %d marked withdrawn, %d pending download (watermark %s)",
        new_or_changed,
        marked,
        pending,
        get_state(conn, "last_sync_utc"),
    )


def _fetch_one_decision(
    client: RechtspraakClient, xml_dir: Path, ecli: str, updated: str
) -> tuple[str, str, str, str | None]:
    """Download one decision XML and atomically save it if it contains full text.

    Returns (ecli, updated, outcome, error) where outcome is 'ok', 'withdrawn',
    'no_doc', 'stopped', or 'error'. Existing local XML files are never unlinked here.
    """
    try:
        status, body = client.get(CONTENT_PATH, params={"id": ecli})
    except InterruptedError:
        return ecli, updated, "stopped", None
    except Exception as exc:
        return ecli, updated, "error", str(exc)

    if status in (404, 410):
        return ecli, updated, "withdrawn", f"HTTP {status}"

    try:
        has_text = xml_has_full_text(body)
    except ET.ParseError as exc:
        return ecli, updated, "error", f"Malformed XML: {exc}"

    path = ecli_to_path(xml_dir, ecli)
    if not has_text:
        if path.exists():
            return ecli, updated, "withdrawn", "Document text removed (metadata only)"
        return ecli, updated, "no_doc", None

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(body)
    os.replace(tmp, path)
    return ecli, updated, "ok", None


def download_pending(
    conn: sqlite3.Connection,
    xml_dir: Path,
    client: RechtspraakClient,
    workers: int,
    stop_event: threading.Event,
    retry_failed: bool = False,
    purge: bool = False,
) -> None:
    """Download all active decisions that are missing or whose remote updated timestamp changed."""
    xml_dir.mkdir(parents=True, exist_ok=True)

    if retry_failed:
        conn.execute(
            """UPDATE decisions
               SET failed_at = NULL, last_error = NULL
               WHERE status = 'active'
                 AND (fetched_updated IS NULL OR fetched_updated != updated)
                 AND failed_at IS NOT NULL"""
        )
        conn.commit()

    total_pending = conn.execute(
        """SELECT COUNT(*) FROM decisions
           WHERE status = 'active'
             AND (fetched_updated IS NULL OR fetched_updated != updated)
             AND failed_at IS NULL"""
    ).fetchone()[0]

    if total_pending == 0:
        log.info("Nothing to download; local copy is up to date.")
        return

    log.info("Downloading %d pending decisions (%d workers, target %.1f req/s)", total_pending, workers, client.limiter.base_rate)

    done_ok = 0
    done_withdrawn = 0
    done_no_doc = 0
    done_err = 0
    since_commit = 0
    t_start = time.monotonic()
    last_log = t_start
    max_in_flight = max(workers * 4, 8)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while not stop_event.is_set():
            rows = conn.execute(
                """SELECT ecli, updated FROM decisions
                   WHERE status = 'active'
                     AND (fetched_updated IS NULL OR fetched_updated != updated)
                     AND failed_at IS NULL
                   ORDER BY ecli
                   LIMIT ?""",
                (CHUNK_SIZE,),
            ).fetchall()
            if not rows:
                break

            row_iter = iter(rows)
            in_flight = set()

            def submit_more() -> None:
                while len(in_flight) < max_in_flight and not stop_event.is_set():
                    try:
                        ecli, upd = next(row_iter)
                    except StopIteration:
                        break
                    in_flight.add(pool.submit(_fetch_one_decision, client, xml_dir, ecli, upd))

            submit_more()
            while in_flight:
                finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in finished:
                    ecli, upd, outcome, err = fut.result()
                    if outcome == "ok":
                        conn.execute(
                            "UPDATE decisions SET fetched_updated = ?, has_doc = 1, failed_at = NULL, last_error = NULL WHERE ecli = ?",
                            (upd, ecli),
                        )
                        done_ok += 1
                    elif outcome == "withdrawn":
                        conn.execute(
                            """UPDATE decisions
                               SET status = 'withdrawn',
                                   withdrawn_at = COALESCE(withdrawn_at, ?),
                                   has_doc = CASE WHEN has_doc = 1 THEN 1 ELSE 0 END,
                                   failed_at = NULL,
                                   last_error = ?
                               WHERE ecli = ?""",
                            (utc_now_iso(), err, ecli),
                        )
                        done_withdrawn += 1
                    elif outcome == "no_doc":
                        conn.execute(
                            "UPDATE decisions SET fetched_updated = ?, has_doc = 0, failed_at = NULL, last_error = ? WHERE ecli = ?",
                            (upd, err, ecli),
                        )
                        done_no_doc += 1
                    elif outcome == "error":
                        conn.execute(
                            "UPDATE decisions SET failed_at = ?, last_error = ? WHERE ecli = ?",
                            (utc_now_iso(), err, ecli),
                        )
                        done_err += 1
                        log.warning("Failed %s: %s", ecli, err)
                    # outcome == "stopped": leave untouched for resume

                    since_commit += 1
                    if since_commit >= COMMIT_EVERY:
                        conn.commit()
                        since_commit = 0

                submit_more()

                now = time.monotonic()
                if now - last_log >= 60.0:
                    conn.commit()
                    since_commit = 0
                    processed = done_ok + done_withdrawn + done_no_doc + done_err
                    elapsed = max(1e-6, now - t_start)
                    rate = processed / elapsed
                    remaining = max(0, total_pending - processed)
                    eta_h = (remaining / rate / 3600.0) if rate > 0 else 0.0
                    log.info(
                        "Progress: %d / %d (ok=%d, withdrawn=%d, no_doc=%d, err=%d) | %.2f/s | target=%.1f/s | ETA %.1fh",
                        processed,
                        total_pending,
                        done_ok,
                        done_withdrawn,
                        done_no_doc,
                        done_err,
                        rate,
                        client.limiter.rate,
                        eta_h,
                    )
                    last_log = now

            conn.commit()
            since_commit = 0

    if purge and done_withdrawn:
        purged = purge_withdrawn(conn, xml_dir)
        if purged:
            log.info("Purged %d local XML files for withdrawn decisions", purged)

    elapsed = max(1e-6, time.monotonic() - t_start)
    processed = done_ok + done_withdrawn + done_no_doc + done_err
    log.info(
        "Download pass finished: %d ok, %d withdrawn, %d no_doc, %d failed in %.1fs (%.2f/s)%s",
        done_ok,
        done_withdrawn,
        done_no_doc,
        done_err,
        elapsed,
        processed / elapsed,
        " [interrupted]" if stop_event.is_set() else "",
    )


def show_status(conn: sqlite3.Connection, xml_dir: Path, verify: bool, offline: bool = False) -> None:
    has_status = "status" in _table_columns(conn, "decisions")
    if has_status:
        row = conn.execute(
            """SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END) AS active_total,
                SUM(CASE WHEN status = 'active' AND has_doc = 1 AND fetched_updated = updated THEN 1 ELSE 0 END) AS current_doc,
                SUM(CASE WHEN status = 'active' AND has_doc = 0 AND fetched_updated = updated THEN 1 ELSE 0 END) AS no_doc,
                SUM(CASE WHEN status = 'active' AND (fetched_updated IS NULL OR fetched_updated != updated) AND failed_at IS NULL THEN 1 ELSE 0 END) AS pending,
                SUM(CASE WHEN status = 'active' AND (fetched_updated IS NULL OR fetched_updated != updated) AND failed_at IS NOT NULL THEN 1 ELSE 0 END) AS failed,
                SUM(CASE WHEN status = 'withdrawn' THEN 1 ELSE 0 END) AS withdrawn_total,
                SUM(CASE WHEN status = 'withdrawn' AND has_doc = 1 THEN 1 ELSE 0 END) AS withdrawn_retained,
                SUM(CASE WHEN status = 'withdrawn' AND (has_doc IS NULL OR has_doc = 0) THEN 1 ELSE 0 END) AS withdrawn_purged
               FROM decisions"""
        ).fetchone()
        (
            total,
            active_total,
            current_doc,
            no_doc,
            pending,
            failed,
            withdrawn_total,
            withdrawn_retained,
            withdrawn_purged,
        ) = (x or 0 for x in row)
    else:
        row = conn.execute(
            """SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN has_doc = 1 AND fetched_updated = updated THEN 1 ELSE 0 END) AS current_doc,
                SUM(CASE WHEN has_doc = 0 AND fetched_updated = updated THEN 1 ELSE 0 END) AS no_doc,
                SUM(CASE WHEN (fetched_updated IS NULL OR fetched_updated != updated) AND failed_at IS NULL THEN 1 ELSE 0 END) AS pending,
                SUM(CASE WHEN (fetched_updated IS NULL OR fetched_updated != updated) AND failed_at IS NOT NULL THEN 1 ELSE 0 END) AS failed
               FROM decisions"""
        ).fetchone()
        total, current_doc, no_doc, pending, failed = (x or 0 for x in row)
        active_total = total
        withdrawn_total = 0
        withdrawn_retained = 0
        withdrawn_purged = 0

    live_total: str | None = None
    if not offline:
        stop = threading.Event()
        probe = RechtspraakClient(RateLimiter(5.0), stop, timeout=10.0)
        try:
            status, body = probe.get(SEARCH_PATH, params=[("return", "DOC"), ("max", "1")])
            if status == 200:
                reported, _upd, _entries = parse_atom_feed(body)
                live_total = f"{reported:,}"
        except Exception as exc:
            live_total = f"unavailable ({exc})"
        finally:
            probe.close()

    print("Rechtspraak Open Data status")
    print(f"  Last full index:  {get_state(conn, 'last_full_index_at', 'never')}")
    print(f"  Sync watermark:   {get_state(conn, 'last_sync_utc', 'none')}")
    print(f"  Indexed total:    {get_state(conn, 'last_remote_total', 'unknown')} (at last full index)")
    if live_total is not None:
        print(f"  Live source now:  {live_total} (return=DOC)")
    if get_state(conn, "index_in_progress"):
        print(f"  Index in flight:  run {get_state(conn, 'index_in_progress')} at offset {get_state(conn, 'index_offset', '0')}")
    print(f"  Indexed ECLIs:    {total:,} (active: {active_total:,}, withdrawn: {withdrawn_total:,})")
    print(f"  Active (XML):     {current_doc:,}")
    print(f"  No full text:     {no_doc:,}")
    print(f"  Pending:          {pending:,}")
    print(f"  Failed:           {failed:,}")
    print(f"  Withdrawn:        {withdrawn_total:,} (retained XML: {withdrawn_retained:,}, purged/no XML: {withdrawn_purged:,})")

    if verify:
        expected = {
            ecli_rel_path(r[0])
            for r in conn.execute("SELECT ecli FROM decisions WHERE has_doc = 1")
        }
        on_disk: set[str] = set()
        total_bytes = 0
        empty = 0
        if xml_dir.exists():
            for year_dir in xml_dir.iterdir():
                if not year_dir.is_dir():
                    continue
                with os.scandir(year_dir) as it:
                    for entry in it:
                        if entry.name.endswith(".xml") and not entry.name.startswith("."):
                            rel = f"{year_dir.name}/{entry.name}"
                            on_disk.add(rel)
                            sz = entry.stat().st_size
                            total_bytes += sz
                            if sz == 0:
                                empty += 1
        missing_files = len(expected - on_disk)
        orphan_files = len(on_disk - expected)
        print(f"  Disk XML files:   {len(on_disk):,} ({total_bytes / (1024**3):.2f} GiB)")
        print(f"  Missing on disk:  {missing_files:,}")
        print(f"  Orphan on disk:   {orphan_files:,}")
        print(f"  Empty XML files:  {empty:,}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mirror and update Dutch court decisions with full text from data.rechtspraak.nl.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("fetch", "Build a complete mirror from nothing (resumes safely if interrupted)"),
        ("update", "Bring an existing mirror up to date (additions, replacements, withdrawals)"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--data-dir", type=Path, default=Path("data/rechtspraak"), help="Data directory (default: data/rechtspraak)")
        p.add_argument("--rate", type=float, default=DEFAULT_RATE, help=f"Max requests/second (default: {DEFAULT_RATE}, API cap: 10)")
        p.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help=f"Concurrent download workers (default: {DEFAULT_WORKERS})")
        p.add_argument("--retry-failed", action="store_true", help="Retry previously failed downloads")
        p.add_argument(
            "--purge-withdrawn",
            action="store_true",
            help="Delete local XML files for withdrawn decisions while keeping their tombstone rows",
        )
        if name == "fetch":
            p.add_argument("--reindex", action="store_true", help="Force a fresh full index scan even when resuming pending downloads")

    p_status = sub.add_parser("status", help="Print sync status and counts")
    p_status.add_argument("--data-dir", type=Path, default=Path("data/rechtspraak"), help="Data directory (default: data/rechtspraak)")
    p_status.add_argument("--verify", action="store_true", help="Cross-check index.sqlite against XML files on disk")
    p_status.add_argument("--offline", action="store_true", help="Skip live count query against data.rechtspraak.nl")

    p_purge = sub.add_parser(
        "purge-withdrawn",
        help="Delete local XML files for withdrawn decisions while keeping tombstone rows",
    )
    p_purge.add_argument("--data-dir", type=Path, default=Path("data/rechtspraak"), help="Data directory (default: data/rechtspraak)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    data_dir: Path = args.data_dir
    xml_dir = data_dir / "xml"
    readonly = args.command == "status"
    if args.command == "purge-withdrawn" and not (data_dir / "index.sqlite").exists():
        print(f"No database at {data_dir / 'index.sqlite'}", file=sys.stderr)
        return 1
    try:
        conn = open_db(data_dir, readonly=readonly)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame) -> None:
        if not stop_event.is_set():
            log.info("Received signal %d; finishing in-flight requests and saving state...", signum)
            stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    client: RechtspraakClient | None = None
    try:
        if args.command == "status":
            show_status(conn, xml_dir, verify=args.verify, offline=args.offline)
            return 0

        if args.command == "purge-withdrawn":
            purged = purge_withdrawn(conn, xml_dir)
            log.info("Purged %d local XML files for withdrawn decisions", purged)
            return 0

        if args.rate > 10.0:
            log.warning("Clamping --rate from %.1f to 10.0 (Rechtspraak Open Data limit)", args.rate)
            args.rate = 10.0

        limiter = RateLimiter(args.rate)
        client = RechtspraakClient(limiter, stop_event)

        if args.command == "fetch":
            pending = conn.execute(
                "SELECT COUNT(*) FROM decisions WHERE status = 'active' AND (fetched_updated IS NULL OR fetched_updated != updated)"
            ).fetchone()[0]
            last_full = get_state(conn, "last_full_index_at")
            index_in_progress = get_state(conn, "index_in_progress")

            need_index = args.reindex or bool(index_in_progress) or not last_full
            if not need_index and pending == 0:
                need_index = True
            elif not need_index and last_full:
                age = datetime.now(timezone.utc) - parse_utc(last_full)
                if age > timedelta(hours=24):
                    need_index = True
                else:
                    log.info(
                        "Resuming %d pending downloads from full index at %s (pass --reindex to re-scan first)",
                        pending,
                        last_full,
                    )

            if need_index:
                full_index_scan(conn, xml_dir, client, purge=args.purge_withdrawn)
            elif args.purge_withdrawn:
                purged = purge_withdrawn(conn, xml_dir)
                if purged:
                    log.info("Purged %d local XML files for withdrawn decisions", purged)

            if not stop_event.is_set():
                download_pending(
                    conn,
                    xml_dir,
                    client,
                    args.workers,
                    stop_event,
                    retry_failed=args.retry_failed,
                    purge=args.purge_withdrawn,
                )

        elif args.command == "update":
            incremental_index_update(conn, xml_dir, client, purge=args.purge_withdrawn)
            if not stop_event.is_set():
                download_pending(
                    conn,
                    xml_dir,
                    client,
                    args.workers,
                    stop_event,
                    retry_failed=True,
                    purge=args.purge_withdrawn,
                )

        return 130 if stop_event.is_set() else 0
    except InterruptedError:
        log.info("Interrupted cleanly; rerun the same command to resume.")
        return 130
    finally:
        if client is not None:
            client.close()
        close_db(conn, readonly=readonly)


if __name__ == "__main__":
    sys.exit(main())
