#!/usr/bin/env python3
"""
Download and update the GDPRhub wiki corpus via the MediaWiki API.

GDPRhub (https://gdprhub.eu) is maintained by noyb – European Center for Digital Rights.
All content is licensed under CC BY-NC-SA 4.0 (attribution, non-commercial, share-alike).

Uses only the Python standard library. Both `fetch` and `update` are safe to
interrupt and rerun.

Usage:
    python3 gdprhub/sync.py fetch  [--data-dir PATH]
    python3 gdprhub/sync.py update [--data-dir PATH]
    python3 gdprhub/sync.py status [--data-dir PATH]
"""

import argparse
import gzip
import json
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API_URL = "https://gdprhub.eu/api.php"
USER_AGENT = "dutch-law-data/1.0 (polite MediaWiki batch sync; maxlag=5)"

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
CATALOG_BATCH_SIZE = 500
CONTENT_BATCH_SIZE = 50
DEFAULT_RATE = 1.0  # requests per second (polite to noyb's server)
MAX_RETRIES = 6

LICENSE_NAME = "CC BY-NC-SA 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
ATTRIBUTION = "noyb – European Center for Digital Rights (https://gdprhub.eu)"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class RateLimiter:
    def __init__(self, rate_per_sec: float):
        self.min_interval = 1.0 / rate_per_sec if rate_per_sec > 0 else 0.0
        self.last_call = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        now = time.monotonic()
        wait_for = self.min_interval - (now - self.last_call)
        if wait_for > 0:
            time.sleep(wait_for)
        self.last_call = time.monotonic()


def api_get(params: dict, limiter: RateLimiter, timeout: int = 45) -> dict:
    query = dict(params)
    query.setdefault("format", "json")
    query.setdefault("formatversion", "2")
    query.setdefault("maxlag", "5")
    url = f"{API_URL}?{urllib.parse.urlencode(query)}"

    backoff = 2.0
    for attempt in range(1, MAX_RETRIES + 1):
        limiter.wait()
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                data = json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            delay = float(retry_after) if retry_after and retry_after.isdigit() else backoff
            if attempt == MAX_RETRIES:
                raise
            print(f"HTTP {exc.code}; retrying in {delay:.1f}s ({attempt}/{MAX_RETRIES})", file=sys.stderr)
            time.sleep(delay)
            backoff = min(backoff * 2, 60.0)
            continue
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            if attempt == MAX_RETRIES:
                raise
            print(f"Request error ({exc}); retrying in {backoff:.1f}s ({attempt}/{MAX_RETRIES})", file=sys.stderr)
            time.sleep(backoff)
            backoff = min(backoff * 2, 60.0)
            continue

        # MediaWiki maxlag or transient API error
        err = data.get("error")
        if err:
            code = err.get("code", "")
            if code == "maxlag" and attempt < MAX_RETRIES:
                delay = max(5.0, backoff)
                print(f"Server maxlag ({err.get('info', '')}); sleeping {delay:.1f}s", file=sys.stderr)
                time.sleep(delay)
                backoff = min(backoff * 2, 60.0)
                continue
            raise RuntimeError(f"MediaWiki API error {code}: {err.get('info', '')}")
        return data

    raise RuntimeError("Exhausted retries")


def init_db(data_dir: Path) -> sqlite3.Connection:
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "pages").mkdir(exist_ok=True)
    conn = sqlite3.connect(data_dir / "index.sqlite")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS pages (
            page_id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            kind TEXT,
            jurisdiction TEXT,
            authority TEXT,
            ecli TEXT,
            decision_date TEXT,
            gdpr_articles TEXT,
            latest_rev_id INTEGER NOT NULL,
            rev_timestamp TEXT,
            touched TEXT,
            length INTEGER,
            fetched_rev_id INTEGER,
            fetched_at TEXT,
            file_path TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_pages_kind ON pages(kind);
        CREATE INDEX IF NOT EXISTS idx_pages_jurisdiction ON pages(jurisdiction);
        CREATE INDEX IF NOT EXISTS idx_pages_ecli ON pages(ecli);
        CREATE INDEX IF NOT EXISTS idx_pages_pending
            ON pages(page_id) WHERE fetched_rev_id IS NULL OR fetched_rev_id != latest_rev_id;
        """
    )
    conn.executemany(
        "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
        [
            ("source", "GDPRhub"),
            ("source_url", "https://gdprhub.eu"),
            ("license", LICENSE_NAME),
            ("license_url", LICENSE_URL),
            ("attribution", ATTRIBUTION),
        ],
    )
    conn.commit()
    return conn


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))


def page_relpath(page_id: int) -> str:
    return f"pages/{page_id % 100:02d}/{page_id}.json"


def classify_and_extract(title: str, wikitext: str) -> tuple[str, dict]:
    """Classify a GDPRhub page and extract structured fields from its infobox template."""
    kind = "other"
    if "{{DPAdecisionBOX" in wikitext:
        kind = "dpa_decision"
    elif "{{COURTdecisionBOX" in wikitext:
        kind = "court_decision"
    elif "{{CJEUdecisionBOX" in wikitext:
        kind = "cjeu_decision"
    elif "{{EGCdecisionBOX" in wikitext:
        kind = "egc_decision"
    elif re.match(r"^Article \d+ GDPR\b", title):
        kind = "gdpr_article"
    elif "{{DPAbox" in wikitext:
        kind = "dpa_overview"

    def field(*names: str) -> str | None:
        for name in names:
            m = re.search(rf"^\|\s*{name}\s*=\s*([^\n|}}]*)", wikitext, re.IGNORECASE | re.MULTILINE)
            if m:
                val = m.group(1).strip()
                if val:
                    return val
        return None

    meta: dict[str, str] = {}
    jurisdiction = field("Jurisdiction")
    if jurisdiction:
        meta["jurisdiction"] = jurisdiction
    authority = field(
        "Authority_With_Country",
        "Authority_Name",
        "Court_With_Country",
        "Court_English_Name",
        "Court_Original_Name",
        "Court",
    )
    if authority:
        meta["authority"] = authority
    case_number = field("Case_Number_Name", "Case_Number")
    if case_number:
        meta["case_number"] = case_number
    ecli = field("ECLI")
    if ecli:
        meta["ecli"] = ecli
    decision_date = field("Decision_Date", "Date_of_Decision", "Date")
    if decision_date:
        meta["decision_date"] = decision_date
    articles = field("Relevant_Articles", "GDPR_Articles", "Articles")
    if not articles:
        found = sorted(set(re.findall(r"\[\[Article (\d+) GDPR", wikitext)), key=int)
        if found:
            articles = ",".join(found)
    if articles:
        meta["gdpr_articles"] = articles

    return kind, meta


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


def sync_catalog(conn: sqlite3.Connection, limiter: RateLimiter, prune: bool) -> tuple[int, int, int]:
    """Fetch the full non-redirect main-namespace catalog from MediaWiki."""
    site = api_get({"action": "query", "meta": "siteinfo", "siprop": "statistics|rightsinfo"}, limiter)
    stats = site.get("query", {}).get("statistics", {})
    rights = site.get("query", {}).get("rightsinfo", {})
    if "articles" in stats:
        set_meta(conn, "site_articles_reported", str(stats["articles"]))
    if "pages" in stats:
        set_meta(conn, "site_pages_reported", str(stats["pages"]))
    if rights.get("url"):
        set_meta(conn, "license_url", rights["url"])

    seen_ids: set[int] = set()
    cont = None
    batches = 0

    while True:
        params = {
            "action": "query",
            "generator": "allpages",
            "gapnamespace": "0",
            "gapfilterredir": "nonredirects",
            "gaplimit": str(CATALOG_BATCH_SIZE),
            "prop": "info",
        }
        if cont:
            params["gapcontinue"] = cont
        data = api_get(params, limiter)
        pages = data.get("query", {}).get("pages", [])
        batches += 1

        rows = []
        for p in pages:
            pid = int(p["pageid"])
            seen_ids.add(pid)
            rows.append(
                (
                    pid,
                    p["title"],
                    int(p.get("lastrevid", 0)),
                    p.get("touched"),
                    int(p.get("length", 0)),
                )
            )

        conn.executemany(
            """
            INSERT INTO pages (page_id, title, latest_rev_id, touched, length)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(page_id) DO UPDATE SET
                title = excluded.title,
                latest_rev_id = excluded.latest_rev_id,
                touched = excluded.touched,
                length = excluded.length
            """,
            rows,
        )
        conn.commit()
        print(f"Catalog batch {batches}: {len(seen_ids)} non-redirect pages listed", flush=True)

        cont = data.get("continue", {}).get("gapcontinue")
        if not cont:
            break

    removed = 0
    if prune and seen_ids:
        existing = conn.execute("SELECT page_id, file_path FROM pages").fetchall()
        stale = [(pid, fpath) for pid, fpath in existing if pid not in seen_ids]
        for pid, fpath in stale:
            if fpath:
                fp = Path(conn.execute("PRAGMA database_list").fetchone()[2]).parent / fpath
                if fp.exists():
                    fp.unlink()
            conn.execute("DELETE FROM pages WHERE page_id = ?", (pid,))
            removed += 1
        if removed:
            conn.commit()

    set_meta(conn, "catalog_nonredirect_ns0", str(len(seen_ids)))
    set_meta(conn, "last_catalog_at", utc_now())
    conn.commit()

    pending = conn.execute(
        "SELECT COUNT(*) FROM pages WHERE fetched_rev_id IS NULL OR fetched_rev_id != latest_rev_id"
    ).fetchone()[0]
    return len(seen_ids), pending, removed


def fetch_pending(conn: sqlite3.Connection, data_dir: Path, limiter: RateLimiter) -> int:
    """Download wikitext in batches of 50 for every new or updated page."""
    # Reconcile any rows marked fetched whose file is missing on disk.
    missing_files = []
    for pid, fpath in conn.execute("SELECT page_id, file_path FROM pages WHERE fetched_rev_id IS NOT NULL"):
        if not fpath or not (data_dir / fpath).exists():
            missing_files.append((pid,))
    if missing_files:
        conn.executemany("UPDATE pages SET fetched_rev_id = NULL WHERE page_id = ?", missing_files)
        conn.commit()

    pending_ids = [
        row[0]
        for row in conn.execute(
            """
            SELECT page_id FROM pages
            WHERE fetched_rev_id IS NULL OR fetched_rev_id != latest_rev_id
            ORDER BY page_id
            """
        )
    ]
    if not pending_ids:
        print("All pages are already up to date.", flush=True)
        return 0

    total = len(pending_ids)
    fetched = 0
    print(f"Downloading {total} pages in batches of {CONTENT_BATCH_SIZE}...", flush=True)

    for start in range(0, total, CONTENT_BATCH_SIZE):
        batch = pending_ids[start : start + CONTENT_BATCH_SIZE]
        data = api_get(
            {
                "action": "query",
                "pageids": "|".join(str(i) for i in batch),
                "prop": "revisions|info",
                "rvprop": "ids|timestamp|content",
                "rvslots": "main",
            },
            limiter,
        )
        now = utc_now()
        updates = []
        for p in data.get("query", {}).get("pages", []):
            if p.get("missing"):
                continue
            revs = p.get("revisions") or []
            if not revs:
                continue
            rev = revs[0]
            slot = (rev.get("slots") or {}).get("main") or {}
            wikitext = slot.get("content", "")
            pid = int(p["pageid"])
            title = p["title"]
            rev_id = int(rev["revid"])
            rev_ts = rev.get("timestamp")
            kind, meta = classify_and_extract(title, wikitext)
            rel = page_relpath(pid)
            payload = {
                "page_id": pid,
                "title": title,
                "url": f"https://gdprhub.eu/index.php?curid={pid}",
                "rev_id": rev_id,
                "rev_timestamp": rev_ts,
                "kind": kind,
                "metadata": meta,
                "license": LICENSE_NAME,
                "license_url": LICENSE_URL,
                "attribution": ATTRIBUTION,
                "fetched_at": now,
                "wikitext": wikitext,
            }
            write_json_atomic(data_dir / rel, payload)
            updates.append(
                (
                    title,
                    kind,
                    meta.get("jurisdiction"),
                    meta.get("authority"),
                    meta.get("ecli"),
                    meta.get("decision_date"),
                    meta.get("gdpr_articles"),
                    rev_id,
                    rev_ts,
                    rev_id,
                    now,
                    rel,
                    pid,
                )
            )
            fetched += 1

        conn.executemany(
            """
            UPDATE pages SET
                title = ?,
                kind = ?,
                jurisdiction = ?,
                authority = ?,
                ecli = ?,
                decision_date = ?,
                gdpr_articles = ?,
                latest_rev_id = ?,
                rev_timestamp = ?,
                fetched_rev_id = ?,
                fetched_at = ?,
                file_path = ?
            WHERE page_id = ?
            """,
            updates,
        )
        conn.commit()
        done = min(start + len(batch), total)
        if done % 250 == 0 or done == total:
            print(f"Progress: {done}/{total} ({fetched} written)", flush=True)

    return fetched


def write_license_file(data_dir: Path) -> None:
    text = (
        "GDPRhub Content License\n"
        "=======================\n\n"
        f"Source:      https://gdprhub.eu\n"
        f"Copyright:   {ATTRIBUTION}\n"
        f"License:     Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International ({LICENSE_NAME})\n"
        f"License URL: {LICENSE_URL}\n\n"
        "All content on GDPRhub is copyright noyb.eu and shared under CC BY-NC-SA 4.0.\n"
        "Redistribution and adaptation require attribution to noyb.eu / GDPRhub,\n"
        "non-commercial use only, and sharing adaptations under the same license.\n"
        "For use beyond CC BY-NC-SA 4.0, contact info@noyb.eu.\n"
    )
    (data_dir / "LICENSE.txt").write_text(text, encoding="utf-8")


def show_status(conn: sqlite3.Connection, data_dir: Path) -> None:
    meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    total = conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
    fetched = conn.execute(
        "SELECT COUNT(*) FROM pages WHERE fetched_rev_id IS NOT NULL AND fetched_rev_id = latest_rev_id"
    ).fetchone()[0]
    pending = total - fetched
    by_kind = conn.execute(
        "SELECT COALESCE(kind, 'unfetched'), COUNT(*) FROM pages GROUP BY kind ORDER BY COUNT(*) DESC"
    ).fetchall()
    by_jur = conn.execute(
        """
        SELECT jurisdiction, COUNT(*) FROM pages
        WHERE jurisdiction IS NOT NULL
        GROUP BY jurisdiction ORDER BY COUNT(*) DESC LIMIT 12
        """
    ).fetchall()

    disk_bytes = 0
    pages_dir = data_dir / "pages"
    if pages_dir.exists():
        for root, _, files in os.walk(pages_dir):
            for name in files:
                if name.endswith(".json"):
                    disk_bytes += os.path.getsize(os.path.join(root, name))

    print("GDPRhub corpus status")
    print(f"  Data dir:            {data_dir}")
    print(f"  License:             {meta.get('license', LICENSE_NAME)} ({meta.get('attribution', ATTRIBUTION)})")
    print(f"  Last sync:           {meta.get('last_sync_at', 'never')}")
    print(f"  Site articles (MW):  {meta.get('site_articles_reported', 'unknown')}")
    print(f"  Catalog (ns=0):      {total}")
    print(f"  Up to date:          {fetched}")
    print(f"  Pending:             {pending}")
    print(f"  Pages disk usage:    {disk_bytes / (1024 * 1024):.1f} MiB")
    if by_kind:
        print("\nBy page kind:")
        for kind, count in by_kind:
            print(f"  {kind:18s} {count:6d}")
    if by_jur:
        print("\nTop jurisdictions:")
        for jur, count in by_jur:
            print(f"  {jur:24s} {count:6d}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and update the GDPRhub corpus via MediaWiki API.")
    parser.add_argument("command", choices=["fetch", "update", "status"], help="Action to perform")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help=f"Data directory (default: {DEFAULT_DATA_DIR})")
    parser.add_argument("--rate", type=float, default=DEFAULT_RATE, help=f"Max API requests/sec (default: {DEFAULT_RATE})")
    args = parser.parse_args()

    conn = init_db(args.data_dir)
    limiter = RateLimiter(args.rate)

    try:
        if args.command == "status":
            show_status(conn, args.data_dir)
            return 0

        prune = args.command == "update"
        total, pending, removed = sync_catalog(conn, limiter, prune=prune)
        print(f"Catalog synced: {total} pages ({pending} to fetch, {removed} removed).", flush=True)
        written = fetch_pending(conn, args.data_dir, limiter)
        write_license_file(args.data_dir)
        set_meta(conn, "last_sync_at", utc_now())
        conn.commit()
        print(f"Done: {written} pages fetched.", flush=True)
        show_status(conn, args.data_dir)
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted; progress saved. Rerun the same command to resume.", file=sys.stderr)
        return 130
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
