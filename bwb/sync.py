#!/usr/bin/env python3
"""Download and maintain a local mirror of Dutch legislation (Basiswettenbestand).

Source: KOOP / overheid.nl (CC0 public domain open data)
  - SRU index:   https://zoekservice.overheid.nl/sru/Search?x-connection=BWB
  - Repository:  https://repository.officiele-overheidspublicaties.nl/bwb/

Usage:
  python3 bwb/sync.py fetch  --data-dir /path/to/bwb [--scope current|all]
  python3 bwb/sync.py update --data-dir /path/to/bwb
  python3 bwb/sync.py status --data-dir /path/to/bwb
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import http.client
import json
import os
import random
import re
import shutil
import signal
import sys
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

SRU_URL = "https://zoekservice.overheid.nl/sru/Search"
SRU_PAGE_SIZE = 1000
USER_AGENT = "dutch-law-data/1.0 (+https://wetten.overheid.nl open data mirror)"
DEFAULT_WORKERS = 8
DEFAULT_RATE = 10.0
REQUEST_TIMEOUT = 60
MAX_RETRIES = 6

NS = {
    "srw": "http://www.loc.gov/zing/srw/",
    "gzd": "http://standaarden.overheid.nl/sru",
    "dcterms": "http://purl.org/dc/terms/",
    "overheid": "http://standaarden.overheid.nl/owms/terms/",
    "overheidbwb": "http://standaarden.overheid.nl/bwb/terms/",
    "zr": "http://explain.z3950.org/dtd/2.0/",
}

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_json_atomic(path: Path, obj: Any) -> None:
    write_atomic(path, (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


class RateLimiter:
    """Thread-safe pacing limiter with gentle backoff on server pressure."""

    def __init__(self, rate: float) -> None:
        self._lock = threading.Lock()
        self._rate = max(rate, 0.0)
        self._next_time = 0.0

    def wait(self, stop_event: threading.Event | None = None) -> None:
        if self._rate <= 0:
            return
        with self._lock:
            now = time.monotonic()
            interval = 1.0 / self._rate
            if now < self._next_time:
                delay = self._next_time - now
                self._next_time += interval
            else:
                delay = 0.0
                self._next_time = now + interval
        if delay > 0:
            if stop_event is not None:
                stop_event.wait(delay)
            else:
                time.sleep(delay)

    def slow_down(self) -> float:
        with self._lock:
            if self._rate > 2.0:
                self._rate = max(2.0, self._rate * 0.7)
            return self._rate


class PermanentHttpError(RuntimeError):
    def __init__(self, status: int, url: str) -> None:
        super().__init__(f"HTTP {status} for {url}")
        self.status = status
        self.url = url


class HttpPool:
    """Thread-local HTTP/HTTPS keep-alive connection pool using stdlib only."""

    def __init__(
        self,
        timeout: int = REQUEST_TIMEOUT,
        limiter: RateLimiter | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._timeout = timeout
        self._limiter = limiter
        self._stop = stop_event
        self._local = threading.local()
        self._lock = threading.Lock()
        self._all_conns: list[http.client.HTTPConnection] = []

    def _get_conn(self, scheme: str, host: str, port: int | None) -> http.client.HTTPConnection:
        conns: dict[tuple[str, str, int | None], http.client.HTTPConnection] = getattr(
            self._local, "conns", None
        )
        if conns is None:
            conns = {}
            self._local.conns = conns
        key = (scheme, host, port)
        conn = conns.get(key)
        if conn is None:
            if scheme == "https":
                conn = http.client.HTTPSConnection(host, port, timeout=self._timeout)
            else:
                conn = http.client.HTTPConnection(host, port, timeout=self._timeout)
            conns[key] = conn
            with self._lock:
                self._all_conns.append(conn)
        return conn

    def _drop_conn(self, scheme: str, host: str, port: int | None) -> None:
        conns = getattr(self._local, "conns", None)
        if not conns:
            return
        conn = conns.pop((scheme, host, port), None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def close_all(self) -> None:
        with self._lock:
            for conn in self._all_conns:
                try:
                    conn.close()
                except Exception:
                    pass
            self._all_conns.clear()

    def get(self, url: str, max_retries: int = MAX_RETRIES) -> bytes:
        current_url = url
        redirects = 0
        for attempt in range(max_retries + 1):
            if self._stop is not None and self._stop.is_set():
                raise InterruptedError("cancelled")
            if self._limiter is not None:
                self._limiter.wait(self._stop)

            parts = urllib.parse.urlsplit(current_url)
            scheme = parts.scheme or "https"
            host = parts.hostname or ""
            port = parts.port
            target = parts.path or "/"
            if parts.query:
                target = f"{target}?{parts.query}"

            try:
                conn = self._get_conn(scheme, host, port)
                conn.request(
                    "GET",
                    target,
                    headers={
                        "User-Agent": USER_AGENT,
                        "Accept-Encoding": "gzip",
                        "Connection": "keep-alive",
                    },
                )
                resp = conn.getresponse()
                raw = resp.read()
                status = resp.status
                headers = resp.headers
            except (
                http.client.HTTPException,
                OSError,
                TimeoutError,
            ) as exc:
                self._drop_conn(scheme, host, port)
                if attempt >= max_retries:
                    raise RuntimeError(f"Network error for {current_url}: {exc}") from exc
                self._sleep_backoff(attempt)
                continue

            if status in (301, 302, 303, 307, 308):
                loc = headers.get("Location")
                if loc and redirects < 5:
                    current_url = urllib.parse.urljoin(current_url, loc)
                    redirects += 1
                    continue
                raise PermanentHttpError(status, current_url)

            if status == 200:
                cl = headers.get("Content-Length")
                if cl is not None and cl.isdigit() and len(raw) != int(cl):
                    self._drop_conn(scheme, host, port)
                    if attempt >= max_retries:
                        raise RuntimeError(
                            f"Truncated response for {current_url}: got {len(raw)} of {cl} bytes"
                        )
                    self._sleep_backoff(attempt)
                    continue
                if headers.get("Content-Encoding", "").lower() == "gzip":
                    try:
                        return gzip.decompress(raw)
                    except OSError as exc:
                        self._drop_conn(scheme, host, port)
                        if attempt >= max_retries:
                            raise RuntimeError(f"Corrupt gzip for {current_url}: {exc}") from exc
                        self._sleep_backoff(attempt)
                        continue
                return raw

            if status in RETRYABLE_STATUS:
                self._drop_conn(scheme, host, port)
                if status in (429, 503) and self._limiter is not None:
                    new_rate = self._limiter.slow_down()
                    log(f"HTTP {status} from {host}; pacing reduced to {new_rate:.1f} req/s")
                if attempt >= max_retries:
                    raise RuntimeError(f"HTTP {status} for {current_url} after {max_retries} retries")
                retry_after = headers.get("Retry-After")
                delay = None
                if retry_after and retry_after.isdigit():
                    delay = min(float(retry_after), 60.0)
                self._sleep_backoff(attempt, override=delay)
                continue

            raise PermanentHttpError(status, current_url)

        raise RuntimeError(f"Exhausted retries for {current_url}")

    def _sleep_backoff(self, attempt: int, override: float | None = None) -> None:
        delay = override if override is not None else min(30.0, (1.5 * (2**attempt)) + random.uniform(0.0, 0.8))
        if self._stop is not None:
            self._stop.wait(delay)
        else:
            time.sleep(delay)


def sru_explain(pool: HttpPool) -> dict[str, Any]:
    params = urllib.parse.urlencode(
        {"operation": "explain", "version": "1.2", "x-connection": "BWB"}
    )
    root = ET.fromstring(pool.get(f"{SRU_URL}?{params}"))
    db = root.find(".//zr:database", NS)
    num_recs = int(db.attrib["numRecs"]) if db is not None and "numRecs" in db.attrib else None
    last_update_raw = db.attrib.get("lastUpdate", "") if db is not None else ""
    date_mod = root.findtext(".//zr:dateModified", namespaces=NS) or ""
    last_update = date_mod or (last_update_raw[:10] if len(last_update_raw) >= 10 else "")
    return {
        "total_records": num_recs,
        "last_update": last_update,
        "last_update_raw": last_update_raw,
    }


def _normalize_url(url: str | None) -> str:
    if not url:
        return ""
    u = url.strip()
    if u.startswith("http://repository.officiele-overheidspublicaties.nl/"):
        u = "https://" + u[len("http://") :]
    return u


def parse_sru_record(rec_el: ET.Element) -> dict[str, Any] | None:
    bwb_id = (rec_el.findtext(".//dcterms:identifier", namespaces=NS) or "").strip()
    if not bwb_id or not SAFE_ID_RE.match(bwb_id):
        return None

    toestand_url = _normalize_url(rec_el.findtext(".//overheidbwb:locatie_toestand", namespaces=NS))
    wti_url = _normalize_url(rec_el.findtext(".//overheidbwb:locatie_wti", namespaces=NS))
    manifest_url = _normalize_url(rec_el.findtext(".//overheidbwb:locatie_manifest", namespaces=NS))
    if not toestand_url:
        return None

    path_parts = [p for p in urllib.parse.urlsplit(toestand_url).path.split("/") if p]
    xml_filename = path_parts[-1] if path_parts else ""
    if not xml_filename or not SAFE_NAME_RE.match(xml_filename):
        return None

    # URL layout: /bwb/<BWB_ID>/<VERSION>/xml/<BWB_ID>_<VERSION>.xml
    version = path_parts[-3] if len(path_parts) >= 3 and path_parts[-2] == "xml" else xml_filename.removesuffix(".xml")

    rechtsgebieden = [
        el.text.strip()
        for el in rec_el.findall(".//overheidbwb:rechtsgebied", NS)
        if el.text and el.text.strip()
    ]
    overheidsdomeinen = [
        el.text.strip()
        for el in rec_el.findall(".//overheidbwb:overheidsdomein", NS)
        if el.text and el.text.strip()
    ]

    return {
        "bwb_id": bwb_id,
        "version": version,
        "xml_filename": xml_filename,
        "title": (rec_el.findtext(".//dcterms:title", namespaces=NS) or "").strip(),
        "type": (rec_el.findtext(".//dcterms:type", namespaces=NS) or "").strip(),
        "language": (rec_el.findtext(".//dcterms:language", namespaces=NS) or "").strip(),
        "authority": (rec_el.findtext(".//overheid:authority", namespaces=NS) or "").strip(),
        "modified": (rec_el.findtext(".//dcterms:modified", namespaces=NS) or "").strip(),
        "created": (rec_el.findtext(".//dcterms:created", namespaces=NS) or "").strip(),
        "valid_from": (rec_el.findtext(".//overheidbwb:geldigheidsperiode_startdatum", namespaces=NS) or "").strip(),
        "valid_until": (rec_el.findtext(".//overheidbwb:geldigheidsperiode_einddatum", namespaces=NS) or "").strip(),
        "visible_from": (rec_el.findtext(".//overheidbwb:zichtperiode_startdatum", namespaces=NS) or "").strip(),
        "visible_until": (rec_el.findtext(".//overheidbwb:zichtperiode_einddatum", namespaces=NS) or "").strip(),
        "toestand_uri": (rec_el.findtext(".//overheidbwb:toestand", namespaces=NS) or "").strip(),
        "rechtsgebieden": rechtsgebieden,
        "overheidsdomeinen": overheidsdomeinen,
        "toestand_url": toestand_url,
        "wti_url": wti_url,
        "manifest_url": manifest_url,
    }


def sru_query_all(
    pool: HttpPool,
    query: str,
    stop_event: threading.Event | None = None,
    quiet: bool = False,
) -> tuple[int, list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    start = 1
    reported_total = 0
    page = 0

    while True:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("cancelled during SRU pagination")
        params = urllib.parse.urlencode(
            {
                "operation": "searchRetrieve",
                "version": "1.2",
                "x-connection": "BWB",
                "query": query,
                "maximumRecords": str(SRU_PAGE_SIZE),
                "startRecord": str(start),
            }
        )
        root = ET.fromstring(pool.get(f"{SRU_URL}?{params}"))
        num_text = root.findtext("srw:numberOfRecords", namespaces=NS)
        if page == 0:
            reported_total = int(num_text) if num_text and num_text.isdigit() else 0
            if reported_total == 0:
                return 0, []

        recs_el = root.findall(".//srw:record", NS)
        for rec_el in recs_el:
            rec = parse_sru_record(rec_el)
            if rec is not None:
                records.append(rec)

        page += 1
        if not quiet and (page == 1 or page % 10 == 0 or len(records) >= reported_total):
            log(f"SRU catalog ({query}): {len(records):,}/{reported_total:,} records (page {page})")

        nxt_text = root.findtext("srw:nextRecordPosition", namespaces=NS)
        if not nxt_text or not nxt_text.isdigit():
            break
        nxt = int(nxt_text)
        if nxt <= start or nxt > reported_total:
            break
        start = nxt

    return reported_total, records


def is_in_force(rec: dict[str, Any], on_date: str) -> bool:
    vf = rec.get("valid_from", "")
    vu = rec.get("valid_until", "")
    if vf and vf > on_date:
        return False
    if vu and vu != "9999-12-31" and vu < on_date:
        return False
    return True


def record_key(rec: dict[str, Any]) -> tuple[str, str]:
    return (rec["bwb_id"], rec["xml_filename"])


def save_catalog(path: Path, records: list[dict[str, Any]]) -> None:
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in records:
        dedup[record_key(rec)] = rec
    ordered = sorted(
        dedup.values(),
        key=lambda r: (r["bwb_id"], r.get("valid_from", ""), r["xml_filename"]),
    )
    lines = [json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in ordered]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    write_atomic(path, payload)


def load_catalog(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_download_plan(
    data_dir: Path,
    records: list[dict[str, Any]],
    as_of_date: str,
) -> list[tuple[int, str, Path]]:
    """Build deduplicated (priority, url, dest_path) list.

    Priority 0 = currently in force regulations (XML + manifest + WTI).
    Priority 1 = historical versions and repealed regulations.
    """
    reg_root = data_dir / "regulations"
    tasks: dict[Path, tuple[int, str]] = {}

    def add(dest: Path, url: str, priority: int) -> None:
        if not url:
            return
        existing = tasks.get(dest)
        if existing is None or priority < existing[0]:
            tasks[dest] = (priority, url)

    for rec in records:
        bwb_id = rec["bwb_id"]
        prio = 0 if is_in_force(rec, as_of_date) else 1
        reg_dir = reg_root / bwb_id
        add(reg_dir / rec["xml_filename"], rec["toestand_url"], prio)
        if rec.get("manifest_url"):
            add(reg_dir / "manifest.xml", rec["manifest_url"], prio)
        if rec.get("wti_url"):
            add(reg_dir / f"{bwb_id}.WTI", rec["wti_url"], prio)

    plan = [(prio, url, dest) for dest, (prio, url) in tasks.items()]
    plan.sort(key=lambda item: (item[0], str(item[2])))
    return plan


def download_files(
    pool: HttpPool,
    plan: list[tuple[int, str, Path]],
    *,
    workers: int,
    overwrite: bool,
    stop_event: threading.Event,
    state_path: Path | None = None,
    state_template: dict[str, Any] | None = None,
) -> tuple[int, int, list[dict[str, Any]]]:
    """Download planned files concurrently. Returns (downloaded, skipped, errors)."""
    total = len(plan)
    to_fetch: list[tuple[str, Path]] = []
    skipped = 0

    for _prio, url, dest in plan:
        if not overwrite and dest.exists() and dest.stat().st_size > 0:
            skipped += 1
        else:
            to_fetch.append((url, dest))

    if not to_fetch:
        log(f"All {total:,} files already present on disk (skipped {skipped:,}).")
        return 0, skipped, []

    log(f"Downloading {len(to_fetch):,} files ({skipped:,} already present, {total:,} total) with {workers} workers")

    downloaded = 0
    bytes_downloaded = 0
    errors: list[dict[str, Any]] = []
    lock = threading.Lock()
    start_ts = time.monotonic()
    last_log_ts = start_ts
    last_state_ts = start_ts

    def fetch_one(url: str, dest: Path) -> tuple[int, dict[str, Any] | None]:
        rel = f"{dest.parent.name}/{dest.name}"
        try:
            body = pool.get(url)
            if not body:
                return 0, {"url": url, "dest": rel, "error": "empty response body"}
            write_atomic(dest, body)
            return len(body), None
        except InterruptedError:
            return 0, None
        except PermanentHttpError as exc:
            # The repository itself does not serve this file (dead link or redirect loop at the source).
            return 0, {"url": url, "dest": rel, "error": str(exc), "unavailable": True}
        except Exception as exc:
            return 0, {"url": url, "dest": rel, "error": str(exc)}

    def maybe_checkpoint(force: bool = False) -> None:
        nonlocal last_log_ts, last_state_ts
        now = time.monotonic()
        done_now = downloaded + len(errors)
        if force or (now - last_log_ts) >= 10.0:
            elapsed = max(now - start_ts, 0.001)
            fps = downloaded / elapsed
            mbps = (bytes_downloaded / (1024 * 1024)) / elapsed
            rem = len(to_fetch) - done_now
            eta_s = (rem / fps) if fps > 0 else 0
            eta_str = f"{int(eta_s // 60)}m{int(eta_s % 60):02d}s" if fps > 0 else "?"
            pct = ((skipped + done_now) / total * 100.0) if total else 100.0
            log(
                f"progress: {skipped + done_now:,}/{total:,} ({pct:.1f}%) | "
                f"ok={downloaded:,} skip={skipped:,} err={len(errors):,} | "
                f"{fps:.1f} files/s | {mbps:.2f} MB/s | ETA {eta_str}"
            )
            last_log_ts = now
        if state_path and state_template and (force or (now - last_state_ts) >= 30.0):
            snap = dict(state_template)
            snap["files_expected"] = total
            snap["files_present"] = skipped + downloaded
            snap["errors"] = len(errors)
            snap["complete"] = False
            snap["updated_at"] = utc_now_iso()
            write_json_atomic(state_path, snap)
            last_state_ts = now

    chunk_size = max(workers * 200, 1000)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for offset in range(0, len(to_fetch), chunk_size):
            if stop_event.is_set():
                break
            chunk = to_fetch[offset : offset + chunk_size]
            futures = [ex.submit(fetch_one, url, dest) for url, dest in chunk]
            for fut in concurrent.futures.as_completed(futures):
                nbytes, err = fut.result()
                with lock:
                    if err is not None:
                        errors.append(err)
                    elif nbytes > 0:
                        downloaded += 1
                        bytes_downloaded += nbytes
                    maybe_checkpoint(force=False)

    maybe_checkpoint(force=True)
    return downloaded, skipped, errors


def write_errors(path: Path, errors: list[dict[str, Any]]) -> None:
    if not errors:
        path.unlink(missing_ok=True)
        return
    payload = ("\n".join(json.dumps(e, ensure_ascii=False) for e in errors) + "\n").encode("utf-8")
    write_atomic(path, payload)


def install_signal_handlers(stop_event: threading.Event) -> None:
    def _handle(signum: int, _frame: Any) -> None:
        if not stop_event.is_set():
            log(f"Received signal {signum}; finishing in-flight requests and saving state...")
            stop_event.set()

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)


def cmd_fetch(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = data_dir / "catalog.jsonl"
    state_path = data_dir / "state.json"
    errors_path = data_dir / "errors.jsonl"

    stop_event = threading.Event()
    install_signal_handlers(stop_event)

    sru_pool = HttpPool(timeout=REQUEST_TIMEOUT, limiter=RateLimiter(2.0), stop_event=stop_event)
    dl_pool = HttpPool(timeout=REQUEST_TIMEOUT, limiter=RateLimiter(args.rate), stop_event=stop_event)

    try:
        as_of_date = args.date or date.today().isoformat()
        info = sru_explain(sru_pool)
        sru_last_update = info["last_update"] or as_of_date
        log(
            f"BWB SRU live: {info['total_records']:,} total records, "
            f"lastUpdate={sru_last_update}, scope={args.scope}, date={as_of_date}"
        )

        existing_state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        can_reuse = (
            not args.refresh_catalog
            and catalog_path.exists()
            and existing_state.get("scope") == args.scope
            and existing_state.get("as_of_date") == as_of_date
            and existing_state.get("sru_last_update") == sru_last_update
            and existing_state.get("catalog_records", 0) > 0
            and existing_state.get("catalog_records") == existing_state.get("sru_reported_records")
        )

        if can_reuse:
            records = load_catalog(catalog_path)
            reported_total = existing_state["sru_reported_records"]
            log(f"Reusing existing catalog ({len(records):,} records for {sru_last_update})")
        else:
            query = (
                f"overheidbwb.geldigheidsdatum={as_of_date}"
                if args.scope == "current"
                else "cql.allRecords=1"
            )
            reported_total, records = sru_query_all(sru_pool, query, stop_event=stop_event)
            save_catalog(catalog_path, records)
            records = load_catalog(catalog_path)
            log(f"Saved catalog: {len(records):,} unique toestanden (SRU reported {reported_total:,})")

        unique_regs = len({r["bwb_id"] for r in records})
        plan = build_download_plan(data_dir, records, as_of_date)

        state = {
            "source": "bwb",
            "scope": args.scope,
            "as_of_date": as_of_date,
            "sru_last_update": sru_last_update,
            "sru_reported_records": reported_total,
            "catalog_records": len(records),
            "unique_regulations": unique_regs,
            "files_expected": len(plan),
            "files_present": 0,
            "errors": 0,
            "complete": False,
            "updated_at": utc_now_iso(),
        }
        write_json_atomic(state_path, state)

        downloaded, skipped, errors = download_files(
            dl_pool,
            plan,
            workers=args.workers,
            overwrite=False,
            stop_event=stop_event,
            state_path=state_path,
            state_template=state,
        )

        write_errors(errors_path, errors)
        present = skipped + downloaded
        unavailable = sum(1 for e in errors if e.get("unavailable"))
        failed = len(errors) - unavailable
        complete = (not stop_event.is_set()) and failed == 0 and (present + unavailable == len(plan))
        state.update(
            {
                "files_present": present,
                "errors": failed,
                "unavailable_at_source": unavailable,
                "complete": complete,
                "updated_at": utc_now_iso(),
            }
        )
        write_json_atomic(state_path, state)

        log(
            f"Fetch {'complete' if complete else 'stopped/incomplete'}: "
            f"{present:,}/{len(plan):,} files present ({downloaded:,} new, {skipped:,} skipped, "
            f"{failed:,} errors, {unavailable:,} not served by the source), "
            f"{unique_regs:,} regulations, {len(records):,} toestanden."
        )
        if stop_event.is_set():
            return 130
        return 0 if complete else 1
    except InterruptedError:
        log("Interrupted cleanly; rerun the same command to resume.")
        return 130
    finally:
        sru_pool.close_all()
        dl_pool.close_all()


def cmd_update(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir).resolve()
    catalog_path = data_dir / "catalog.jsonl"
    state_path = data_dir / "state.json"
    errors_path = data_dir / "errors.jsonl"

    if not state_path.exists() or not catalog_path.exists():
        log(f"Error: {data_dir} is not an initialized BWB data directory (missing state.json or catalog.jsonl).")
        log("Run 'fetch' first or extract a BWB dump into this directory.")
        return 2

    state = json.loads(state_path.read_text(encoding="utf-8"))
    scope = args.scope or state.get("scope", "all")
    since = args.since or state.get("sru_last_update") or state.get("as_of_date")
    today = args.date or date.today().isoformat()

    if not since:
        log("Error: cannot determine previous sync date; pass --since YYYY-MM-DD.")
        return 2

    stop_event = threading.Event()
    install_signal_handlers(stop_event)

    sru_pool = HttpPool(timeout=REQUEST_TIMEOUT, limiter=RateLimiter(2.0), stop_event=stop_event)
    dl_pool = HttpPool(timeout=REQUEST_TIMEOUT, limiter=RateLimiter(args.rate), stop_event=stop_event)

    try:
        info = sru_explain(sru_pool)
        sru_last_update = info["last_update"] or today
        log(
            f"Updating BWB ({scope}) from {since} to {today} "
            f"(SRU total={info['total_records']:,}, lastUpdate={sru_last_update})"
        )

        catalog_map = {record_key(r): r for r in load_catalog(catalog_path)}
        mod_total, mod_records = sru_query_all(
            sru_pool, f"dcterms.modified>={since}", stop_event=stop_event
        )
        log(f"SRU returned {len(mod_records):,} modified records since {since} (reported {mod_total:,})")

        affected_ids: set[str] = {r["bwb_id"] for r in mod_records}
        by_id: dict[str, list[dict[str, Any]]] = {}
        for rec in mod_records:
            by_id.setdefault(rec["bwb_id"], []).append(rec)

        # In current-only mode, also catch regulations whose known valid_until passed without a fresh modified date.
        if scope == "current":
            expired_ids = {
                r["bwb_id"]
                for r in catalog_map.values()
                if not is_in_force(r, today) and r["bwb_id"] not in affected_ids
            }
            if expired_ids:
                log(f"Checking {len(expired_ids):,} locally expired regulations against SRU")
                for bwb_id in sorted(expired_ids):
                    _n, recs = sru_query_all(
                        sru_pool,
                        f"dcterms.identifier=={bwb_id} and overheidbwb.geldigheidsdatum={today}",
                        stop_event=stop_event,
                        quiet=True,
                    )
                    affected_ids.add(bwb_id)
                    by_id[bwb_id] = recs

        records_to_download: list[dict[str, Any]] = []
        reg_root = data_dir / "regulations"
        removed_files = 0
        removed_dirs = 0

        if scope == "current":
            for bwb_id in sorted(affected_ids):
                # Re-querying is only needed if modified batch might not have included the active version;
                # check if any returned record is active today, else verify with SRU.
                candidates = [r for r in by_id.get(bwb_id, []) if is_in_force(r, today)]
                if not candidates:
                    _n, live_cur = sru_query_all(
                        sru_pool,
                        f"dcterms.identifier=={bwb_id} and overheidbwb.geldigheidsdatum={today}",
                        stop_event=stop_event,
                        quiet=True,
                    )
                    candidates = [r for r in live_cur if is_in_force(r, today)]

                # Remove old catalog entries for this regulation
                old_keys = [k for k in catalog_map if k[0] == bwb_id]
                old_xmls = {k[1] for k in old_keys}
                for k in old_keys:
                    del catalog_map[k]

                new_xmls = {r["xml_filename"] for r in candidates}
                for r in candidates:
                    catalog_map[record_key(r)] = r
                    records_to_download.append(r)

                reg_dir = reg_root / bwb_id
                if not candidates:
                    if reg_dir.exists():
                        shutil.rmtree(reg_dir)
                        removed_dirs += 1
                else:
                    for stale_xml in old_xmls - new_xmls:
                        stale_path = reg_dir / stale_xml
                        if stale_path.exists():
                            stale_path.unlink()
                            removed_files += 1
        else:
            for rec in mod_records:
                catalog_map[record_key(rec)] = rec
                records_to_download.append(rec)

        plan = build_download_plan(data_dir, records_to_download, today)
        downloaded, skipped, errors = download_files(
            dl_pool,
            plan,
            workers=args.workers,
            overwrite=True,
            stop_event=stop_event,
        )

        write_errors(errors_path, errors)
        all_records = list(catalog_map.values())
        save_catalog(catalog_path, all_records)
        full_plan = build_download_plan(data_dir, all_records, today)
        present_total = sum(1 for _p, _u, dest in full_plan if dest.exists() and dest.stat().st_size > 0)
        unique_regs = len({r["bwb_id"] for r in all_records})

        # Only advance sru_last_update if this update completed with zero retryable errors
        unavailable = sum(1 for e in errors if e.get("unavailable"))
        failed = len(errors) - unavailable
        new_last_update = sru_last_update if (failed == 0 and not stop_event.is_set()) else since
        missing_total = len(full_plan) - present_total
        complete = (not stop_event.is_set()) and failed == 0 and missing_total <= max(
            unavailable, state.get("unavailable_at_source", 0)
        )

        state.update(
            {
                "scope": scope,
                "as_of_date": today,
                "sru_last_update": new_last_update,
                "sru_reported_records": info["total_records"] if scope == "all" else len(all_records),
                "catalog_records": len(all_records),
                "unique_regulations": unique_regs,
                "files_expected": len(full_plan),
                "files_present": present_total,
                "errors": failed,
                "unavailable_at_source": missing_total if complete else unavailable,
                "complete": complete,
                "updated_at": utc_now_iso(),
            }
        )
        write_json_atomic(state_path, state)

        log(
            f"Update {'complete' if complete else 'incomplete'}: "
            f"refreshed {downloaded:,} files across {len(affected_ids):,} regulations "
            f"(removed {removed_files:,} superseded XMLs, {removed_dirs:,} repealed dirs, {len(errors):,} errors). "
            f"Corpus now: {unique_regs:,} regulations, {len(all_records):,} toestanden, "
            f"{present_total:,}/{len(full_plan):,} files present."
        )
        if stop_event.is_set():
            return 130
        return 0 if complete else 1
    except InterruptedError:
        log("Update interrupted; state cursor was not advanced so rerunning update is safe.")
        return 130
    finally:
        sru_pool.close_all()
        dl_pool.close_all()


def cmd_status(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir).resolve()
    state_path = data_dir / "state.json"
    catalog_path = data_dir / "catalog.jsonl"

    if not state_path.exists():
        print(f"No state.json found in {data_dir}")
        return 1

    state = json.loads(state_path.read_text(encoding="utf-8"))
    records = load_catalog(catalog_path)
    as_of = state.get("as_of_date", date.today().isoformat())
    plan = build_download_plan(data_dir, records, as_of)

    present = 0
    missing = 0
    total_bytes = 0
    for _prio, _url, dest in plan:
        if dest.exists():
            sz = dest.stat().st_size
            if sz > 0:
                present += 1
                total_bytes += sz
            else:
                missing += 1
        else:
            missing += 1

    print(f"Data dir:       {data_dir}")
    print(f"Scope:          {state.get('scope')}")
    print(f"As-of date:     {as_of}")
    print(f"SRU lastUpdate: {state.get('sru_last_update')}")
    print(f"Complete:       {state.get('complete')}")
    print(f"Catalog:        {len(records):,} toestanden across {len({r['bwb_id'] for r in records}):,} regulations")
    print(f"Files on disk:  {present:,}/{len(plan):,} ({missing:,} missing, {total_bytes / (1024**3):.2f} GiB)")
    print(f"Recorded errs:  {state.get('errors', 0)}")
    unavailable = state.get("unavailable_at_source", 0)
    print(f"Not served:     {unavailable} (files the source itself fails to serve; see errors.jsonl)")

    if not args.offline:
        pool = HttpPool(timeout=30)
        try:
            info = sru_explain(pool)
            live_cur_query = f"overheidbwb.geldigheidsdatum={date.today().isoformat()}"
            params = urllib.parse.urlencode(
                {
                    "operation": "searchRetrieve",
                    "version": "1.2",
                    "x-connection": "BWB",
                    "query": live_cur_query,
                    "maximumRecords": "1",
                }
            )
            root = ET.fromstring(pool.get(f"{SRU_URL}?{params}"))
            live_cur = int(root.findtext("srw:numberOfRecords", namespaces=NS) or 0)
            print(
                f"Live SRU now:   {info['total_records']:,} total toestanden, "
                f"{live_cur:,} currently in force (lastUpdate={info['last_update']})"
            )
        except Exception as exc:
            print(f"Live SRU check failed: {exc}")
        finally:
            pool.close_all()

    return 0 if missing <= unavailable else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sync.py",
        description="Fetch and keep current a local mirror of Dutch legislation (Basiswettenbestand / BWB).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Build a BWB mirror from scratch (or resume an interrupted run).")
    p_fetch.add_argument("--data-dir", required=True, help="Directory to store the BWB corpus.")
    p_fetch.add_argument(
        "--scope",
        choices=("all", "current"),
        default="all",
        help="'all' fetches every historical version (active laws first); 'current' fetches only regulations in force on --date.",
    )
    p_fetch.add_argument("--date", help="Reference date YYYY-MM-DD (default: today).")
    p_fetch.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help=f"Concurrent download workers (default: {DEFAULT_WORKERS}).")
    p_fetch.add_argument("--rate", type=float, default=DEFAULT_RATE, help=f"Max requests/second to the repository (default: {DEFAULT_RATE}).")
    p_fetch.add_argument("--refresh-catalog", action="store_true", help="Re-query SRU even if today's catalog.jsonl is already complete.")
    p_fetch.set_defaults(func=cmd_fetch)

    p_upd = sub.add_parser("update", help="Bring an existing BWB mirror up to date via SRU dcterms.modified.")
    p_upd.add_argument("--data-dir", required=True, help="Existing BWB corpus directory.")
    p_upd.add_argument("--scope", choices=("all", "current"), help="Override scope recorded in state.json.")
    p_upd.add_argument("--since", help="Override sync start date YYYY-MM-DD (default: sru_last_update from state.json).")
    p_upd.add_argument("--date", help="Reference date YYYY-MM-DD (default: today).")
    p_upd.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help=f"Concurrent download workers (default: {DEFAULT_WORKERS}).")
    p_upd.add_argument("--rate", type=float, default=DEFAULT_RATE, help=f"Max requests/second to the repository (default: {DEFAULT_RATE}).")
    p_upd.set_defaults(func=cmd_update)

    p_st = sub.add_parser("status", help="Verify local corpus files against catalog.jsonl and live SRU counts.")
    p_st.add_argument("--data-dir", required=True, help="BWB corpus directory.")
    p_st.add_argument("--offline", action="store_true", help="Skip live SRU count check.")
    p_st.set_defaults(func=cmd_status)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
