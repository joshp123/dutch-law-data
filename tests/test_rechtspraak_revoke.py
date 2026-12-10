"""Unit tests for Rechtspraak withdrawal retention, reactivation, and purge behavior."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

SYNC_PATH = Path(__file__).resolve().parent.parent / "rechtspraak" / "sync.py"
_SPEC = importlib.util.spec_from_file_location("rechtspraak_sync", SYNC_PATH)
assert _SPEC is not None and _SPEC.loader is not None
rs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rs)


LEGACY_2026_12_10_SCHEMA = """
CREATE TABLE decisions (
    ecli            TEXT PRIMARY KEY,
    updated         TEXT NOT NULL,
    fetched_updated TEXT,
    has_doc         INTEGER,
    seen_run        INTEGER NOT NULL DEFAULT 0,
    failed_at       TEXT,
    last_error      TEXT
);

CREATE INDEX idx_decisions_pending
    ON decisions(ecli)
    WHERE fetched_updated IS NULL OR fetched_updated != updated;

CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def make_atom_feed(
    entries: list[tuple[str, str, str | None]],
    *,
    total: int | None = None,
    feed_updated: str = "2026-12-10T12:00:00Z",
) -> bytes:
    """Build a minimal Rechtspraak Atom search feed XML."""
    reported = len(entries) if total is None else total
    parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<feed xmlns="http://www.w3.org/2005/Atom">',
        f"<subtitle>Aantal gevonden ECLI's: {reported}</subtitle>",
        f"<updated>{feed_updated}</updated>",
    ]
    for ecli, updated, deleted in entries:
        attr = f' deleted="{deleted}"' if deleted else ""
        parts.append(f"<entry{attr}><id>{ecli}</id><updated>{updated}</updated></entry>")
    parts.append("</feed>")
    return "".join(parts).encode("utf-8")


def make_decision_xml(body_text: str = "Uitspraak tekst.") -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<open-rechtspraak xmlns="http://www.rechtspraak.nl/schema/rechtspraak-1.0">'
        f"<uitspraak><para>{body_text}</para></uitspraak>"
        "</open-rechtspraak>"
    ).encode("utf-8")


def make_metadata_only_xml() -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<open-rechtspraak xmlns="http://www.rechtspraak.nl/schema/rechtspraak-1.0">'
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"/>"
        "</open-rechtspraak>"
    ).encode("utf-8")


def write_xml(xml_dir: Path, ecli: str, payload: bytes | None = None) -> Path:
    path = rs.ecli_to_path(xml_dir, ecli)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(make_decision_xml(f"Body of {ecli}") if payload is None else payload)
    return path


class FakeLimiter:
    base_rate = 10.0
    rate = 10.0


class FakeClient:
    """In-memory stand-in for RechtspraakClient recording every request."""

    def __init__(self, responder) -> None:
        self.responder = responder
        self.limiter = FakeLimiter()
        self.calls: list[tuple[str, dict[str, str]]] = []
        self._lock = threading.Lock()

    def get(self, path: str, params=None) -> tuple[int, bytes]:
        param_dict = dict(params) if params else {}
        with self._lock:
            self.calls.append((path, param_dict))
        return self.responder(path, param_dict)

    def close(self) -> None:
        pass


class RechtspraakRevokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.xml_dir = self.data_dir / "xml"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _capture_status(self, conn: sqlite3.Connection, *, verify: bool = True) -> str:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rs.show_status(conn, self.xml_dir, verify=verify, offline=True)
        return buf.getvalue()

    def test_legacy_schema_migration(self) -> None:
        """A pre-revocation 2026-12-10 index.sqlite upgrades in place without losing data."""
        db_path = self.data_dir / "index.sqlite"
        legacy = sqlite3.connect(db_path)
        legacy.executescript(LEGACY_2026_12_10_SCHEMA)
        legacy.execute(
            "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run) VALUES (?, ?, ?, ?, ?)",
            ("ECLI:NL:HR:2025:1", "2025-05-01T10:00:00Z", "2025-05-01T10:00:00Z", 1, 1),
        )
        legacy.execute(
            "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run) VALUES (?, ?, ?, ?, ?)",
            ("ECLI:NL:HR:2025:2", "2025-05-02T10:00:00Z", None, None, 1),
        )
        legacy.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            ("last_sync_utc", "2025-05-02T10:00:00Z"),
        )
        legacy.commit()
        legacy.close()

        write_xml(self.xml_dir, "ECLI:NL:HR:2025:1")

        # Read-only status works cleanly even before any write migration runs.
        ro_conn = rs.open_db(self.data_dir, readonly=True)
        try:
            out = self._capture_status(ro_conn, verify=True)
            self.assertIn("Indexed ECLIs:    2 (active: 2, withdrawn: 0)", out)
            self.assertIn("Missing on disk:  0", out)
            self.assertIn("Orphan on disk:   0", out)
        finally:
            rs.close_db(ro_conn, readonly=True)

        # Writable open migrates schema and recreates idx_decisions_pending.
        conn = rs.open_db(self.data_dir, readonly=False)
        try:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(decisions)")}
            self.assertIn("status", cols)
            self.assertIn("withdrawn_at", cols)

            rows = conn.execute(
                "SELECT ecli, status, withdrawn_at, has_doc FROM decisions ORDER BY ecli"
            ).fetchall()
            self.assertEqual(
                rows,
                [
                    ("ECLI:NL:HR:2025:1", "active", None, 1),
                    ("ECLI:NL:HR:2025:2", "active", None, None),
                ],
            )

            idx_sql = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'idx_decisions_pending'"
            ).fetchone()[0]
            self.assertIn("status = 'active'", idx_sql)

            withdrawn_idx = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'idx_decisions_withdrawn'"
            ).fetchone()
            self.assertIsNotNone(withdrawn_idx)
        finally:
            rs.close_db(conn)

        # Re-opening is idempotent.
        conn2 = rs.open_db(self.data_dir, readonly=False)
        try:
            self.assertEqual(conn2.execute("SELECT COUNT(*) FROM decisions").fetchone()[0], 2)
        finally:
            rs.close_db(conn2)

    def test_incremental_update_marks_withdrawn_and_retains_xml(self) -> None:
        """incremental_index_update marks withdrawn ECLIs without deleting local XML by default."""
        conn = rs.open_db(self.data_dir)
        try:
            for i in range(1, 5):
                ecli = f"ECLI:NL:RBAMS:2025:{i}"
                conn.execute(
                    "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run) VALUES (?, ?, ?, 1, 1)",
                    (ecli, "2025-06-01T00:00:00Z", "2025-06-01T00:00:00Z"),
                )
                write_xml(self.xml_dir, ecli)
            rs.set_state(conn, "last_sync_utc", "2025-06-01T00:00:00Z")
            rs.set_state(conn, "full_index_run", "1")
            conn.commit()

            def responder(path: str, params: dict[str, str]) -> tuple[int, bytes]:
                self.assertEqual(path, rs.SEARCH_PATH)
                if params.get("return") == "DOC":
                    return 200, make_atom_feed(
                        [
                            ("ECLI:NL:RBAMS:2025:4", "2025-06-02T10:00:00Z", None),
                            ("ECLI:NL:RBAMS:2025:5", "2025-06-02T10:05:00Z", None),
                        ]
                    )
                # Pass 1: all changes without return=DOC
                return 200, make_atom_feed(
                    [
                        ("ECLI:NL:RBAMS:2025:1", "2025-06-02T09:00:00Z", "doc"),
                        ("ECLI:NL:RBAMS:2025:2", "2025-06-02T09:05:00Z", "ecli"),
                        ("ECLI:NL:RBAMS:2025:3", "2025-06-02T09:10:00Z", None),  # lost doc silently
                        ("ECLI:NL:RBAMS:2025:4", "2025-06-02T10:00:00Z", None),
                        ("ECLI:NL:RBAMS:2025:99", "2025-06-02T09:15:00Z", "ecli"),  # unknown locally
                    ]
                )

            client = FakeClient(responder)
            rs.incremental_index_update(conn, self.xml_dir, client)

            rows = {
                r[0]: r[1:]
                for r in conn.execute(
                    "SELECT ecli, status, withdrawn_at, has_doc, updated FROM decisions"
                )
            }
            self.assertNotIn("ECLI:NL:RBAMS:2025:99", rows)
            for idx in (1, 2, 3):
                ecli = f"ECLI:NL:RBAMS:2025:{idx}"
                status, withdrawn_at, has_doc, _upd = rows[ecli]
                self.assertEqual(status, "withdrawn")
                self.assertIsNotNone(withdrawn_at)
                self.assertEqual(has_doc, 1)
                self.assertTrue(rs.ecli_to_path(self.xml_dir, ecli).exists())

            self.assertEqual(rows["ECLI:NL:RBAMS:2025:4"][0], "active")
            self.assertIsNone(rows["ECLI:NL:RBAMS:2025:4"][1])
            self.assertEqual(rows["ECLI:NL:RBAMS:2025:5"][0], "active")

            # Preserve original withdrawn_at when the same tombstones appear again in overlap window.
            conn.execute(
                "UPDATE decisions SET withdrawn_at = ? WHERE ecli = ?",
                ("2025-06-02T00:00:00Z", "ECLI:NL:RBAMS:2025:1"),
            )
            conn.commit()
            rs.incremental_index_update(conn, self.xml_dir, client)
            kept_ts = conn.execute(
                "SELECT withdrawn_at FROM decisions WHERE ecli = ?",
                ("ECLI:NL:RBAMS:2025:1",),
            ).fetchone()[0]
            self.assertEqual(kept_ts, "2025-06-02T00:00:00Z")

            # Withdrawn rows must not be fetched by download_pending even if updated != fetched_updated.
            conn.execute(
                "UPDATE decisions SET updated = '2025-06-03T00:00:00Z', failed_at = '2025-06-02T00:00:00Z' "
                "WHERE ecli = 'ECLI:NL:RBAMS:2025:1'"
            )
            conn.commit()

            fetched_ids: list[str] = []

            def content_responder(path: str, params: dict[str, str]) -> tuple[int, bytes]:
                self.assertEqual(path, rs.CONTENT_PATH)
                fetched_ids.append(params["id"])
                return 200, make_decision_xml(f"Fresh {params['id']}")

            dl_client = FakeClient(content_responder)
            rs.download_pending(conn, self.xml_dir, dl_client, workers=2, stop_event=threading.Event(), retry_failed=True)
            self.assertEqual(sorted(fetched_ids), ["ECLI:NL:RBAMS:2025:4", "ECLI:NL:RBAMS:2025:5"])
        finally:
            rs.close_db(conn)

    def test_download_pending_http_404_410_and_removed_text_mark_withdrawn(self) -> None:
        """HTTP 404/410 or text removal during download marks withdrawn and retains existing XML."""
        conn = rs.open_db(self.data_dir)
        try:
            # 10: previously downloaded, pending update -> 404 -> retain old XML
            conn.execute(
                "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run) VALUES (?, ?, ?, 1, 1)",
                ("ECLI:NL:HR:2025:10", "2025-07-02T00:00:00Z", "2025-07-01T00:00:00Z"),
            )
            xml10 = write_xml(self.xml_dir, "ECLI:NL:HR:2025:10", make_decision_xml("Original 10"))

            # 11: never downloaded -> 410 -> withdrawn tombstone with has_doc=0
            conn.execute(
                "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run) VALUES (?, ?, NULL, NULL, 1)",
                ("ECLI:NL:HR:2025:11", "2025-07-02T00:00:00Z"),
            )

            # 12: previously downloaded, pending update -> 200 metadata-only -> retain old XML
            conn.execute(
                "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run) VALUES (?, ?, ?, 1, 1)",
                ("ECLI:NL:HR:2025:12", "2025-07-02T00:00:00Z", "2025-07-01T00:00:00Z"),
            )
            xml12 = write_xml(self.xml_dir, "ECLI:NL:HR:2025:12", make_decision_xml("Original 12"))

            # 13: never downloaded -> 200 metadata-only -> stays active no_doc
            conn.execute(
                "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run) VALUES (?, ?, NULL, NULL, 1)",
                ("ECLI:NL:HR:2025:13", "2025-07-02T00:00:00Z"),
            )
            conn.commit()

            def responder(_path: str, params: dict[str, str]) -> tuple[int, bytes]:
                ecli = params["id"]
                if ecli == "ECLI:NL:HR:2025:10":
                    return 404, b"Not Found"
                if ecli == "ECLI:NL:HR:2025:11":
                    return 410, b"Gone"
                if ecli in ("ECLI:NL:HR:2025:12", "ECLI:NL:HR:2025:13"):
                    return 200, make_metadata_only_xml()
                raise AssertionError(f"Unexpected ECLI {ecli}")

            client = FakeClient(responder)
            rs.download_pending(conn, self.xml_dir, client, workers=2, stop_event=threading.Event())

            rows = {
                r[0]: r[1:]
                for r in conn.execute("SELECT ecli, status, withdrawn_at, has_doc FROM decisions")
            }
            self.assertEqual(rows["ECLI:NL:HR:2025:10"][0], "withdrawn")
            self.assertIsNotNone(rows["ECLI:NL:HR:2025:10"][1])
            self.assertEqual(rows["ECLI:NL:HR:2025:10"][2], 1)
            self.assertTrue(xml10.exists())
            self.assertIn(b"Original 10", xml10.read_bytes())

            self.assertEqual(rows["ECLI:NL:HR:2025:11"][0], "withdrawn")
            self.assertIsNotNone(rows["ECLI:NL:HR:2025:11"][1])
            self.assertEqual(rows["ECLI:NL:HR:2025:11"][2], 0)

            self.assertEqual(rows["ECLI:NL:HR:2025:12"][0], "withdrawn")
            self.assertIsNotNone(rows["ECLI:NL:HR:2025:12"][1])
            self.assertEqual(rows["ECLI:NL:HR:2025:12"][2], 1)
            self.assertTrue(xml12.exists())
            self.assertIn(b"Original 12", xml12.read_bytes())

            self.assertEqual(rows["ECLI:NL:HR:2025:13"][0], "active")
            self.assertIsNone(rows["ECLI:NL:HR:2025:13"][1])
            self.assertEqual(rows["ECLI:NL:HR:2025:13"][2], 0)

            # Re-running download_pending makes zero requests: withdrawn rows are never retried.
            client2 = FakeClient(responder)
            rs.download_pending(conn, self.xml_dir, client2, workers=2, stop_event=threading.Event(), retry_failed=True)
            self.assertEqual(client2.calls, [])
        finally:
            rs.close_db(conn)

    def test_purge_withdrawn_unlinks_xml_and_preserves_tombstones(self) -> None:
        """--purge-withdrawn / purge-withdrawn deletes withdrawn XMLs while keeping tombstones."""
        conn = rs.open_db(self.data_dir)
        try:
            conn.execute(
                "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run, status, withdrawn_at) "
                "VALUES (?, ?, ?, 1, 1, 'active', NULL)",
                ("ECLI:NL:HR:2025:100", "2025-08-01T00:00:00Z", "2025-08-01T00:00:00Z"),
            )
            conn.execute(
                "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run, status, withdrawn_at) "
                "VALUES (?, ?, ?, 1, 1, 'withdrawn', '2025-08-02T12:00:00Z')",
                ("ECLI:NL:HR:2025:101", "2025-08-01T00:00:00Z", "2025-08-01T00:00:00Z"),
            )
            conn.execute(
                "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run, status, withdrawn_at) "
                "VALUES (?, ?, ?, 1, 1, 'active', NULL)",
                ("ECLI:NL:HR:2025:102", "2025-08-01T00:00:00Z", "2025-08-01T00:00:00Z"),
            )
            rs.set_state(conn, "last_sync_utc", "2025-08-01T00:00:00Z")
            rs.set_state(conn, "full_index_run", "1")
            conn.commit()

            p100 = write_xml(self.xml_dir, "ECLI:NL:HR:2025:100")
            p101 = write_xml(self.xml_dir, "ECLI:NL:HR:2025:101")
            p102 = write_xml(self.xml_dir, "ECLI:NL:HR:2025:102")

            # incremental_index_update(..., purge=True) purges both newly and previously withdrawn XMLs.
            def responder(_path: str, params: dict[str, str]) -> tuple[int, bytes]:
                if params.get("return") == "DOC":
                    return 200, make_atom_feed([])
                return 200, make_atom_feed([("ECLI:NL:HR:2025:102", "2025-08-03T00:00:00Z", "doc")])

            rs.incremental_index_update(conn, self.xml_dir, FakeClient(responder), purge=True)

            self.assertTrue(p100.exists())
            self.assertFalse(p101.exists())
            self.assertFalse(p102.exists())

            row101 = conn.execute(
                "SELECT status, withdrawn_at, has_doc FROM decisions WHERE ecli = ?",
                ("ECLI:NL:HR:2025:101",),
            ).fetchone()
            self.assertEqual(row101, ("withdrawn", "2025-08-02T12:00:00Z", 0))

            row102 = conn.execute(
                "SELECT status, withdrawn_at, has_doc FROM decisions WHERE ecli = ?",
                ("ECLI:NL:HR:2025:102",),
            ).fetchone()
            self.assertEqual(row102[0], "withdrawn")
            self.assertIsNotNone(row102[1])
            self.assertEqual(row102[2], 0)

            # Second purge is a clean no-op.
            self.assertEqual(rs.purge_withdrawn(conn, self.xml_dir), 0)

            out = self._capture_status(conn, verify=True)
            self.assertIn("Withdrawn:        2 (retained XML: 0, purged/no XML: 2)", out)
            self.assertIn("Disk XML files:   1", out)
            self.assertIn("Missing on disk:  0", out)
            self.assertIn("Orphan on disk:   0", out)
        finally:
            rs.close_db(conn)

    def test_reactivation_when_withdrawn_ecli_reappears(self) -> None:
        """A withdrawn ECLI reappearing in return=DOC flips back to active and re-downloads XML."""
        conn = rs.open_db(self.data_dir)
        try:
            # 201: withdrawn with retained XML, reappears with newer updated timestamp
            conn.execute(
                "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run, status, withdrawn_at) "
                "VALUES (?, ?, ?, 1, 1, 'withdrawn', '2025-08-05T00:00:00Z')",
                ("ECLI:NL:HR:2025:201", "2025-08-01T00:00:00Z", "2025-08-01T00:00:00Z"),
            )
            p201 = write_xml(self.xml_dir, "ECLI:NL:HR:2025:201", make_decision_xml("Old unredacted 201"))

            # 202: withdrawn and purged, reappears with the SAME updated timestamp
            conn.execute(
                "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run, status, withdrawn_at) "
                "VALUES (?, ?, ?, 0, 1, 'withdrawn', '2025-08-05T00:00:00Z')",
                ("ECLI:NL:HR:2025:202", "2025-08-01T00:00:00Z", "2025-08-01T00:00:00Z"),
            )
            p202 = rs.ecli_to_path(self.xml_dir, "ECLI:NL:HR:2025:202")
            self.assertFalse(p202.exists())

            rs.set_state(conn, "last_sync_utc", "2025-08-05T00:00:00Z")
            rs.set_state(conn, "full_index_run", "1")
            conn.commit()

            def search_responder(_path: str, params: dict[str, str]) -> tuple[int, bytes]:
                if params.get("return") == "DOC":
                    return 200, make_atom_feed(
                        [
                            ("ECLI:NL:HR:2025:201", "2025-08-06T12:00:00Z", None),
                            ("ECLI:NL:HR:2025:202", "2025-08-01T00:00:00Z", None),
                        ]
                    )
                return 200, make_atom_feed(
                    [
                        ("ECLI:NL:HR:2025:201", "2025-08-06T12:00:00Z", None),
                        ("ECLI:NL:HR:2025:202", "2025-08-01T00:00:00Z", None),
                    ]
                )

            rs.incremental_index_update(conn, self.xml_dir, FakeClient(search_responder))

            for ecli in ("ECLI:NL:HR:2025:201", "ECLI:NL:HR:2025:202"):
                status, withdrawn_at, fetched_updated = conn.execute(
                    "SELECT status, withdrawn_at, fetched_updated FROM decisions WHERE ecli = ?",
                    (ecli,),
                ).fetchone()
                self.assertEqual(status, "active")
                self.assertIsNone(withdrawn_at)
                self.assertIsNone(fetched_updated)

            def content_responder(_path: str, params: dict[str, str]) -> tuple[int, bytes]:
                return 200, make_decision_xml(f"Republished {params['id']}")

            rs.download_pending(conn, self.xml_dir, FakeClient(content_responder), workers=2, stop_event=threading.Event())

            self.assertIn(b"Republished ECLI:NL:HR:2025:201", p201.read_bytes())
            self.assertTrue(p202.exists())
            self.assertIn(b"Republished ECLI:NL:HR:2025:202", p202.read_bytes())

            out = self._capture_status(conn, verify=True)
            self.assertIn("Indexed ECLIs:    2 (active: 2, withdrawn: 0)", out)
            self.assertIn("Active (XML):     2", out)
            self.assertIn("Missing on disk:  0", out)
            self.assertIn("Orphan on disk:   0", out)
        finally:
            rs.close_db(conn)

    def test_full_index_scan_marks_missing_withdrawn_without_deleting(self) -> None:
        """full_index_scan marks absent active ECLIs withdrawn and preserves earlier withdrawn_at."""
        conn = rs.open_db(self.data_dir)
        try:
            # A: stays live
            conn.execute(
                "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run, status, withdrawn_at) "
                "VALUES (?, ?, ?, 1, 1, 'active', NULL)",
                ("ECLI:NL:GHAMS:2025:1", "2025-09-01T00:00:00Z", "2025-09-01T00:00:00Z"),
            )
            # B: disappears from return=DOC -> newly withdrawn, XML retained
            conn.execute(
                "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run, status, withdrawn_at) "
                "VALUES (?, ?, ?, 1, 1, 'active', NULL)",
                ("ECLI:NL:GHAMS:2025:2", "2025-09-01T00:00:00Z", "2025-09-01T00:00:00Z"),
            )
            # C: already withdrawn earlier -> original withdrawn_at preserved
            conn.execute(
                "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run, status, withdrawn_at) "
                "VALUES (?, ?, ?, 1, 1, 'withdrawn', '2025-08-15T00:00:00Z')",
                ("ECLI:NL:GHAMS:2025:3", "2025-08-01T00:00:00Z", "2025-08-01T00:00:00Z"),
            )
            # D: previously withdrawn and purged -> reappears in full scan -> reactivated
            conn.execute(
                "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run, status, withdrawn_at) "
                "VALUES (?, ?, ?, 0, 1, 'withdrawn', '2025-08-20T00:00:00Z')",
                ("ECLI:NL:GHAMS:2025:4", "2025-08-01T00:00:00Z", "2025-08-01T00:00:00Z"),
            )
            rs.set_state(conn, "full_index_run", "1")
            conn.commit()

            write_xml(self.xml_dir, "ECLI:NL:GHAMS:2025:1")
            p2 = write_xml(self.xml_dir, "ECLI:NL:GHAMS:2025:2")
            p3 = write_xml(self.xml_dir, "ECLI:NL:GHAMS:2025:3")

            def responder(_path: str, params: dict[str, str]) -> tuple[int, bytes]:
                if "modified" in params:
                    return 200, make_atom_feed([])
                return 200, make_atom_feed(
                    [
                        ("ECLI:NL:GHAMS:2025:1", "2025-09-01T00:00:00Z", None),
                        ("ECLI:NL:GHAMS:2025:4", "2025-09-02T00:00:00Z", None),
                    ]
                )

            rs.full_index_scan(conn, self.xml_dir, FakeClient(responder))

            rows = {
                r[0]: r[1:]
                for r in conn.execute(
                    "SELECT ecli, status, withdrawn_at, has_doc, fetched_updated FROM decisions"
                )
            }
            self.assertEqual(set(rows.keys()), {f"ECLI:NL:GHAMS:2025:{i}" for i in range(1, 5)})
            self.assertEqual(rows["ECLI:NL:GHAMS:2025:1"][0], "active")
            self.assertEqual(rows["ECLI:NL:GHAMS:2025:1"][3], "2025-09-01T00:00:00Z")

            self.assertEqual(rows["ECLI:NL:GHAMS:2025:2"][0], "withdrawn")
            self.assertIsNotNone(rows["ECLI:NL:GHAMS:2025:2"][1])
            self.assertEqual(rows["ECLI:NL:GHAMS:2025:2"][2], 1)
            self.assertTrue(p2.exists())

            self.assertEqual(rows["ECLI:NL:GHAMS:2025:3"][0], "withdrawn")
            self.assertEqual(rows["ECLI:NL:GHAMS:2025:3"][1], "2025-08-15T00:00:00Z")
            self.assertEqual(rows["ECLI:NL:GHAMS:2025:3"][2], 1)
            self.assertTrue(p3.exists())

            self.assertEqual(rows["ECLI:NL:GHAMS:2025:4"][0], "active")
            self.assertIsNone(rows["ECLI:NL:GHAMS:2025:4"][1])
            self.assertIsNone(rows["ECLI:NL:GHAMS:2025:4"][3])
        finally:
            rs.close_db(conn)

    def test_show_status_verify_reports_withdrawn_retained_and_purged_accurately(self) -> None:
        """status --verify counts retained withdrawn XMLs as expected (zero false orphans/missing)."""
        conn = rs.open_db(self.data_dir)
        try:
            conn.executemany(
                "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run, status, withdrawn_at) "
                "VALUES (?, ?, ?, ?, 1, ?, ?)",
                [
                    ("ECLI:NL:HR:2025:301", "2025-10-01T00:00:00Z", "2025-10-01T00:00:00Z", 1, "active", None),
                    ("ECLI:NL:HR:2025:302", "2025-10-01T00:00:00Z", "2025-10-01T00:00:00Z", 1, "active", None),
                    ("ECLI:NL:HR:2025:303", "2025-10-01T00:00:00Z", "2025-10-01T00:00:00Z", 0, "active", None),
                    ("ECLI:NL:HR:2025:304", "2025-10-01T00:00:00Z", None, None, "active", None),
                    ("ECLI:NL:HR:2025:305", "2025-10-01T00:00:00Z", "2025-10-01T00:00:00Z", 1, "withdrawn", "2025-10-02T00:00:00Z"),
                    ("ECLI:NL:HR:2025:306", "2025-10-01T00:00:00Z", "2025-10-01T00:00:00Z", 0, "withdrawn", "2025-10-02T00:00:00Z"),
                ],
            )
            conn.commit()

            write_xml(self.xml_dir, "ECLI:NL:HR:2025:301")
            write_xml(self.xml_dir, "ECLI:NL:HR:2025:302")
            p305 = write_xml(self.xml_dir, "ECLI:NL:HR:2025:305")

            out = self._capture_status(conn, verify=True)
            self.assertIn("Indexed ECLIs:    6 (active: 4, withdrawn: 2)", out)
            self.assertIn("Active (XML):     2", out)
            self.assertIn("No full text:     1", out)
            self.assertIn("Pending:          1", out)
            self.assertIn("Withdrawn:        2 (retained XML: 1, purged/no XML: 1)", out)
            self.assertIn("Disk XML files:   3", out)
            self.assertIn("Missing on disk:  0", out)
            self.assertIn("Orphan on disk:   0", out)

            # Deleting a retained withdrawn XML surfaces as missing; adding an untracked file surfaces as orphan.
            p305.unlink()
            write_xml(self.xml_dir, "ECLI:NL:HR:2025:999")
            out2 = self._capture_status(conn, verify=True)
            self.assertIn("Missing on disk:  1", out2)
            self.assertIn("Orphan on disk:   1", out2)
        finally:
            rs.close_db(conn)

    def test_cli_purge_withdrawn_subcommand_and_flags(self) -> None:
        """CLI exposes --purge-withdrawn on fetch/update and standalone purge-withdrawn subcommand."""
        parser = rs.build_parser()
        args_fetch = parser.parse_args(["fetch", "--purge-withdrawn"])
        self.assertTrue(args_fetch.purge_withdrawn)
        args_update = parser.parse_args(["update", "--purge-withdrawn"])
        self.assertTrue(args_update.purge_withdrawn)

        # Standalone purge-withdrawn errors cleanly when DB does not exist (and does not create one).
        missing_dir = self.data_dir / "nonexistent"
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc = rs.main(["purge-withdrawn", "--data-dir", str(missing_dir)])
        self.assertEqual(rc, 1)
        self.assertFalse((missing_dir / "index.sqlite").exists())

        # Standalone purge-withdrawn deletes withdrawn XMLs and keeps tombstones.
        conn = rs.open_db(self.data_dir)
        conn.execute(
            "INSERT INTO decisions (ecli, updated, fetched_updated, has_doc, seen_run, status, withdrawn_at) "
            "VALUES (?, ?, ?, 1, 1, 'withdrawn', '2025-11-01T00:00:00Z')",
            ("ECLI:NL:HR:2025:401", "2025-10-01T00:00:00Z", "2025-10-01T00:00:00Z"),
        )
        conn.commit()
        rs.close_db(conn)

        p401 = write_xml(self.xml_dir, "ECLI:NL:HR:2025:401")
        rc = rs.main(["purge-withdrawn", "--data-dir", str(self.data_dir)])
        self.assertEqual(rc, 0)
        self.assertFalse(p401.exists())

        conn = rs.open_db(self.data_dir, readonly=True)
        try:
            row = conn.execute(
                "SELECT status, withdrawn_at, has_doc FROM decisions WHERE ecli = ?",
                ("ECLI:NL:HR:2025:401",),
            ).fetchone()
            self.assertEqual(row, ("withdrawn", "2025-11-01T00:00:00Z", 0))
        finally:
            rs.close_db(conn, readonly=True)


if __name__ == "__main__":
    unittest.main()
