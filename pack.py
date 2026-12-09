#!/usr/bin/env python3
"""
Pack a legal-data directory into GitHub Release assets (< 2 GB each) with
SHA-256 checksums and a self-describing manifest.

Streams directly from disk -> tar -> gzip/pigz/zstd -> split parts (< 1.9 GB)
with zero intermediate archive copies and constant memory usage, so it handles
anything from 150 MB (GDPRhub) up to 160+ GB (BWB / Rechtspraak).

Uses only the Python standard library (invoking system `pigz`, `gzip`, or `zstd`
when available for compression speed, with pure-Python gzip fallback).

Usage:
    python3 pack.py pack   <data-dir> --name gdprhub --out <release-dir>
    python3 pack.py verify <release-dir>/gdprhub-2026-12-09.manifest.json
    python3 pack.py unpack <release-dir>/gdprhub-2026-12-09.manifest.json --dest ./data
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import threading
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PART_BYTES = 1_900_000_000  # 1.9 GB (safely under GitHub's 2 GiB / 2 GB limit)
SKIP_NAMES = {".DS_Store", "Thumbs.db"}
SKIP_SUFFIXES = (".tmp", "-wal", "-shm", "-journal")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_date() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def read_sqlite_meta(data_dir: Path) -> dict[str, str]:
    db_path = data_dir / "index.sqlite"
    if not db_path.exists():
        return {}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
            ).fetchone()
            if not exists:
                return {}
            return dict(conn.execute("SELECT key, value FROM meta").fetchall())
        finally:
            conn.close()
    except sqlite3.Error:
        return {}


def checkpoint_sqlite_files(data_dir: Path) -> None:
    """Fold any SQLite WAL files into their main database before packing."""
    for entry in data_dir.iterdir():
        if entry.is_file() and entry.suffix in (".sqlite", ".sqlite3", ".db"):
            wal = entry.with_name(entry.name + "-wal")
            if not wal.exists():
                continue
            conn = sqlite3.connect(entry, timeout=10)
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                conn.close()


def should_skip(name: str) -> bool:
    if name in SKIP_NAMES or name.startswith("._"):
        return True
    return ".tmp." in name or any(name.endswith(suf) for suf in SKIP_SUFFIXES)


def iter_files(data_dir: Path):
    """Yield (abs_path, rel_posix_path, stat_result) in deterministic sorted order."""
    for root, dirs, files in os.walk(data_dir):
        dirs[:] = sorted(d for d in dirs if not should_skip(d))
        for fname in sorted(files):
            if should_skip(fname):
                continue
            full = Path(root) / fname
            if full.is_symlink() or not full.is_file():
                continue
            rel = full.relative_to(data_dir).as_posix()
            yield full, rel, full.stat()


def choose_compressor(fmt: str) -> tuple[str, list[str] | None]:
    if fmt == "gz":
        if shutil.which("pigz"):
            return "tar.gz", ["pigz", "-c", "-6"]
        if shutil.which("gzip"):
            return "tar.gz", ["gzip", "-c", "-6"]
        return "tar.gz", None  # pure-Python zlib gzip fallback
    if fmt == "zst":
        if not shutil.which("zstd"):
            raise RuntimeError("zstd is not installed on PATH; use --format gz instead.")
        return "tar.zst", ["zstd", "-T0", "-c", "-9"]
    raise ValueError(f"Unsupported format: {fmt}")


class SplitWriter:
    """Splits a byte stream into numbered parts <= part_bytes while hashing each part."""

    def __init__(self, out_dir: Path, base_filename: str, part_bytes: int):
        self.out_dir = out_dir
        self.base_filename = base_filename
        self.part_bytes = part_bytes
        self.parts: list[dict] = []
        self._index = 0
        self._fh = None
        self._hasher = None
        self._written_in_part = 0
        self._current_path: Path | None = None

    def _open_next(self) -> None:
        self._close_current()
        name = f"{self.base_filename}.part{self._index:02d}"
        self._current_path = self.out_dir / name
        self._fh = open(self._current_path, "wb")
        self._hasher = hashlib.sha256()
        self._written_in_part = 0
        self._index += 1

    def _close_current(self) -> None:
        if self._fh is None:
            return
        self._fh.close()
        self.parts.append(
            {
                "filename": self._current_path.name,
                "bytes": self._written_in_part,
                "sha256": self._hasher.hexdigest(),
            }
        )
        self._fh = None
        self._hasher = None
        self._current_path = None
        self._written_in_part = 0

    def write(self, data: bytes) -> None:
        view = memoryview(data)
        offset = 0
        while offset < len(view):
            if self._fh is None or self._written_in_part >= self.part_bytes:
                self._open_next()
            room = self.part_bytes - self._written_in_part
            chunk = view[offset : offset + room]
            self._fh.write(chunk)
            self._hasher.update(chunk)
            self._written_in_part += len(chunk)
            offset += len(chunk)

    def finish(self) -> list[dict]:
        self._close_current()
        if len(self.parts) == 1:
            part_path = self.out_dir / self.parts[0]["filename"]
            single_path = self.out_dir / self.base_filename
            os.replace(part_path, single_path)
            self.parts[0]["filename"] = self.base_filename
        return self.parts


class PythonGzipStream:
    """File-like object that gzips writes into a SplitWriter using stdlib zlib."""

    def __init__(self, sink: SplitWriter, level: int = 6):
        self.sink = sink
        self._comp = zlib.compressobj(level, zlib.DEFLATED, 16 + zlib.MAX_WBITS)

    def write(self, data: bytes) -> int:
        out = self._comp.compress(data)
        if out:
            self.sink.write(out)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        tail = self._comp.flush()
        if tail:
            self.sink.write(tail)


def write_tar_stream(
    stream,
    data_dir: Path,
    arc_root: str,
    files_list: list[tuple[Path, str, os.stat_result]],
    dump_info_bytes: bytes,
) -> None:
    started = time.monotonic()
    total = len(files_list)
    with tarfile.open(fileobj=stream, mode="w|", format=tarfile.PAX_FORMAT) as tf:
        # Embed DUMP_INFO.json at the root of the extracted directory
        info = tarfile.TarInfo(name=f"{arc_root}/DUMP_INFO.json")
        info.size = len(dump_info_bytes)
        info.mtime = int(time.time())
        info.mode = 0o644
        tf.addfile(info, io.BytesIO(dump_info_bytes))

        for idx, (abs_path, rel_path, st) in enumerate(files_list, 1):
            if rel_path == "DUMP_INFO.json":
                continue
            ti = tf.gettarinfo(str(abs_path), arcname=f"{arc_root}/{rel_path}")
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            with open(abs_path, "rb") as fh:
                tf.addfile(ti, fh)
            if idx % 10_000 == 0 or idx == total:
                elapsed = max(time.monotonic() - started, 0.1)
                print(f"  Archived {idx}/{total} files ({idx / elapsed:.0f} files/s)", flush=True)


def pack_dir(args: argparse.Namespace) -> int:
    data_dir = args.data_dir.resolve()
    if not data_dir.is_dir():
        print(f"Error: data directory not found: {data_dir}", file=sys.stderr)
        return 1

    out_dir = args.out.resolve()
    try:
        out_dir.relative_to(data_dir)
        print(f"Error: output directory {out_dir} must not be inside data directory {data_dir}", file=sys.stderr)
        return 1
    except ValueError:
        pass
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_sqlite_files(data_dir)
    db_meta = read_sqlite_meta(data_dir)

    name = args.name
    date_str = args.date or utc_date()
    as_of = args.as_of or db_meta.get("last_sync_at") or utc_now()
    source_label = args.source or db_meta.get("source") or name
    license_name = args.license or db_meta.get("license") or "See LICENSE.txt inside archive"
    license_url = args.license_url or db_meta.get("license_url")
    attribution = args.attribution or db_meta.get("attribution")
    update_cmd = args.update_cmd or f"python3 {name}/sync.py update --data-dir ./{name}"

    print(f"Scanning {data_dir}...", flush=True)
    files_list = list(iter_files(data_dir))
    raw_bytes = sum(st.st_size for _, _, st in files_list)
    print(f"Found {len(files_list)} files ({raw_bytes / (1024 * 1024):.1f} MiB raw).", flush=True)

    dump_info = {
        "name": name,
        "source": source_label,
        "description": args.description,
        "as_of": as_of,
        "packed_at": utc_now(),
        "file_count": len(files_list),
        "raw_bytes": raw_bytes,
        "license": license_name,
        "license_url": license_url,
        "attribution": attribution,
        "update_command": update_cmd,
    }
    dump_info = {k: v for k, v in dump_info.items() if v is not None}
    dump_info_bytes = (json.dumps(dump_info, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    ext, comp_cmd = choose_compressor(args.format)
    prefix = f"{name}-{date_str}"
    base_filename = f"{prefix}.{ext}"
    part_bytes = int(args.part_size_mb * 1_000_000)

    # Remove stale parts from a previous run for the same prefix.
    for old in out_dir.glob(f"{base_filename}*"):
        old.unlink()

    sink = SplitWriter(out_dir, base_filename, part_bytes)
    started = time.monotonic()

    if comp_cmd is None:
        print(f"Packing {base_filename} using Python gzip...", flush=True)
        gz = PythonGzipStream(sink)
        write_tar_stream(gz, data_dir, name, files_list, dump_info_bytes)
        gz.close()
    else:
        print(f"Packing {base_filename} using {' '.join(comp_cmd)}...", flush=True)
        proc = subprocess.Popen(
            comp_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        writer_err: list[BaseException] = []

        def producer() -> None:
            try:
                assert proc.stdin is not None
                write_tar_stream(proc.stdin, data_dir, name, files_list, dump_info_bytes)
            except BaseException as exc:
                writer_err.append(exc)
            finally:
                if proc.stdin:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass

        t = threading.Thread(target=producer, daemon=True)
        t.start()

        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(1024 * 1024)
            if not chunk:
                break
            sink.write(chunk)

        t.join()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if writer_err:
            raise writer_err[0]
        if rc != 0:
            raise RuntimeError(f"Compressor failed (exit {rc}): {stderr_out}")

    parts = sink.finish()
    compressed_bytes = sum(p["bytes"] for p in parts)
    elapsed = time.monotonic() - started

    sha_path = out_dir / f"{prefix}.sha256"
    sha_lines = [f"{p['sha256']}  {p['filename']}\n" for p in parts]
    sha_path.write_text("".join(sha_lines), encoding="utf-8")

    tar_flag = "-xzf" if args.format == "gz" else "--zstd -xf"
    if len(parts) == 1:
        unpack_cmd = f"tar {tar_flag} {parts[0]['filename']}"
    else:
        unpack_cmd = f"cat {base_filename}.part* | tar {tar_flag} -"

    manifest = dict(dump_info)
    manifest.update(
        {
            "format": ext,
            "compressed_bytes": compressed_bytes,
            "part_count": len(parts),
            "checksums_file": sha_path.name,
            "parts": parts,
            "commands": {
                "verify_linux": f"sha256sum -c {sha_path.name}",
                "verify_macos": f"shasum -a 256 -c {sha_path.name}",
                "unpack": unpack_cmd,
                "update": update_cmd,
            },
        }
    )
    manifest_path = out_dir / f"{prefix}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ratio = (compressed_bytes / raw_bytes * 100) if raw_bytes else 0.0
    print(
        f"Packed {name}: {len(parts)} asset(s), "
        f"{compressed_bytes / (1024 * 1024):.1f} MiB ({ratio:.1f}% of raw) in {elapsed:.1f}s",
        flush=True,
    )
    for p in parts:
        print(f"  {p['filename']}  ({p['bytes'] / (1024 * 1024):.1f} MiB)  sha256={p['sha256'][:16]}...")
    print(f"  {sha_path.name}")
    print(f"  {manifest_path.name}")
    return 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_release(path: Path) -> int:
    path = path.resolve()
    base_dir = path.parent
    entries: list[tuple[str, str]] = []
    if path.suffix == ".json":
        manifest = json.loads(path.read_text(encoding="utf-8"))
        entries = [(p["filename"], p["sha256"]) for p in manifest["parts"]]
    else:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            digest, fname = line.split(None, 1)
            entries.append((fname.lstrip("*"), digest))

    ok = True
    for fname, expected in entries:
        target = base_dir / fname
        if not target.exists():
            print(f"MISSING  {fname}", file=sys.stderr)
            ok = False
            continue
        actual = sha256_file(target)
        if actual == expected:
            print(f"OK       {fname}")
        else:
            print(f"MISMATCH {fname} (expected {expected}, got {actual})", file=sys.stderr)
            ok = False
    return 0 if ok else 1


def unpack_release(manifest_path: Path, dest: Path, skip_verify: bool) -> int:
    manifest_path = manifest_path.resolve()
    if not skip_verify:
        if verify_release(manifest_path) != 0:
            print("Verification failed; aborting unpack.", file=sys.stderr)
            return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    part_paths = [base_dir / p["filename"] for p in manifest["parts"]]
    fmt = manifest.get("format", "tar.gz")

    tar_cmd = ["tar", "-xzf", "-", "-C", str(dest)] if fmt == "tar.gz" else ["tar", "--zstd", "-xf", "-", "-C", str(dest)]
    proc = subprocess.Popen(tar_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for pp in part_paths:
            with open(pp, "rb") as fh:
                shutil.copyfileobj(fh, proc.stdin, length=1024 * 1024)
    finally:
        proc.stdin.close()

    rc = proc.wait()
    if rc != 0:
        print(f"tar extraction failed with exit code {rc}", file=sys.stderr)
        return rc

    extracted = dest / manifest["name"]
    print(f"Unpacked to {extracted}")
    if manifest.get("update_command"):
        print(f"To update:  {manifest['update_command']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack, verify, and unpack GitHub Release legal data dumps.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser("pack", help="Pack a source data directory into < 2 GB release assets")
    p_pack.add_argument("data_dir", type=Path, help="Source data directory to pack")
    p_pack.add_argument("--name", required=True, help="Short source name (e.g. bwb, rechtspraak, gdprhub, eurlex)")
    p_pack.add_argument("--out", type=Path, required=True, help="Output directory for release assets")
    p_pack.add_argument("--date", help="Release date stamp YYYY-MM-DD (default: today UTC)")
    p_pack.add_argument("--as-of", help="Data snapshot timestamp (default: read from index.sqlite meta or now)")
    p_pack.add_argument("--source", help="Human-readable source title")
    p_pack.add_argument("--description", help="Short summary of what the dump contains")
    p_pack.add_argument("--license", help="License name/terms")
    p_pack.add_argument("--license-url", help="License URL")
    p_pack.add_argument("--attribution", help="Required attribution notice")
    p_pack.add_argument("--update-cmd", help="Command a user runs to update the unpacked dump")
    p_pack.add_argument("--format", choices=["gz", "zst"], default="gz", help="Archive compression (default: gz)")
    p_pack.add_argument("--part-size-mb", type=int, default=1900, help="Max MB per release asset (default: 1900)")

    p_ver = sub.add_parser("verify", help="Verify SHA-256 checksums of a release manifest or .sha256 file")
    p_ver.add_argument("target", type=Path, help="Path to *.manifest.json or *.sha256")

    p_unp = sub.add_parser("unpack", help="Verify and unpack a release manifest into a destination directory")
    p_unp.add_argument("manifest", type=Path, help="Path to *.manifest.json")
    p_unp.add_argument("--dest", type=Path, default=Path("."), help="Destination parent directory (default: .)")
    p_unp.add_argument("--no-verify", action="store_true", help="Skip SHA-256 verification before unpacking")

    args = parser.parse_args()
    if args.command == "pack":
        return pack_dir(args)
    if args.command == "verify":
        return verify_release(args.target)
    if args.command == "unpack":
        return unpack_release(args.manifest, args.dest, args.no_verify)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
