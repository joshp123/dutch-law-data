"""S3 and AWS Batch orchestration CLI for distributed GPU embedding jobs.

Subcommands:
    make-manifest   Split a local chunks directory into deterministic shards + manifest.jsonl
    upload          Sync shards and manifest to S3 (idempotent)
    submit          Submit an AWS Batch GPU job (handles N=1 and array jobs 2..10000)
    status          Show Batch job status and optional S3 completion count
    wait            Poll Batch job until completion (exit 0 on SUCCEEDED)
    collect         Download completed Parquet embedding shards from S3 locally
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from embed.presets import DEFAULT_PRESET, get_preset, validate_truncate_dim
from embed.worker import (
    ChunkRecord,
    discover_input_files,
    parse_s3_uri,
    read_chunks,
)

LOGGER = logging.getLogger("embed.batch")

AWS_BATCH_MAX_ARRAY_SIZE = 10_000


@dataclass(frozen=True)
class ShardEntry:
    """One row in `manifest.jsonl` corresponding to a Batch array child index."""

    shard_id: int
    input_relpath: str
    input_key: str
    output_key: str
    chunk_count: int
    sha256: str


# ---------------------------------------------------------------------------
# Manifest generation (deterministic, local)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _write_shard_jsonl_gz(path: Path, records: Sequence[ChunkRecord]) -> None:
    """Write deterministic gzipped JSONL (fixed mtime=0, filename='')."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz:
            for rec in records:
                line = json.dumps(
                    {
                        "chunk_id": rec.chunk_id,
                        "doc_id": rec.doc_id,
                        "source": rec.source,
                        "text": rec.text,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                gz.write((line + "\n").encode("utf-8"))


def _write_shard_parquet(path: Path, records: Sequence[ChunkRecord]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "chunk_id": pa.array([r.chunk_id for r in records], type=pa.string()),
            "doc_id": pa.array([r.doc_id for r in records], type=pa.string()),
            "source": pa.array([r.source for r in records], type=pa.string()),
            "text": pa.array([r.text for r in records], type=pa.string()),
        }
    )
    pq.write_table(table, path, compression="zstd")


def make_manifest(
    *,
    chunks_dir: Path,
    out_dir: Path,
    s3_prefix: str,
    chunks_per_shard: int | None = 25_000,
    num_shards: int | None = None,
    shard_format: str = "jsonl.gz",
    model: str = DEFAULT_PRESET,
) -> list[ShardEntry]:
    """Deterministically partition local chunk files into shards and write manifest.jsonl."""
    if num_shards is not None and num_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {num_shards}")
    if chunks_per_shard is not None and chunks_per_shard <= 0:
        raise ValueError(f"chunks_per_shard must be positive, got {chunks_per_shard}")
    if shard_format not in ("jsonl.gz", "parquet"):
        raise ValueError(
            f"Unsupported shard_format {shard_format!r}; expected 'jsonl.gz' or 'parquet'"
        )

    preset = get_preset(model)
    prefix = s3_prefix.strip("/")
    input_files = discover_input_files(chunks_dir)

    all_records: list[ChunkRecord] = []
    for path in input_files:
        all_records.extend(read_chunks(path))

    if not all_records:
        raise ValueError(f"No chunk records found in {chunks_dir}")

    # Deterministic global ordering so shard boundaries are reproducible
    all_records.sort(key=lambda r: (r.source, r.doc_id, r.chunk_id))

    total_chunks = len(all_records)
    if num_shards is not None:
        effective_shards = min(num_shards, total_chunks)
        effective_size = math.ceil(total_chunks / effective_shards)
    else:
        assert chunks_per_shard is not None
        effective_size = chunks_per_shard

    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    entries: list[ShardEntry] = []
    shard_id = 0
    for start in range(0, total_chunks, effective_size):
        batch = all_records[start : start + effective_size]
        ext = "jsonl.gz" if shard_format == "jsonl.gz" else "parquet"
        filename = f"shard-{shard_id:05d}.{ext}"
        relpath = f"shards/{filename}"
        local_shard = out_dir / relpath

        if shard_format == "jsonl.gz":
            _write_shard_jsonl_gz(local_shard, batch)
        else:
            _write_shard_parquet(local_shard, batch)

        input_key = f"{prefix}/shards/{filename}" if prefix else f"shards/{filename}"
        output_key = (
            f"{prefix}/embeddings/shard-{shard_id:05d}.parquet"
            if prefix
            else f"embeddings/shard-{shard_id:05d}.parquet"
        )
        entries.append(
            ShardEntry(
                shard_id=shard_id,
                input_relpath=relpath,
                input_key=input_key,
                output_key=output_key,
                chunk_count=len(batch),
                sha256=_sha256_file(local_shard),
            )
        )
        shard_id += 1

    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(asdict(entry), separators=(",", ":")) + "\n")

    meta = {
        "model_preset": preset.key,
        "model_id": preset.model_id,
        "s3_prefix": prefix,
        "manifest_key": f"{prefix}/manifest.jsonl" if prefix else "manifest.jsonl",
        "shard_format": shard_format,
        "total_shards": len(entries),
        "total_chunks": total_chunks,
    }
    (out_dir / "manifest.meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    LOGGER.info(
        "Created %d shards (%d total chunks) in %s",
        len(entries),
        total_chunks,
        out_dir,
    )
    return entries


def load_manifest_local(manifest_path: Path) -> list[ShardEntry]:
    """Load ShardEntry rows from a local `manifest.jsonl`."""
    entries: list[ShardEntry] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        data = json.loads(line)
        entries.append(ShardEntry(**data))
    return entries


# ---------------------------------------------------------------------------
# S3 & AWS Batch operations
# ---------------------------------------------------------------------------


def _s3_key_matches_size(s3_client: Any, bucket: str, key: str, expected_size: int) -> bool:
    try:
        resp = s3_client.head_object(Bucket=bucket, Key=key)
        return int(resp.get("ContentLength", -1)) == expected_size
    except Exception as exc:
        response = getattr(exc, "response", None)
        if isinstance(response, dict):
            code = str(response.get("Error", {}).get("Code", ""))
            status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code in ("404", "NoSuchKey", "NotFound") or status == 404:
                return False
        if isinstance(exc, KeyError):
            return False
        raise


def upload_manifest(
    *,
    manifest_dir: Path,
    bucket: str,
    overwrite: bool = False,
    s3_client: Any | None = None,
) -> dict[str, Any]:
    """Upload shards, manifest.jsonl, and manifest.meta.json to S3."""
    if s3_client is None:
        import boto3

        s3_client = boto3.client("s3")

    manifest_path = manifest_dir / "manifest.jsonl"
    meta_path = manifest_dir / "manifest.meta.json"
    entries = load_manifest_local(manifest_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    uploaded = 0
    skipped = 0

    for entry in entries:
        local_file = manifest_dir / entry.input_relpath
        if not local_file.exists():
            raise FileNotFoundError(f"Missing shard file: {local_file}")
        if not overwrite and _s3_key_matches_size(
            s3_client, bucket, entry.input_key, local_file.stat().st_size
        ):
            skipped += 1
            continue
        s3_client.upload_file(str(local_file), bucket, entry.input_key)
        uploaded += 1

    manifest_key = meta["manifest_key"]
    s3_client.upload_file(str(manifest_path), bucket, manifest_key)
    meta_key = (
        f"{meta['s3_prefix']}/manifest.meta.json"
        if meta.get("s3_prefix")
        else "manifest.meta.json"
    )
    s3_client.upload_file(str(meta_path), bucket, meta_key)

    return {
        "bucket": bucket,
        "manifest_uri": f"s3://{bucket}/{manifest_key}",
        "shards_uploaded": uploaded,
        "shards_skipped": skipped,
        "total_shards": len(entries),
    }


def build_submit_request(
    *,
    job_name: str,
    job_queue: str,
    job_definition: str,
    bucket: str,
    manifest_key: str,
    num_shards: int,
    model: str = DEFAULT_PRESET,
    dtype: str = "float16",
    truncate_dim: int | None = None,
    batch_size: int = 32,
    max_chars: int = 16000,
) -> dict[str, Any]:
    """Construct the `batch.submit_job` kwargs for 1..10000 shards."""
    if num_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {num_shards}")
    if num_shards > AWS_BATCH_MAX_ARRAY_SIZE:
        raise ValueError(
            f"AWS Batch array jobs support at most {AWS_BATCH_MAX_ARRAY_SIZE} children "
            f"(got {num_shards}); increase --chunks-per-shard in make-manifest."
        )

    preset = get_preset(model)
    resolved_dim = validate_truncate_dim(preset, truncate_dim)

    env = [
        {"name": "EMBED_MODE", "value": "s3"},
        {"name": "EMBED_BACKEND", "value": "local"},
        {"name": "S3_BUCKET", "value": bucket},
        {"name": "S3_MANIFEST_KEY", "value": manifest_key},
        {"name": "EMBED_MODEL", "value": preset.key},
        {"name": "EMBED_DTYPE", "value": dtype},
        {"name": "EMBED_BATCH_SIZE", "value": str(batch_size)},
        {"name": "EMBED_MAX_CHARS", "value": str(max_chars)},
        {"name": "EMBED_TRUNCATE_DIM", "value": str(resolved_dim)},
    ]

    req: dict[str, Any] = {
        "jobName": job_name,
        "jobQueue": job_queue,
        "jobDefinition": job_definition,
        "containerOverrides": {"environment": env},
    }
    if num_shards == 1:
        # AWS Batch rejects arrayProperties.size == 1; submit as a single job.
        env.append({"name": "AWS_BATCH_JOB_ARRAY_INDEX", "value": "0"})
    else:
        req["arrayProperties"] = {"size": num_shards}

    return req


def submit_batch_job(
    *,
    job_name: str,
    job_queue: str,
    job_definition: str,
    bucket: str,
    manifest_key: str,
    num_shards: int,
    model: str = DEFAULT_PRESET,
    dtype: str = "float16",
    truncate_dim: int | None = None,
    batch_size: int = 32,
    max_chars: int = 16000,
    batch_client: Any | None = None,
) -> dict[str, Any]:
    """Submit the embedding job to AWS Batch."""
    if batch_client is None:
        import boto3

        batch_client = boto3.client("batch")

    req = build_submit_request(
        job_name=job_name,
        job_queue=job_queue,
        job_definition=job_definition,
        bucket=bucket,
        manifest_key=manifest_key,
        num_shards=num_shards,
        model=model,
        dtype=dtype,
        truncate_dim=truncate_dim,
        batch_size=batch_size,
        max_chars=max_chars,
    )
    resp = batch_client.submit_job(**req)
    return {
        "job_id": resp["jobId"],
        "job_name": resp["jobName"],
        "job_arn": resp.get("jobArn"),
        "num_shards": num_shards,
        "manifest_uri": f"s3://{bucket}/{manifest_key}",
    }


def get_job_status(job_id: str, *, batch_client: Any | None = None) -> dict[str, Any]:
    """Describe an AWS Batch job and summarize array child states."""
    if batch_client is None:
        import boto3

        batch_client = boto3.client("batch")

    resp = batch_client.describe_jobs(jobs=[job_id])
    jobs = resp.get("jobs", [])
    if not jobs:
        raise LookupError(f"AWS Batch job not found: {job_id}")
    job = jobs[0]
    array_props = job.get("arrayProperties") or {}
    return {
        "job_id": job["jobId"],
        "job_name": job["jobName"],
        "status": job["status"],
        "status_reason": job.get("statusReason", ""),
        "array_size": array_props.get("size"),
        "status_summary": array_props.get("statusSummary", {}),
    }


def wait_for_job(
    job_id: str,
    *,
    poll_interval: float = 30.0,
    batch_client: Any | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Poll an AWS Batch job until it reaches SUCCEEDED or FAILED."""
    while True:
        info = get_job_status(job_id, batch_client=batch_client)
        LOGGER.info(
            "Job %s status=%s summary=%s",
            job_id,
            info["status"],
            info["status_summary"],
        )
        if info["status"] in ("SUCCEEDED", "FAILED"):
            return info
        sleep_fn(poll_interval)


def collect_embeddings(
    *,
    manifest_source: str,
    out_dir: Path,
    bucket: str | None = None,
    overwrite: bool = False,
    s3_client: Any | None = None,
) -> dict[str, Any]:
    """Download completed Parquet embedding shards listed in a manifest from S3."""
    if s3_client is None:
        import boto3

        s3_client = boto3.client("s3")

    if manifest_source.startswith("s3://"):
        src_bucket, manifest_key = parse_s3_uri(manifest_source)
        bucket = bucket or src_bucket
        raw = s3_client.get_object(Bucket=src_bucket, Key=manifest_key)["Body"].read()
        entries = [
            ShardEntry(**json.loads(line))
            for line in raw.decode("utf-8").splitlines()
            if line.strip()
        ]
    else:
        entries = load_manifest_local(Path(manifest_source))

    if not bucket:
        raise ValueError("S3 bucket is required (pass --bucket or an s3:// manifest URI)")

    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    skipped = 0
    missing: list[str] = []

    for entry in entries:
        dst = out_dir / Path(entry.output_key).name
        if not overwrite and dst.exists() and dst.stat().st_size > 0:
            skipped += 1
            continue
        try:
            head = s3_client.head_object(Bucket=bucket, Key=entry.output_key)
            if int(head.get("ContentLength", 0)) <= 0:
                missing.append(entry.output_key)
                continue
        except Exception as exc:
            response = getattr(exc, "response", None)
            if isinstance(response, dict):
                code = str(response.get("Error", {}).get("Code", ""))
                status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if code in ("404", "NoSuchKey", "NotFound") or status == 404:
                    missing.append(entry.output_key)
                    continue
            if isinstance(exc, KeyError):
                missing.append(entry.output_key)
                continue
            raise

        tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
        try:
            s3_client.download_file(bucket, entry.output_key, str(tmp))
            os.replace(tmp, dst)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        downloaded += 1

    return {
        "bucket": bucket,
        "out_dir": str(out_dir),
        "downloaded": downloaded,
        "skipped": skipped,
        "missing": missing,
        "total_shards": len(entries),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m embed.batch",
        description="Orchestrate AWS Batch Spot GPU embedding jobs over S3.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # make-manifest
    p_mk = sub.add_parser(
        "make-manifest",
        help="Split local chunk files into deterministic shards and write manifest.jsonl.",
    )
    p_mk.add_argument("--chunks-dir", type=Path, required=True)
    p_mk.add_argument("--out-dir", type=Path, required=True)
    p_mk.add_argument(
        "--s3-prefix",
        default="runs/default",
        help="S3 key prefix for shards and output embeddings (default: runs/default).",
    )
    p_mk.add_argument("--chunks-per-shard", type=int, default=25_000)
    p_mk.add_argument("--num-shards", type=int, default=None)
    p_mk.add_argument(
        "--shard-format",
        choices=("jsonl.gz", "parquet"),
        default="jsonl.gz",
    )
    p_mk.add_argument("--model", default=DEFAULT_PRESET)

    # upload
    p_up = sub.add_parser("upload", help="Upload local shards and manifest to S3.")
    p_up.add_argument("--manifest-dir", type=Path, required=True)
    p_up.add_argument("--bucket", required=True)
    p_up.add_argument("--overwrite", action="store_true")

    # submit
    p_sub = sub.add_parser("submit", help="Submit an AWS Batch GPU embedding job.")
    p_sub.add_argument("--manifest-dir", type=Path, required=True)
    p_sub.add_argument("--bucket", required=True)
    p_sub.add_argument("--job-queue", required=True)
    p_sub.add_argument("--job-definition", required=True)
    p_sub.add_argument("--job-name", default="dutch-law-embed")
    p_sub.add_argument("--model", default=DEFAULT_PRESET)
    p_sub.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    p_sub.add_argument("--truncate-dim", type=int, default=None)
    p_sub.add_argument("--batch-size", type=int, default=32)
    p_sub.add_argument("--max-chars", type=int, default=16000)

    # status
    p_st = sub.add_parser("status", help="Inspect AWS Batch job status.")
    p_st.add_argument("--job-id", required=True)

    # wait
    p_wt = sub.add_parser("wait", help="Poll AWS Batch job until completion.")
    p_wt.add_argument("--job-id", required=True)
    p_wt.add_argument("--poll-interval", type=float, default=30.0)

    # collect
    p_col = sub.add_parser("collect", help="Download completed Parquet shards from S3.")
    p_col.add_argument(
        "--manifest",
        required=True,
        help="Path to local manifest.jsonl or s3://bucket/key URI.",
    )
    p_col.add_argument("--out-dir", type=Path, required=True)
    p_col.add_argument("--bucket", default=None)
    p_col.add_argument("--overwrite", action="store_true")
    p_col.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any output shard is still missing in S3.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.command == "make-manifest":
        entries = make_manifest(
            chunks_dir=args.chunks_dir,
            out_dir=args.out_dir,
            s3_prefix=args.s3_prefix,
            chunks_per_shard=args.chunks_per_shard,
            num_shards=args.num_shards,
            shard_format=args.shard_format,
            model=args.model,
        )
        print(
            json.dumps(
                {
                    "out_dir": str(args.out_dir),
                    "manifest": str(args.out_dir / "manifest.jsonl"),
                    "total_shards": len(entries),
                    "total_chunks": sum(e.chunk_count for e in entries),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "upload":
        summary = upload_manifest(
            manifest_dir=args.manifest_dir,
            bucket=args.bucket,
            overwrite=args.overwrite,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "submit":
        meta = json.loads(
            (args.manifest_dir / "manifest.meta.json").read_text(encoding="utf-8")
        )
        entries = load_manifest_local(args.manifest_dir / "manifest.jsonl")
        summary = submit_batch_job(
            job_name=args.job_name,
            job_queue=args.job_queue,
            job_definition=args.job_definition,
            bucket=args.bucket,
            manifest_key=meta["manifest_key"],
            num_shards=len(entries),
            model=args.model,
            dtype=args.dtype,
            truncate_dim=args.truncate_dim,
            batch_size=args.batch_size,
            max_chars=args.max_chars,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "status":
        info = get_job_status(args.job_id)
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "wait":
        info = wait_for_job(args.job_id, poll_interval=args.poll_interval)
        print(json.dumps(info, indent=2))
        return 0 if info["status"] == "SUCCEEDED" else 1

    if args.command == "collect":
        summary = collect_embeddings(
            manifest_source=args.manifest,
            out_dir=args.out_dir,
            bucket=args.bucket,
            overwrite=args.overwrite,
        )
        print(json.dumps(summary, indent=2))
        if args.strict and summary["missing"]:
            return 1
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
