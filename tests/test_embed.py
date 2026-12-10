"""Unit and end-to-end tests for the optional embedding pipeline (`embed/`).

All tests run locally at $0 cost with zero GPU, network, or AWS credentials.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from embed.batch import (
    build_submit_request,
    collect_embeddings,
    load_manifest_local,
    make_manifest,
    upload_manifest,
)
from embed.presets import (
    DEFAULT_PRESET,
    PRESETS,
    format_document,
    format_query,
    get_preset,
    list_presets,
    validate_truncate_dim,
)
from embed.worker import (
    ChunkRecord,
    embed_api,
    embed_dummy,
    main as worker_main,
    run_filesystem,
    run_s3_shard,
)

# ---------------------------------------------------------------------------
# Helpers / fakes
# ---------------------------------------------------------------------------


def _sample_chunks(count: int = 6) -> list[dict[str, str]]:
    return [
        {
            "chunk_id": f"chunk-{i:04d}",
            "doc_id": f"BWBR0005290" if i % 2 == 0 else f"ECLI:NL:HR:2024:{100 + i}",
            "source": "bwb" if i % 2 == 0 else "rechtspraak",
            "text": f"Artikel {i + 1}. Hij die jegens een ander een onrechtmatige daad pleegt ({i}).",
        }
        for i in range(count)
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_parquet_chunks(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "chunk_id": [r["chunk_id"] for r in rows],
            "doc_id": [r["doc_id"] for r in rows],
            "source": [r["source"] for r in rows],
            "text": [r["text"] for r in rows],
        }
    )
    pq.write_table(table, path)


class FakeS3Client:
    """In-memory S3 stub implementing the subset used by worker.py and batch.py."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.upload_calls: list[tuple[str, str]] = []
        self.download_calls: list[tuple[str, str]] = []

    def put_bytes(self, bucket: str, key: str, data: bytes) -> None:
        self.objects[(bucket, key)] = data

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            err = RuntimeError("Not Found")
            err.response = {"Error": {"Code": "404"}, "ResponseMetadata": {"HTTPStatusCode": 404}}  # type: ignore[attr-defined]
            raise err
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise KeyError((Bucket, Key))
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.objects[(bucket, key)] = Path(filename).read_bytes()
        self.upload_calls.append((bucket, key))

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        if (bucket, key) not in self.objects:
            raise KeyError((bucket, key))
        Path(filename).write_bytes(self.objects[(bucket, key)])
        self.download_calls.append((bucket, key))


# ---------------------------------------------------------------------------
# 1. Presets & prompt formatting
# ---------------------------------------------------------------------------


def test_presets_registry_and_lookup() -> None:
    expected_keys = {
        "harrier-0.6b",
        "harrier-27b",
        "qwen3-0.6b",
        "qwen3-4b",
        "qwen3-8b",
        "jina-v5-small",
        "jina-v5-nano",
        "voyage-4-nano",
        "voyage-4-lite",
        "voyage-4-large",
        "bge-m3",
    }
    assert DEFAULT_PRESET == "harrier-0.6b"
    assert expected_keys.issubset(set(PRESETS.keys()))
    assert len(list_presets()) == len(PRESETS)

    # Lookup by both short key and exact HF model_id
    by_key = get_preset("harrier-0.6b")
    by_id = get_preset("microsoft/harrier-oss-v1-0.6b")
    assert by_key == by_id
    assert by_key.default_dim == 1024
    assert by_key.licence == "MIT"
    assert by_key.max_tokens == 32768
    assert by_key.mteb_multilingual_v2 == pytest.approx(69.0)

    # Voyage 4 shared vector space
    assert get_preset("voyage-4-nano").shared_space_group == "voyage-4"
    assert get_preset("voyage-4-lite").shared_space_group == "voyage-4"
    assert get_preset("voyage-4-large").shared_space_group == "voyage-4"

    with pytest.raises(KeyError, match="Unknown embedding preset"):
        get_preset("does-not-exist")


def test_prompt_formatting_per_model_family() -> None:
    # Harrier / Qwen3: asymmetric Instruct + Query, raw document
    q_harrier = format_query("harrier-0.6b", "onrechtmatige daad", task="Find Dutch tort law")
    assert q_harrier == "Instruct: Find Dutch tort law\nQuery: onrechtmatige daad"
    assert format_document("harrier-0.6b", "Artikel 6:162 BW") == "Artikel 6:162 BW"

    q_qwen = format_query("qwen3-4b", "huurrecht")
    assert q_qwen.startswith("Instruct: ")
    assert q_qwen.endswith("\nQuery: huurrecht")
    assert format_document("qwen3-4b", "Artikel 7:201 BW") == "Artikel 7:201 BW"

    # Jina v5: Query: / Document: prefixes
    assert format_query("jina-v5-small", "avg boete") == "Query: avg boete"
    assert format_document("jina-v5-small", "Artikel 83 AVG") == "Document: Artikel 83 AVG"
    assert format_query("jina-v5-nano", "avg boete") == "Query: avg boete"
    assert format_document("jina-v5-nano", "Artikel 83 AVG") == "Document: Artikel 83 AVG"

    # Voyage 4 nano (local open weights): explicit retrieval prefixes
    assert format_query("voyage-4-nano", "ontslag op staande voet").startswith(
        "Represent the query for retrieving supporting documents: "
    )
    assert format_document("voyage-4-nano", "Artikel 7:677 BW") == (
        "Represent the document for retrieval: Artikel 7:677 BW"
    )

    # Voyage 4 API & BGE-M3: raw text (Voyage API uses input_type field)
    assert format_query("voyage-4-lite", "test query") == "test query"
    assert format_document("voyage-4-large", "test doc") == "test doc"
    assert format_query("bge-m3", "test query") == "test query"
    assert format_document("bge-m3", "test doc") == "test doc"


def test_matryoshka_dim_validation() -> None:
    assert validate_truncate_dim("harrier-0.6b", None) == 1024
    assert validate_truncate_dim("harrier-0.6b", 1024) == 1024
    with pytest.raises(ValueError, match="does not support Matryoshka"):
        validate_truncate_dim("harrier-0.6b", 512)

    assert validate_truncate_dim("qwen3-0.6b", 256) == 256
    assert validate_truncate_dim("voyage-4-nano", 1024) == 1024
    assert validate_truncate_dim("voyage-4-lite", 2048) == 2048

    with pytest.raises(ValueError, match="exceeds maximum dim"):
        validate_truncate_dim("qwen3-0.6b", 2048)
    with pytest.raises(ValueError, match="positive"):
        validate_truncate_dim("qwen3-0.6b", 0)


# ---------------------------------------------------------------------------
# 2. Worker dummy mode (JSONL & Parquet input, float16 & float32, resume)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("input_fmt", ["jsonl", "jsonl.gz", "parquet"])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_worker_dummy_end_to_end(tmp_path: Path, input_fmt: str, dtype: str) -> None:
    rows = _sample_chunks(8)
    if input_fmt == "jsonl":
        src = tmp_path / "chunks.jsonl"
        _write_jsonl(src, rows)
    elif input_fmt == "jsonl.gz":
        src = tmp_path / "chunks.jsonl.gz"
        with gzip.open(src, "wt", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    else:
        src = tmp_path / "chunks.parquet"
        _write_parquet_chunks(src, rows)

    out = tmp_path / f"emb_{input_fmt}_{dtype}.parquet"
    exit_code = worker_main(
        [
            "--mode",
            "dummy",
            "--model",
            "qwen3-0.6b",
            "--truncate-dim",
            "128",
            "--dtype",
            dtype,
            "--input",
            str(src),
            "--output",
            str(out),
        ]
    )
    assert exit_code == 0
    assert out.exists()

    table = pq.read_table(out)
    assert table.column_names == ["chunk_id", "doc_id", "source", "model", "dim", "embedding"]
    assert table.num_rows == len(rows)
    assert table["chunk_id"].to_pylist() == [r["chunk_id"] for r in rows]
    assert table["doc_id"].to_pylist() == [r["doc_id"] for r in rows]
    assert table["source"].to_pylist() == [r["source"] for r in rows]
    assert set(table["model"].to_pylist()) == {"dummy:qwen3-0.6b"}
    assert set(table["dim"].to_pylist()) == {128}

    expected_val_type = pa.float16() if dtype == "float16" else pa.float32()
    assert table.schema.field("embedding").type == pa.list_(expected_val_type, 128)

    vectors = table["embedding"].to_pylist()
    tol = 1e-2 if dtype == "float16" else 1e-5
    for vec in vectors:
        assert len(vec) == 128
        norm = math.sqrt(sum(float(x) * float(x) for x in vec))
        assert norm == pytest.approx(1.0, abs=tol)

    # Determinism: recomputing produces identical vectors
    v1 = embed_dummy(["Artikel 1"], dim=64, model_name="dummy:harrier-0.6b")
    v2 = embed_dummy(["Artikel 1"], dim=64, model_name="dummy:harrier-0.6b")
    v3 = embed_dummy(["Artikel 2"], dim=64, model_name="dummy:harrier-0.6b")
    assert v1 == v2
    assert v1 != v3


def test_worker_resume_and_overwrite_idempotency(tmp_path: Path) -> None:
    in_dir = tmp_path / "chunks"
    out_dir = tmp_path / "embeddings"
    _write_jsonl(in_dir / "part-00.jsonl", _sample_chunks(4))
    _write_jsonl(in_dir / "part-01.jsonl", _sample_chunks(3))

    preset = get_preset("qwen3-0.6b")
    stats1 = run_filesystem(
        input_path=in_dir,
        output_path=out_dir,
        mode="dummy",
        preset=preset,
        dim=64,
        dtype="float16",
    )
    assert stats1.files_processed == 2
    assert stats1.files_skipped == 0
    assert stats1.chunks_embedded == 7

    # Second run without --overwrite skips both existing Parquet files
    mtime_before = (out_dir / "part-00.parquet").stat().st_mtime_ns
    stats2 = run_filesystem(
        input_path=in_dir,
        output_path=out_dir,
        mode="dummy",
        preset=preset,
        dim=64,
        dtype="float16",
        overwrite=False,
    )
    assert stats2.files_processed == 0
    assert stats2.files_skipped == 2
    assert stats2.chunks_embedded == 0
    assert (out_dir / "part-00.parquet").stat().st_mtime_ns == mtime_before

    # Third run with overwrite=True recomputes both
    stats3 = run_filesystem(
        input_path=in_dir,
        output_path=out_dir,
        mode="dummy",
        preset=preset,
        dim=64,
        dtype="float16",
        overwrite=True,
    )
    assert stats3.files_processed == 2
    assert stats3.files_skipped == 0
    assert stats3.chunks_embedded == 7


def test_worker_rejects_missing_required_fields(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    _write_jsonl(bad, [{"chunk_id": "c1", "doc_id": "d1", "text": "missing source"}])

    with pytest.raises(ValueError, match="Missing required field"):
        run_filesystem(
            input_path=bad,
            output_path=tmp_path / "out.parquet",
            mode="dummy",
            preset=get_preset("harrier-0.6b"),
            dim=1024,
        )


# ---------------------------------------------------------------------------
# 3. API mode (Voyage payload + 429 retry backoff)
# ---------------------------------------------------------------------------


def test_embed_api_voyage_payload_and_429_retry() -> None:
    captured_payloads: list[dict[str, Any]] = []
    sleeps: list[float] = []
    calls = {"n": 0}

    def fake_transport(
        req: urllib.request.Request, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        calls["n"] += 1
        body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
        captured_payloads.append(body)
        if calls["n"] == 1:
            return 429, {"retry-after": "0.5"}, b'{"detail":"rate limited"}'
        # Return out-of-order indices to verify sorting by index
        resp = {
            "data": [
                {"index": 1, "embedding": [0.0, 3.0, 4.0, 0.0]},
                {"index": 0, "embedding": [3.0, 4.0, 0.0, 0.0]},
            ]
        }
        return 200, {}, json.dumps(resp).encode("utf-8")

    preset = get_preset("voyage-4-lite")
    vectors = embed_api(
        ["doc zero", "doc one"],
        preset=preset,
        dim=4,
        api_key="test-key",
        batch_size=8,
        request_fn=fake_transport,
        sleep_fn=sleeps.append,
    )
    assert calls["n"] == 2
    assert sleeps == [0.5]
    assert captured_payloads[0]["model"] == "voyage-4-lite"
    assert captured_payloads[0]["input_type"] == "document"
    assert captured_payloads[0]["output_dimension"] == 4
    assert vectors[0] == pytest.approx([0.6, 0.8, 0.0, 0.0])
    assert vectors[1] == pytest.approx([0.0, 0.6, 0.8, 0.0])


# ---------------------------------------------------------------------------
# 4. Deterministic manifest partitioning, S3 worker mode & Batch submit
# ---------------------------------------------------------------------------


def test_batch_make_manifest_deterministic_and_s3_roundtrip(tmp_path: Path) -> None:
    chunks_dir = tmp_path / "chunks"
    _write_jsonl(chunks_dir / "b.jsonl", _sample_chunks(5))
    _write_parquet_chunks(
        chunks_dir / "a.parquet",
        [
            {
                "chunk_id": f"extra-{i:02d}",
                "doc_id": "CELEX:62020CJ0001",
                "source": "eurlex",
                "text": f"EU Court paragraph {i}.",
            }
            for i in range(4)
        ],
    )

    out1 = tmp_path / "stage1"
    out2 = tmp_path / "stage2"

    entries1 = make_manifest(
        chunks_dir=chunks_dir,
        out_dir=out1,
        s3_prefix="runs/test-run",
        chunks_per_shard=4,
        model="qwen3-0.6b",
    )
    entries2 = make_manifest(
        chunks_dir=chunks_dir,
        out_dir=out2,
        s3_prefix="runs/test-run",
        chunks_per_shard=4,
        model="qwen3-0.6b",
    )

    # 9 chunks with chunks_per_shard=4 -> 3 shards (4, 4, 1)
    assert [e.chunk_count for e in entries1] == [4, 4, 1]
    assert entries1 == entries2
    assert (out1 / "manifest.jsonl").read_bytes() == (out2 / "manifest.jsonl").read_bytes()
    assert load_manifest_local(out1 / "manifest.jsonl") == entries1

    # Upload to fake S3 (idempotent on second upload)
    fake_s3 = FakeS3Client()
    up1 = upload_manifest(manifest_dir=out1, bucket="test-bucket", s3_client=fake_s3)
    assert up1["shards_uploaded"] == 3
    assert up1["shards_skipped"] == 0

    up2 = upload_manifest(manifest_dir=out1, bucket="test-bucket", s3_client=fake_s3)
    assert up2["shards_uploaded"] == 0
    assert up2["shards_skipped"] == 3

    # Execute all 3 shards via S3 array worker mode (dummy backend)
    preset = get_preset("qwen3-0.6b")
    for idx in range(3):
        st = run_s3_shard(
            bucket="test-bucket",
            manifest_key="runs/test-run/manifest.jsonl",
            array_index=idx,
            embed_backend="dummy",
            preset=preset,
            dim=64,
            dtype="float16",
            s3_client=fake_s3,
        )
        assert st.files_processed == 1
        assert st.files_skipped == 0

    # Re-running shard 1 simulates Spot retry after upload: must skip cleanly
    retry_st = run_s3_shard(
        bucket="test-bucket",
        manifest_key="runs/test-run/manifest.jsonl",
        array_index=1,
        embed_backend="dummy",
        preset=preset,
        dim=64,
        dtype="float16",
        s3_client=fake_s3,
    )
    assert retry_st.files_processed == 0
    assert retry_st.files_skipped == 1

    # Collect completed Parquet shards locally and verify total row count = 9
    collected_dir = tmp_path / "collected"
    col = collect_embeddings(
        manifest_source="s3://test-bucket/runs/test-run/manifest.jsonl",
        out_dir=collected_dir,
        s3_client=fake_s3,
    )
    assert col["downloaded"] == 3
    assert col["missing"] == []

    total_rows = sum(
        pq.read_table(collected_dir / f"shard-{i:05d}.parquet").num_rows
        for i in range(3)
    )
    assert total_rows == 9


def test_build_submit_request_single_vs_array() -> None:
    single = build_submit_request(
        job_name="single-shard",
        job_queue="q",
        job_definition="jd",
        bucket="b",
        manifest_key="runs/r/manifest.jsonl",
        num_shards=1,
        model="harrier-0.6b",
    )
    assert "arrayProperties" not in single
    env_map = {e["name"]: e["value"] for e in single["containerOverrides"]["environment"]}
    assert env_map["AWS_BATCH_JOB_ARRAY_INDEX"] == "0"
    assert env_map["EMBED_MODEL"] == "harrier-0.6b"

    array_req = build_submit_request(
        job_name="multi-shard",
        job_queue="q",
        job_definition="jd",
        bucket="b",
        manifest_key="runs/r/manifest.jsonl",
        num_shards=12,
        model="qwen3-0.6b",
        truncate_dim=512,
    )
    assert array_req["arrayProperties"] == {"size": 12}
    env_map2 = {e["name"]: e["value"] for e in array_req["containerOverrides"]["environment"]}
    assert "AWS_BATCH_JOB_ARRAY_INDEX" not in env_map2
    assert env_map2["EMBED_TRUNCATE_DIM"] == "512"
