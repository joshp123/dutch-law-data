"""Chunk embedding worker supporting local, API, AWS Batch S3, and dummy modes.

Consumes chunk files produced by `parse/` (`.jsonl`, `.jsonl.gz`, or `.parquet`)
requiring columns/fields `chunk_id`, `doc_id`, `source`, and `text`. Writes
compact Parquet files with schema:

    chunk_id:  string
    doc_id:    string
    source:    string
    model:     string
    dim:       int32
    embedding: fixed_size_list<float16 | float32>[dim]

Usage examples:
    # Fast zero-ML-dependency pipeline smoke test
    python -m embed.worker --mode dummy --input chunks.jsonl --output out.parquet

    # Local Apple Silicon / CUDA / CPU embedding
    python -m embed.worker --mode local --model harrier-0.6b \\
        --input ./chunks/ --output ./embeddings/ --dtype float16

    # Voyage AI or OpenAI-compatible API
    VOYAGE_API_KEY=... python -m embed.worker --mode api --model voyage-4-lite \\
        --input chunks.parquet --output out.parquet

    # AWS Batch GPU array job (reads AWS_BATCH_JOB_ARRAY_INDEX + S3 manifest)
    python -m embed.worker --mode s3 --manifest s3://my-bucket/runs/r1/manifest.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import math
import os
import random
import signal
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from embed.presets import (
    DEFAULT_PRESET,
    ModelPreset,
    format_document,
    get_preset,
    list_presets,
    validate_truncate_dim,
)

LOGGER = logging.getLogger("embed.worker")

REQUIRED_CHUNK_FIELDS = ("chunk_id", "doc_id", "source", "text")
SUPPORTED_INPUT_SUFFIXES = (".jsonl", ".jsonl.gz", ".parquet")
VOYAGE_API_URL = "https://api.voyageai.com/v1/embeddings"
OPENAI_API_URL = "https://api.openai.com/v1/embeddings"
RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class ChunkRecord:
    """Minimal chunk payload needed for embedding."""

    chunk_id: str
    doc_id: str
    source: str
    text: str


@dataclass(frozen=True)
class WorkerStats:
    """Summary returned by a worker run."""

    files_processed: int
    files_skipped: int
    chunks_embedded: int
    output_paths: tuple[str, ...]


# ---------------------------------------------------------------------------
# Input / output helpers
# ---------------------------------------------------------------------------


def discover_input_files(input_path: Path) -> list[Path]:
    """Return sorted chunk files from a single file or directory."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.is_file():
        if not _is_supported_chunk_file(input_path):
            raise ValueError(
                f"Unsupported chunk file format: {input_path.name} "
                f"(expected one of {', '.join(SUPPORTED_INPUT_SUFFIXES)})"
            )
        return [input_path]
    files = sorted(
        p for p in input_path.rglob("*") if p.is_file() and _is_supported_chunk_file(p)
    )
    if not files:
        raise FileNotFoundError(
            f"No chunk files ({', '.join(SUPPORTED_INPUT_SUFFIXES)}) found under {input_path}"
        )
    return files


def _is_supported_chunk_file(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(suffix) for suffix in SUPPORTED_INPUT_SUFFIXES)


def _strip_chunk_suffix(name: str) -> str:
    lower = name.lower()
    for suffix in (".jsonl.gz", ".jsonl", ".parquet"):
        if lower.endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def read_chunks(path: Path) -> list[ChunkRecord]:
    """Read chunk records from a `.jsonl`, `.jsonl.gz`, or `.parquet` file."""
    lower = path.name.lower()
    if lower.endswith(".parquet"):
        return _read_chunks_parquet(path)
    if lower.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return _read_chunks_jsonl_stream(fh, source_name=str(path))
    if lower.endswith(".jsonl"):
        with path.open("r", encoding="utf-8") as fh:
            return _read_chunks_jsonl_stream(fh, source_name=str(path))
    raise ValueError(f"Unsupported chunk file: {path}")


def _read_chunks_jsonl_stream(stream: Iterable[str], source_name: str) -> list[ChunkRecord]:
    records: list[ChunkRecord] = []
    for line_no, raw_line in enumerate(stream, start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {source_name}:{line_no}: {exc}"
            ) from exc
        if not isinstance(obj, dict):
            raise ValueError(
                f"Expected JSON object in {source_name}:{line_no}, got {type(obj).__name__}"
            )
        missing = [f for f in REQUIRED_CHUNK_FIELDS if f not in obj or obj[f] is None]
        if missing:
            raise ValueError(
                f"Missing required field(s) {missing} in {source_name}:{line_no}"
            )
        records.append(
            ChunkRecord(
                chunk_id=str(obj["chunk_id"]),
                doc_id=str(obj["doc_id"]),
                source=str(obj["source"]),
                text=str(obj["text"]),
            )
        )
    return records


def _read_chunks_parquet(path: Path) -> list[ChunkRecord]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    missing = [col for col in REQUIRED_CHUNK_FIELDS if col not in table.column_names]
    if missing:
        raise ValueError(
            f"Missing required column(s) {missing} in Parquet file {path}"
        )
    chunk_ids = table["chunk_id"].to_pylist()
    doc_ids = table["doc_id"].to_pylist()
    sources = table["source"].to_pylist()
    texts = table["text"].to_pylist()

    records: list[ChunkRecord] = []
    for idx, (cid, did, src, txt) in enumerate(zip(chunk_ids, doc_ids, sources, texts)):
        if cid is None or did is None or src is None or txt is None:
            raise ValueError(f"Null required field at row {idx} in {path}")
        records.append(
            ChunkRecord(
                chunk_id=str(cid),
                doc_id=str(did),
                source=str(src),
                text=str(txt),
            )
        )
    return records


def write_embeddings_parquet(
    output_path: Path,
    chunks: Sequence[ChunkRecord],
    vectors: Sequence[Sequence[float]],
    *,
    model_name: str,
    dim: int,
    dtype: str = "float16",
) -> None:
    """Write embeddings to Parquet atomically with fixed-size list vectors."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if len(chunks) != len(vectors):
        raise ValueError(
            f"Chunk count ({len(chunks)}) does not match vector count ({len(vectors)})"
        )
    if dtype not in ("float16", "float32"):
        raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float16' or 'float32'")

    flat: list[float] = []
    for idx, vec in enumerate(vectors):
        if len(vec) != dim:
            raise ValueError(
                f"Vector at index {idx} has dim {len(vec)}, expected {dim}"
            )
        flat.extend(float(x) for x in vec)

    float32_values = pa.array(flat, type=pa.float32())
    if dtype == "float16":
        value_type = pa.float16()
        arrow_values = float32_values.cast(pa.float16(), safe=False)
    else:
        value_type = pa.float32()
        arrow_values = float32_values

    embedding_col = pa.FixedSizeListArray.from_arrays(arrow_values, dim)

    schema = pa.schema(
        [
            ("chunk_id", pa.string()),
            ("doc_id", pa.string()),
            ("source", pa.string()),
            ("model", pa.string()),
            ("dim", pa.int32()),
            ("embedding", pa.list_(value_type, dim)),
        ]
    )

    table = pa.table(
        {
            "chunk_id": pa.array([c.chunk_id for c in chunks], type=pa.string()),
            "doc_id": pa.array([c.doc_id for c in chunks], type=pa.string()),
            "source": pa.array([c.source for c in chunks], type=pa.string()),
            "model": pa.array([model_name] * len(chunks), type=pa.string()),
            "dim": pa.array([dim] * len(chunks), type=pa.int32()),
            "embedding": embedding_col,
        },
        schema=schema,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    try:
        pq.write_table(table, tmp_path, compression="zstd")
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Text preparation & vector normalization
# ---------------------------------------------------------------------------


def prepare_document_texts(
    chunks: Sequence[ChunkRecord],
    preset: ModelPreset,
    max_chars: int = 16000,
) -> list[str]:
    """Clip raw chunk text to `max_chars` (if > 0) and apply preset formatting."""
    texts: list[str] = []
    for chunk in chunks:
        raw = chunk.text[:max_chars] if max_chars > 0 else chunk.text
        texts.append(format_document(preset, raw))
    return texts


def truncate_and_normalize(
    vectors: Sequence[Sequence[float]],
    dim: int,
    normalize: bool = True,
) -> list[list[float]]:
    """Apply Matryoshka truncation to `dim` and L2-normalize each vector."""
    result: list[list[float]] = []
    for idx, vec in enumerate(vectors):
        if len(vec) < dim:
            raise ValueError(
                f"Backend returned dim {len(vec)} < requested dim {dim} at row {idx}"
            )
        sliced = [float(x) for x in vec[:dim]]
        if normalize:
            norm = math.sqrt(sum(x * x for x in sliced))
            if norm > 0.0:
                inv = 1.0 / norm
                sliced = [x * inv for x in sliced]
        result.append(sliced)
    return result


# ---------------------------------------------------------------------------
# Embedding backends
# ---------------------------------------------------------------------------


def embed_dummy(
    texts: Sequence[str],
    *,
    dim: int,
    model_name: str,
) -> list[list[float]]:
    """Deterministic, zero-ML-dependency L2-normalized hash embeddings."""
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    # 32 signed int16 values per 64-byte blake2b block
    blocks_needed = (dim + 31) // 32
    prefix = model_name.encode("utf-8") + b"\x00"
    vectors: list[list[float]] = []

    for text in texts:
        seed = prefix + text.encode("utf-8")
        vals: list[float] = []
        for block_idx in range(blocks_needed):
            digest = hashlib.blake2b(
                seed + struct.pack("<I", block_idx),
                digest_size=64,
            ).digest()
            ints = struct.unpack("<32h", digest)
            vals.extend(v / 32768.0 for v in ints)
        sliced = vals[:dim]
        norm = math.sqrt(sum(x * x for x in sliced))
        if norm == 0.0:
            sliced[0] = 1.0
        else:
            inv = 1.0 / norm
            sliced = [x * inv for x in sliced]
        vectors.append(sliced)
    return vectors


class LocalEmbedder:
    """PyTorch CUDA / Apple Silicon MPS / CPU embedder via sentence-transformers."""

    def __init__(
        self,
        preset: ModelPreset,
        *,
        device: str | None = None,
        batch_size: int = 32,
        truncate_dim: int | None = None,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.preset = preset
        self.batch_size = batch_size
        self.dim = validate_truncate_dim(preset, truncate_dim)
        self.device = device or self._detect_device(torch)
        self.torch_dtype = self._select_torch_dtype(torch, self.device)

        model_kwargs: dict[str, Any] = {}
        if self.torch_dtype is not None:
            model_kwargs["torch_dtype"] = self.torch_dtype

        LOGGER.info(
            "Loading %s on device=%s dtype=%s dim=%d",
            preset.model_id,
            self.device,
            self.torch_dtype,
            self.dim,
        )
        self.model = SentenceTransformer(
            preset.model_id,
            device=self.device,
            trust_remote_code=preset.trust_remote_code,
            model_kwargs=model_kwargs,
        )

    @staticmethod
    def _detect_device(torch_mod: Any) -> str:
        if torch_mod.cuda.is_available():
            return "cuda"
        mps = getattr(torch_mod.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"

    @staticmethod
    def _select_torch_dtype(torch_mod: Any, device: str) -> Any:
        if device.startswith("cuda"):
            major, _minor = torch_mod.cuda.get_device_capability()
            return torch_mod.bfloat16 if major >= 8 else torch_mod.float16
        if device == "mps":
            return torch_mod.float16
        return torch_mod.float32

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        import torch

        use_autocast = self.device.startswith("cuda") and self.torch_dtype in (
            torch.bfloat16,
            torch.float16,
        )
        with torch.inference_mode():
            if use_autocast:
                with torch.autocast(device_type="cuda", dtype=self.torch_dtype):
                    raw = self.model.encode(
                        list(texts),
                        batch_size=self.batch_size,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                    )
            else:
                raw = self.model.encode(
                    list(texts),
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )
        rows = raw.tolist()
        return truncate_and_normalize(rows, self.dim, normalize=True)


def _iter_api_batches(
    texts: Sequence[str],
    *,
    batch_size: int,
    max_batch_chars: int,
) -> Iterable[list[str]]:
    batch: list[str] = []
    char_count = 0
    for text in texts:
        text_len = len(text)
        if batch and (
            len(batch) >= batch_size
            or (max_batch_chars > 0 and char_count + text_len > max_batch_chars)
        ):
            yield batch
            batch = []
            char_count = 0
        batch.append(text)
        char_count += text_len
    if batch:
        yield batch


def embed_api(
    texts: Sequence[str],
    *,
    preset: ModelPreset,
    dim: int,
    api_url: str | None = None,
    api_key: str | None = None,
    batch_size: int = 64,
    max_batch_chars: int = 120_000,
    timeout_seconds: float = 60.0,
    max_retries: int = 6,
    base_backoff: float = 1.0,
    request_fn: Callable[[urllib.request.Request, float], tuple[int, dict[str, str], bytes]]
    | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[list[float]]:
    """Embed texts via Voyage AI or any OpenAI-compatible `/v1/embeddings` API."""
    if not texts:
        return []

    is_voyage = preset.api_provider == "voyage" or (
        api_url is not None and "voyageai.com" in api_url
    )
    url = api_url or (VOYAGE_API_URL if is_voyage else OPENAI_API_URL)

    token = api_key
    if token is None:
        token = (
            os.environ.get("VOYAGE_API_KEY")
            if is_voyage
            else os.environ.get("OPENAI_API_KEY")
        )
    if not token and ("voyageai.com" in url or "openai.com" in url):
        env_var = "VOYAGE_API_KEY" if is_voyage else "OPENAI_API_KEY"
        raise RuntimeError(
            f"Missing API key for {url}. Set {env_var} or pass --api-key."
        )

    transport = request_fn or _default_http_post
    all_vectors: list[list[float]] = []

    for batch in _iter_api_batches(
        texts,
        batch_size=batch_size,
        max_batch_chars=max_batch_chars,
    ):
        payload: dict[str, Any] = {
            "model": preset.model_id,
            "input": batch,
        }
        if is_voyage:
            payload["input_type"] = "document"
            if preset.supports_matryoshka:
                payload["output_dimension"] = dim
        else:
            if preset.supports_matryoshka and dim != preset.default_dim:
                payload["dimensions"] = dim

        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        body_bytes = json.dumps(payload).encode("utf-8")
        response_data = _post_with_retries(
            url=url,
            body=body_bytes,
            headers=headers,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            base_backoff=base_backoff,
            transport=transport,
            sleep_fn=sleep_fn,
        )

        items = response_data.get("data")
        if not isinstance(items, list) or len(items) != len(batch):
            raise RuntimeError(
                f"API returned unexpected data length: expected {len(batch)}, "
                f"got {len(items) if isinstance(items, list) else type(items).__name__}"
            )
        items_sorted = sorted(items, key=lambda item: int(item.get("index", 0)))
        batch_vecs = [item["embedding"] for item in items_sorted]
        all_vectors.extend(truncate_and_normalize(batch_vecs, dim, normalize=True))

    return all_vectors


def _default_http_post(
    req: urllib.request.Request,
    timeout: float,
) -> tuple[int, dict[str, str], bytes]:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), headers, resp.read()
    except urllib.error.HTTPError as err:
        headers = {k.lower(): v for k, v in err.headers.items()} if err.headers else {}
        body = err.read() if err.fp is not None else b""
        return int(err.code), headers, body


def _post_with_retries(
    *,
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout_seconds: float,
    max_retries: int,
    base_backoff: float,
    transport: Callable[[urllib.request.Request, float], tuple[int, dict[str, str], bytes]],
    sleep_fn: Callable[[float], None],
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            status, resp_headers, resp_body = transport(req, timeout_seconds)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            delay = base_backoff * (2**attempt) + random.uniform(0.0, 0.25)
            LOGGER.warning(
                "API network error (%s), retrying in %.2fs (attempt %d/%d)",
                exc,
                delay,
                attempt + 1,
                max_retries,
            )
            sleep_fn(delay)
            continue

        if 200 <= status < 300:
            return json.loads(resp_body.decode("utf-8"))

        snippet = resp_body.decode("utf-8", errors="replace")[:400]
        if status in RETRYABLE_HTTP_STATUS and attempt < max_retries:
            retry_after = resp_headers.get("retry-after")
            if retry_after is not None:
                try:
                    delay = max(0.0, float(retry_after))
                except ValueError:
                    delay = base_backoff * (2**attempt)
            else:
                delay = base_backoff * (2**attempt) + random.uniform(0.0, 0.25)
            LOGGER.warning(
                "API HTTP %d (%s), retrying in %.2fs (attempt %d/%d)",
                status,
                snippet,
                delay,
                attempt + 1,
                max_retries,
            )
            sleep_fn(delay)
            continue

        raise RuntimeError(f"Embedding API failed with HTTP {status}: {snippet}")

    raise RuntimeError(f"Embedding API failed after {max_retries + 1} attempts: {last_error}")


# ---------------------------------------------------------------------------
# High-level runners
# ---------------------------------------------------------------------------


def embed_file(
    input_file: Path,
    output_file: Path,
    *,
    mode: str,
    preset: ModelPreset,
    dim: int,
    dtype: str = "float16",
    max_chars: int = 16000,
    batch_size: int = 32,
    overwrite: bool = False,
    local_embedder: LocalEmbedder | None = None,
    api_url: str | None = None,
    api_key: str | None = None,
    api_max_batch_chars: int = 120_000,
    api_request_fn: Callable[
        [urllib.request.Request, float], tuple[int, dict[str, str], bytes]
    ]
    | None = None,
    api_sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[bool, int]:
    """Embed a single chunk file into a Parquet file.

    Returns `(was_processed, chunk_count)`. If `output_file` already exists and
    `overwrite` is False, returns `(False, 0)` without reading the input.
    """
    if not overwrite and output_file.exists() and output_file.stat().st_size > 0:
        LOGGER.info("Skipping existing output: %s", output_file)
        return False, 0

    chunks = read_chunks(input_file)
    texts = prepare_document_texts(chunks, preset, max_chars=max_chars)
    recorded_model = f"dummy:{preset.key}" if mode == "dummy" else preset.model_id

    if mode == "dummy":
        vectors = embed_dummy(texts, dim=dim, model_name=recorded_model)
    elif mode == "local":
        embedder = local_embedder or LocalEmbedder(
            preset, batch_size=batch_size, truncate_dim=dim
        )
        vectors = embedder.embed(texts)
    elif mode == "api":
        vectors = embed_api(
            texts,
            preset=preset,
            dim=dim,
            api_url=api_url,
            api_key=api_key,
            batch_size=batch_size,
            max_batch_chars=api_max_batch_chars,
            request_fn=api_request_fn,
            sleep_fn=api_sleep_fn,
        )
    else:
        raise ValueError(f"Unsupported embedding backend mode: {mode!r}")

    write_embeddings_parquet(
        output_file,
        chunks,
        vectors,
        model_name=recorded_model,
        dim=dim,
        dtype=dtype,
    )
    LOGGER.info(
        "Wrote %d embeddings (dim=%d, dtype=%s) -> %s",
        len(chunks),
        dim,
        dtype,
        output_file,
    )
    return True, len(chunks)


def run_filesystem(
    *,
    input_path: Path,
    output_path: Path,
    mode: str,
    preset: ModelPreset,
    dim: int,
    dtype: str = "float16",
    max_chars: int = 16000,
    batch_size: int = 32,
    device: str | None = None,
    overwrite: bool = False,
    api_url: str | None = None,
    api_key: str | None = None,
    api_max_batch_chars: int = 120_000,
    api_request_fn: Callable[
        [urllib.request.Request, float], tuple[int, dict[str, str], bytes]
    ]
    | None = None,
    api_sleep_fn: Callable[[float], None] = time.sleep,
) -> WorkerStats:
    """Process one chunk file or a directory of chunk files into Parquet outputs."""
    input_files = discover_input_files(input_path)
    single_file_to_file = input_path.is_file() and output_path.suffix.lower() == ".parquet"

    if not single_file_to_file:
        output_path.mkdir(parents=True, exist_ok=True)

    local_embedder: LocalEmbedder | None = None
    files_processed = 0
    files_skipped = 0
    chunks_embedded = 0
    outputs: list[str] = []

    for src in input_files:
        if single_file_to_file:
            dst = output_path
        else:
            rel_parent = (
                src.relative_to(input_path).parent if input_path.is_dir() else Path(".")
            )
            dst = output_path / rel_parent / f"{_strip_chunk_suffix(src.name)}.parquet"

        if not overwrite and dst.exists() and dst.stat().st_size > 0:
            files_skipped += 1
            outputs.append(str(dst))
            LOGGER.info("Skipping existing output: %s", dst)
            continue

        if mode == "local" and local_embedder is None:
            local_embedder = LocalEmbedder(
                preset,
                device=device,
                batch_size=batch_size,
                truncate_dim=dim,
            )

        processed, count = embed_file(
            src,
            dst,
            mode=mode,
            preset=preset,
            dim=dim,
            dtype=dtype,
            max_chars=max_chars,
            batch_size=batch_size,
            overwrite=overwrite,
            local_embedder=local_embedder,
            api_url=api_url,
            api_key=api_key,
            api_max_batch_chars=api_max_batch_chars,
            api_request_fn=api_request_fn,
            api_sleep_fn=api_sleep_fn,
        )
        if processed:
            files_processed += 1
            chunks_embedded += count
        else:
            files_skipped += 1
        outputs.append(str(dst))

    return WorkerStats(
        files_processed=files_processed,
        files_skipped=files_skipped,
        chunks_embedded=chunks_embedded,
        output_paths=tuple(outputs),
    )


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """Split `s3://bucket/key` into `(bucket, key)`."""
    if not uri.startswith("s3://"):
        raise ValueError(f"Expected s3:// URI, got {uri!r}")
    rest = uri[5:]
    bucket, sep, key = rest.partition("/")
    if not bucket or not sep or not key:
        raise ValueError(f"Invalid S3 URI (need bucket and key): {uri!r}")
    return bucket, key


def _s3_object_exists(s3_client: Any, bucket: str, key: str) -> bool:
    try:
        resp = s3_client.head_object(Bucket=bucket, Key=key)
        return int(resp.get("ContentLength", 0)) > 0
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


def run_s3_shard(
    *,
    bucket: str,
    manifest_key: str,
    array_index: int,
    embed_backend: str,
    preset: ModelPreset,
    dim: int,
    dtype: str = "float16",
    max_chars: int = 16000,
    batch_size: int = 32,
    device: str | None = None,
    overwrite: bool = False,
    api_url: str | None = None,
    api_key: str | None = None,
    s3_client: Any | None = None,
) -> WorkerStats:
    """Execute one shard of an AWS Batch array job from an S3 JSONL manifest."""
    if s3_client is None:
        import boto3

        s3_client = boto3.client("s3")

    manifest_obj = s3_client.get_object(Bucket=bucket, Key=manifest_key)
    manifest_text = manifest_obj["Body"].read().decode("utf-8")
    shards = [json.loads(line) for line in manifest_text.splitlines() if line.strip()]
    if array_index < 0 or array_index >= len(shards):
        raise IndexError(
            f"array_index={array_index} out of range for manifest with {len(shards)} shards"
        )

    shard = shards[array_index]
    input_key = shard["input_key"]
    output_key = shard["output_key"]
    output_uri = f"s3://{bucket}/{output_key}"

    if not overwrite and _s3_object_exists(s3_client, bucket, output_key):
        LOGGER.info(
            "Shard %d already present at %s; skipping (idempotent resume).",
            array_index,
            output_uri,
        )
        return WorkerStats(
            files_processed=0,
            files_skipped=1,
            chunks_embedded=0,
            output_paths=(output_uri,),
        )

    with tempfile.TemporaryDirectory(prefix=f"embed-shard-{array_index}-") as tmpdir:
        tmp = Path(tmpdir)
        local_input = tmp / Path(input_key).name
        local_output = tmp / Path(output_key).name

        LOGGER.info("Downloading s3://%s/%s -> %s", bucket, input_key, local_input)
        s3_client.download_file(bucket, input_key, str(local_input))

        local_embedder = (
            LocalEmbedder(preset, device=device, batch_size=batch_size, truncate_dim=dim)
            if embed_backend == "local"
            else None
        )
        _, count = embed_file(
            local_input,
            local_output,
            mode=embed_backend,
            preset=preset,
            dim=dim,
            dtype=dtype,
            max_chars=max_chars,
            batch_size=batch_size,
            overwrite=True,
            local_embedder=local_embedder,
            api_url=api_url,
            api_key=api_key,
        )

        LOGGER.info("Uploading %s -> %s", local_output, output_uri)
        s3_client.upload_file(str(local_output), bucket, output_key)

    return WorkerStats(
        files_processed=1,
        files_skipped=0,
        chunks_embedded=count,
        output_paths=(output_uri,),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _install_signal_handlers() -> None:
    def _handle_term(signum: int, _frame: Any) -> None:
        LOGGER.warning("Received signal %d (Spot reclamation or stop); exiting.", signum)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_term)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m embed.worker",
        description="Embed parsed legal chunks into compact Parquet vector files.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print available model presets and exit.",
    )
    parser.add_argument(
        "--mode",
        choices=("local", "api", "s3", "dummy"),
        default=os.environ.get("EMBED_MODE", "local"),
        help="Execution mode (default: local or $EMBED_MODE).",
    )
    parser.add_argument(
        "--embed-backend",
        choices=("local", "api", "dummy"),
        default=os.environ.get("EMBED_BACKEND", "local"),
        help="Embedding backend used inside --mode s3 (default: local).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("EMBED_MODEL", DEFAULT_PRESET),
        help=f"Model preset key or HF/API model ID (default: {DEFAULT_PRESET}).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Input chunk file (.jsonl, .jsonl.gz, .parquet) or directory (local/api/dummy modes).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output Parquet file or directory (local/api/dummy modes).",
    )
    parser.add_argument(
        "--manifest",
        default=os.environ.get("S3_MANIFEST_URI"),
        help="S3 manifest URI (s3://bucket/key) for --mode s3.",
    )
    parser.add_argument(
        "--s3-bucket",
        default=os.environ.get("S3_BUCKET"),
        help="S3 bucket (used with --s3-manifest-key / $S3_MANIFEST_KEY when --manifest is unset).",
    )
    parser.add_argument(
        "--s3-manifest-key",
        default=os.environ.get("S3_MANIFEST_KEY"),
        help="S3 key of manifest.jsonl for --mode s3.",
    )
    parser.add_argument(
        "--array-index",
        type=int,
        default=None,
        help="Shard index override for --mode s3 (defaults to $AWS_BATCH_JOB_ARRAY_INDEX or 0).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("EMBED_BATCH_SIZE", "32")),
        help="Batch size for model inference or API calls (default: 32).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=int(os.environ.get("EMBED_MAX_CHARS", "16000")),
        help="Clip chunk text to at most N characters before formatting (0 = unlimited, default: 16000).",
    )
    parser.add_argument(
        "--truncate-dim",
        type=int,
        default=(
            int(os.environ["EMBED_TRUNCATE_DIM"])
            if os.environ.get("EMBED_TRUNCATE_DIM")
            else None
        ),
        help="Optional Matryoshka output dimension.",
    )
    parser.add_argument(
        "--dtype",
        choices=("float16", "float32"),
        default=os.environ.get("EMBED_DTYPE", "float16"),
        help="Output Parquet vector element dtype (default: float16).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="PyTorch device override for --mode local (cuda, mps, cpu).",
    )
    parser.add_argument(
        "--api-url",
        default=os.environ.get("EMBED_API_URL"),
        help="Override API URL for --mode api (default: Voyage AI or OpenAI URL).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key for --mode api (defaults to $VOYAGE_API_KEY or $OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute outputs even if target Parquet already exists.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.list_models:
        for p in list_presets():
            dims = "/".join(str(d) for d in p.matryoshka_dims)
            print(
                f"{p.key:15s}  {p.model_id:38s}  {p.backend:5s}  "
                f"{p.params:5s}  dim={dims}  ({p.licence})"
            )
        return 0

    _install_signal_handlers()

    preset = get_preset(args.model)
    dim = validate_truncate_dim(preset, args.truncate_dim)

    if args.mode == "s3":
        if args.manifest:
            bucket, manifest_key = parse_s3_uri(args.manifest)
        elif args.s3_bucket and args.s3_manifest_key:
            bucket, manifest_key = args.s3_bucket, args.s3_manifest_key
        else:
            parser.error(
                "--mode s3 requires --manifest s3://bucket/key or "
                "--s3-bucket + --s3-manifest-key (or S3_BUCKET + S3_MANIFEST_KEY env vars)"
            )
        array_index = (
            args.array_index
            if args.array_index is not None
            else int(os.environ.get("AWS_BATCH_JOB_ARRAY_INDEX", "0"))
        )
        stats = run_s3_shard(
            bucket=bucket,
            manifest_key=manifest_key,
            array_index=array_index,
            embed_backend=args.embed_backend,
            preset=preset,
            dim=dim,
            dtype=args.dtype,
            max_chars=args.max_chars,
            batch_size=args.batch_size,
            device=args.device,
            overwrite=args.overwrite,
            api_url=args.api_url,
            api_key=args.api_key,
        )
    else:
        if args.input is None or args.output is None:
            parser.error(f"--mode {args.mode} requires --input and --output")
        stats = run_filesystem(
            input_path=args.input,
            output_path=args.output,
            mode=args.mode,
            preset=preset,
            dim=dim,
            dtype=args.dtype,
            max_chars=args.max_chars,
            batch_size=args.batch_size,
            device=args.device,
            overwrite=args.overwrite,
            api_url=args.api_url,
            api_key=args.api_key,
        )

    LOGGER.info(
        "Done: processed=%d skipped=%d chunks=%d",
        stats.files_processed,
        stats.files_skipped,
        stats.chunks_embedded,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
