"""Canonical chunk schema and JSONL / Parquet serialization for dutch-law-data."""

from __future__ import annotations

import gzip
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

CHUNK_FIELDS: tuple[str, ...] = (
    "chunk_id",
    "doc_id",
    "source",
    "doc_type",
    "status",
    "withdrawn_at",
    "date",
    "title",
    "section_type",
    "section_title",
    "text",
    "raw_text",
    "language",
    "court",
    "court_level",
    "ecli",
    "celex",
    "bwb_id",
    "article_number",
    "lid_number",
    "jurisdiction",
    "citations",
)


@dataclass(slots=True)
class Chunk:
    """Canonical searchable/embeddable unit shared across parsers, search, and embeddings."""

    chunk_id: str
    doc_id: str
    source: str
    doc_type: str
    status: str = "active"
    withdrawn_at: str = ""
    date: str = ""
    title: str = ""
    section_type: str = ""
    section_title: str = ""
    text: str = ""
    raw_text: str = ""
    language: str = ""
    court: str = ""
    court_level: str = ""
    ecli: str = ""
    celex: str = ""
    bwb_id: str = ""
    article_number: str = ""
    lid_number: int = 0
    jurisdiction: str = ""
    citations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source": self.source,
            "doc_type": self.doc_type,
            "status": self.status,
            "withdrawn_at": self.withdrawn_at,
            "date": self.date,
            "title": self.title,
            "section_type": self.section_type,
            "section_title": self.section_title,
            "text": self.text,
            "raw_text": self.raw_text,
            "language": self.language,
            "court": self.court,
            "court_level": self.court_level,
            "ecli": self.ecli,
            "celex": self.celex,
            "bwb_id": self.bwb_id,
            "article_number": self.article_number,
            "lid_number": int(self.lid_number or 0),
            "jurisdiction": self.jurisdiction,
            "citations": list(self.citations),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        raw_citations = data.get("citations")
        if raw_citations is None:
            citations: list[str] = []
        elif isinstance(raw_citations, str):
            try:
                parsed = json.loads(raw_citations)
                citations = [str(c) for c in parsed] if isinstance(parsed, list) else [raw_citations]
            except json.JSONDecodeError:
                citations = [c.strip() for c in raw_citations.split(",") if c.strip()]
        else:
            citations = [str(c) for c in raw_citations if c]

        return cls(
            chunk_id=str(data.get("chunk_id") or ""),
            doc_id=str(data.get("doc_id") or ""),
            source=str(data.get("source") or ""),
            doc_type=str(data.get("doc_type") or ""),
            status=str(data.get("status") or "active"),
            withdrawn_at=str(data.get("withdrawn_at") or ""),
            date=str(data.get("date") or ""),
            title=str(data.get("title") or ""),
            section_type=str(data.get("section_type") or ""),
            section_title=str(data.get("section_title") or ""),
            text=str(data.get("text") or ""),
            raw_text=str(data.get("raw_text") or ""),
            language=str(data.get("language") or ""),
            court=str(data.get("court") or ""),
            court_level=str(data.get("court_level") or ""),
            ecli=str(data.get("ecli") or ""),
            celex=str(data.get("celex") or ""),
            bwb_id=str(data.get("bwb_id") or ""),
            article_number=str(data.get("article_number") or ""),
            lid_number=int(data.get("lid_number") or 0),
            jurisdiction=str(data.get("jurisdiction") or ""),
            citations=citations,
        )


def _is_parquet_path(path: Path) -> bool:
    return path.suffix.lower() in {".parquet", ".pq"}


def _arrow_schema():
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("chunk_id", pa.string()),
            pa.field("doc_id", pa.string()),
            pa.field("source", pa.string()),
            pa.field("doc_type", pa.string()),
            pa.field("status", pa.string()),
            pa.field("withdrawn_at", pa.string()),
            pa.field("date", pa.string()),
            pa.field("title", pa.string()),
            pa.field("section_type", pa.string()),
            pa.field("section_title", pa.string()),
            pa.field("text", pa.string()),
            pa.field("raw_text", pa.string()),
            pa.field("language", pa.string()),
            pa.field("court", pa.string()),
            pa.field("court_level", pa.string()),
            pa.field("ecli", pa.string()),
            pa.field("celex", pa.string()),
            pa.field("bwb_id", pa.string()),
            pa.field("article_number", pa.string()),
            pa.field("lid_number", pa.int32()),
            pa.field("jurisdiction", pa.string()),
            pa.field("citations", pa.list_(pa.string())),
        ]
    )


def _tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")


def write_jsonl(chunks: Iterable[Chunk], path: str | Path) -> int:
    """Write chunks to a JSONL (or .jsonl.gz) file atomically."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(out_path)
    count = 0
    try:
        opener = gzip.open if out_path.suffix.lower() == ".gz" else open
        with opener(tmp, "wt", encoding="utf-8") as fh:
            for chunk in chunks:
                fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False, separators=(",", ":")))
                fh.write("\n")
                count += 1
        os.replace(tmp, out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return count


def iter_jsonl(path: str | Path) -> Iterator[Chunk]:
    """Stream chunks from a JSONL (or .jsonl.gz) file."""
    in_path = Path(path)
    opener = gzip.open if in_path.suffix.lower() == ".gz" else open
    with opener(in_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield Chunk.from_dict(json.loads(line))


def write_parquet(
    chunks: Iterable[Chunk],
    path: str | Path,
    *,
    batch_size: int = 10_000,
    compression: str = "zstd",
) -> int:
    """Write chunks to a Parquet file in streaming row groups (requires pyarrow)."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Writing Parquet requires pyarrow. Install it with `pip install 'dutch-law-data[parquet]'` "
            "or write to a .jsonl output path instead."
        ) from exc

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(out_path)
    schema = _arrow_schema()
    count = 0
    cols: dict[str, list[Any]] = {name: [] for name in CHUNK_FIELDS}

    def _flush(writer: pq.ParquetWriter) -> None:
        if not cols["chunk_id"]:
            return
        table = pa.Table.from_pydict(cols, schema=schema)
        writer.write_table(table)
        for values in cols.values():
            values.clear()

    try:
        with pq.ParquetWriter(tmp, schema=schema, compression=compression) as writer:
            for chunk in chunks:
                row = chunk.to_dict()
                for name in CHUNK_FIELDS:
                    cols[name].append(row[name])
                count += 1
                if len(cols["chunk_id"]) >= batch_size:
                    _flush(writer)
            _flush(writer)
        os.replace(tmp, out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return count


def iter_parquet(path: str | Path, *, batch_size: int = 10_000) -> Iterator[Chunk]:
    """Stream chunks from a Parquet file (requires pyarrow)."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Reading Parquet requires pyarrow. Install it with `pip install 'dutch-law-data[parquet]'`."
        ) from exc

    pf = pq.ParquetFile(Path(path))
    for batch in pf.iter_batches(batch_size=batch_size):
        rows = batch.to_pylist()
        for row in rows:
            yield Chunk.from_dict(row)


def write_chunks(chunks: Iterable[Chunk], path: str | Path, **kwargs: Any) -> int:
    """Write chunks to JSONL or Parquet based on file extension."""
    out_path = Path(path)
    if _is_parquet_path(out_path):
        return write_parquet(chunks, out_path, **kwargs)
    return write_jsonl(chunks, out_path)


def read_chunks(path: str | Path) -> Iterator[Chunk]:
    """Stream chunks from JSONL or Parquet based on file extension."""
    in_path = Path(path)
    if _is_parquet_path(in_path):
        return iter_parquet(in_path)
    return iter_jsonl(in_path)
