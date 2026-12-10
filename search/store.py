"""Local SQLite FTS5 + exact lookup + optional memory-mapped USearch vector store.

Works 100% out of the box with Python's standard library alone (zero GPUs,
zero API keys, zero embeddings). When Parquet embeddings are loaded via
`add_vectors()`, enables memory-mapped USearch HNSW + Reciprocal Rank Fusion
(RRF) hybrid search.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable, Sequence

from parse.citations import BWB_TO_BW_BOOK, parse_citation, resolve_code_to_bwb
from parse.schema import Chunk, read_chunks

from .embed_client import EmbedClient, Reranker

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chunks (
    rowid          INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id       TEXT UNIQUE NOT NULL,
    doc_id         TEXT NOT NULL,
    source         TEXT NOT NULL,
    doc_type       TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'active',
    withdrawn_at   TEXT NOT NULL DEFAULT '',
    date           TEXT NOT NULL DEFAULT '',
    title          TEXT NOT NULL DEFAULT '',
    section_type   TEXT NOT NULL DEFAULT '',
    section_title  TEXT NOT NULL DEFAULT '',
    text           TEXT NOT NULL,
    raw_text       TEXT NOT NULL,
    language       TEXT NOT NULL DEFAULT '',
    court          TEXT NOT NULL DEFAULT '',
    court_level    TEXT NOT NULL DEFAULT '',
    ecli           TEXT NOT NULL DEFAULT '',
    celex          TEXT NOT NULL DEFAULT '',
    bwb_id         TEXT NOT NULL DEFAULT '',
    article_number TEXT NOT NULL DEFAULT '',
    lid_number     INTEGER NOT NULL DEFAULT 0,
    jurisdiction   TEXT NOT NULL DEFAULT '',
    citations_json TEXT NOT NULL DEFAULT '[]',
    citations_text TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_type ON chunks(doc_type);
CREATE INDEX IF NOT EXISTS idx_chunks_status ON chunks(status);
CREATE INDEX IF NOT EXISTS idx_chunks_bwb_art ON chunks(bwb_id, article_number);
CREATE INDEX IF NOT EXISTS idx_chunks_ecli ON chunks(ecli);
CREATE INDEX IF NOT EXISTS idx_chunks_celex ON chunks(celex);
CREATE INDEX IF NOT EXISTS idx_chunks_date ON chunks(date);
CREATE INDEX IF NOT EXISTS idx_chunks_court ON chunks(court);

CREATE TABLE IF NOT EXISTS chunk_citations (
    citation    TEXT NOT NULL,
    chunk_rowid INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunk_citations_cit ON chunk_citations(citation);
CREATE INDEX IF NOT EXISTS idx_chunk_citations_rowid ON chunk_citations(chunk_rowid);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title,
    section_title,
    text,
    ecli,
    celex,
    bwb_id,
    article_number,
    court,
    citations_text,
    content='chunks',
    content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(
        rowid, title, section_title, text, ecli, celex, bwb_id, article_number, court, citations_text
    ) VALUES (
        new.rowid, new.title, new.section_title, new.text, new.ecli, new.celex,
        new.bwb_id, new.article_number, new.court, new.citations_text
    );
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(
        chunks_fts, rowid, title, section_title, text, ecli, celex, bwb_id, article_number, court, citations_text
    ) VALUES (
        'delete', old.rowid, old.title, old.section_title, old.text, old.ecli, old.celex,
        old.bwb_id, old.article_number, old.court, old.citations_text
    );
    DELETE FROM chunk_citations WHERE chunk_rowid = old.rowid;
END;

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_FTS_TOKEN_RE = re.compile(r"[^\s\"'(),;!?]+")


def _build_fts_queries(query: str) -> tuple[str, str | None]:
    """Build safe FTS5 (and_query, optional_or_query) strings from arbitrary legal text."""
    tokens = [t.strip(".*+-^~") for t in _FTS_TOKEN_RE.findall(query)]
    tokens = [t for t in tokens if t]
    if not tokens:
        return "", None
    quoted = ['"' + t.replace('"', '""') + '"' for t in tokens]
    and_q = " ".join(quoted)
    or_q = " OR ".join(quoted) if len(quoted) >= 3 else None
    return and_q, or_q


def _row_to_dict(row: sqlite3.Row, *, include_text: bool = True) -> dict[str, Any]:
    citations = json.loads(row["citations_json"]) if row["citations_json"] else []
    out: dict[str, Any] = {
        "chunk_id": row["chunk_id"],
        "doc_id": row["doc_id"],
        "source": row["source"],
        "doc_type": row["doc_type"],
        "status": row["status"],
        "withdrawn_at": row["withdrawn_at"],
        "date": row["date"],
        "title": row["title"],
        "section_type": row["section_type"],
        "section_title": row["section_title"],
        "language": row["language"],
        "court": row["court"],
        "court_level": row["court_level"],
        "ecli": row["ecli"],
        "celex": row["celex"],
        "bwb_id": row["bwb_id"],
        "article_number": row["article_number"],
        "lid_number": row["lid_number"],
        "jurisdiction": row["jurisdiction"],
        "citations": citations,
    }
    if include_text:
        out["text"] = row["text"]
        out["raw_text"] = row["raw_text"]
    return out


class LegalSearchStore:
    """SQLite FTS5 + exact lookup + optional memory-mapped USearch vector store."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        vector_path: str | Path | None = None,
        embedder: EmbedClient | None = None,
        reranker: Reranker | None = None,
        read_only: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only
        self.embedder = embedder
        self.reranker = reranker
        self._explicit_vector_path = Path(vector_path) if vector_path else None
        self._vector_index: Any = None
        self._vector_loaded = False
        self._lock = threading.RLock()

        if not read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.executescript(SCHEMA_SQL)
        else:
            self.conn = sqlite3.connect(
                f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False
            )
            self.conn.row_factory = sqlite3.Row

    def close(self) -> None:
        if self._vector_index is not None:
            self._vector_index = None
            self._vector_loaded = False
        self.conn.close()

    def __enter__(self) -> "LegalSearchStore":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @property
    def vector_path(self) -> Path:
        if self._explicit_vector_path is not None:
            return self._explicit_vector_path
        stored = self._get_meta("vector_path")
        if stored:
            p = Path(stored)
            if p.exists():
                return p
            rel = self.db_path.parent / p.name
            if rel.exists():
                return rel
        sibling = self.db_path.parent / "vectors.usearch"
        sidecar = self.db_path.with_suffix(".usearch")
        if sidecar.exists():
            return sidecar
        if sibling.exists():
            return sibling
        return sidecar

    def _get_meta(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def _set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_chunks(self, chunks: Iterable[Chunk], *, batch_size: int = 2000) -> int:
        """Insert or replace chunks into SQLite + FTS5 + citation table."""
        total = 0
        batch: list[Chunk] = []

        def flush() -> None:
            nonlocal total
            if not batch:
                return
            cur = self.conn.cursor()
            with self.conn:
                for ch in batch:
                    # Delete any existing row first so FTS5 and citation triggers stay clean.
                    cur.execute("DELETE FROM chunks WHERE chunk_id = ?", (ch.chunk_id,))
                    cites = list(dict.fromkeys(c for c in ch.citations if c))
                    cites_json = json.dumps(cites, ensure_ascii=False)
                    cites_text = " ".join(cites)
                    cur.execute(
                        """
                        INSERT INTO chunks (
                            chunk_id, doc_id, source, doc_type, status, withdrawn_at,
                            date, title, section_type, section_title, text, raw_text,
                            language, court, court_level, ecli, celex, bwb_id,
                            article_number, lid_number, jurisdiction,
                            citations_json, citations_text
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ch.chunk_id,
                            ch.doc_id,
                            ch.source,
                            ch.doc_type,
                            ch.status or "active",
                            ch.withdrawn_at or "",
                            ch.date or "",
                            ch.title or "",
                            ch.section_type or "",
                            ch.section_title or "",
                            ch.text or "",
                            ch.raw_text or "",
                            ch.language or "",
                            ch.court or "",
                            ch.court_level or "",
                            ch.ecli or "",
                            ch.celex or "",
                            ch.bwb_id or "",
                            ch.article_number or "",
                            int(ch.lid_number or 0),
                            ch.jurisdiction or "",
                            cites_json,
                            cites_text,
                        ),
                    )
                    rowid = cur.lastrowid
                    if cites and rowid is not None:
                        cur.executemany(
                            "INSERT INTO chunk_citations(citation, chunk_rowid) VALUES (?, ?)",
                            [(c, rowid) for c in cites],
                        )
                    total += 1
            batch.clear()

        for chunk in chunks:
            batch.append(chunk)
            if len(batch) >= batch_size:
                flush()
        flush()
        return total

    def index_file(self, path: str | Path, *, batch_size: int = 2000) -> int:
        """Index a JSONL or Parquet chunk file into the store."""
        return self.index_chunks(read_chunks(path), batch_size=batch_size)

    def add_vectors(
        self,
        parquet_paths: Sequence[str | Path],
        *,
        vector_path: str | Path | None = None,
        metric: str = "cos",
        dtype: str = "f16",
        model_name: str = "",
        batch_size: int = 10_000,
    ) -> int:
        """Load embeddings from Parquet files (`chunk_id`, `embedding`) into a USearch index."""
        try:
            import numpy as np
            import pyarrow.parquet as pq
            from usearch.index import Index
        except ImportError as exc:
            raise ImportError(
                "Adding vectors requires pyarrow, numpy, and usearch. "
                "Install them with `pip install 'dutch-law-data[search]'`."
            ) from exc

        target_path = Path(vector_path) if vector_path else self.vector_path
        target_path.parent.mkdir(parents=True, exist_ok=True)

        # Build chunk_id -> rowid lookup once in memory for fast vector ingestion.
        id_to_rowid = {
            str(cid): int(rid)
            for cid, rid in self.conn.execute("SELECT chunk_id, rowid FROM chunks")
        }

        index: Any = None
        ndim = 0
        added = 0

        for p_raw in parquet_paths:
            p = Path(p_raw)
            files = sorted(p.rglob("*.parquet")) if p.is_dir() else [p]
            for pq_file in files:
                pf = pq.ParquetFile(pq_file)
                for batch in pf.iter_batches(
                    batch_size=batch_size, columns=["chunk_id", "embedding"]
                ):
                    cids = batch.column("chunk_id").to_pylist()
                    embs = batch.column("embedding").to_pylist()
                    keys: list[int] = []
                    vecs: list[Any] = []
                    for cid, emb in zip(cids, embs):
                        if cid is None or emb is None:
                            continue
                        rid = id_to_rowid.get(str(cid))
                        if rid is None:
                            continue
                        if index is None:
                            ndim = len(emb)
                            index = Index(ndim=ndim, metric=metric, dtype=dtype)
                        keys.append(rid)
                        vecs.append(emb)
                    if keys:
                        key_arr = np.asarray(keys, dtype=np.uint64)
                        vec_arr = np.asarray(vecs, dtype=np.float32)
                        index.add(key_arr, vec_arr)
                        added += len(keys)

        if index is None:
            return 0

        index.save(str(target_path))
        self._explicit_vector_path = target_path
        self._vector_index = None
        self._vector_loaded = False

        with self.conn:
            self._set_meta("vector_path", str(target_path))
            self._set_meta("vector_ndim", str(ndim))
            self._set_meta("vector_metric", metric)
            self._set_meta("vector_dtype", dtype)
            self._set_meta("vector_count", str(added))
            if model_name:
                self._set_meta("vector_model", model_name)

        return added

    def _load_vector_index(self) -> Any:
        with self._lock:
            if self._vector_loaded:
                return self._vector_index
            self._vector_loaded = True
            vpath = self.vector_path
            if not vpath.exists():
                self._vector_index = None
                return None
            try:
                from usearch.index import Index
            except ImportError:
                self._vector_index = None
                return None
            self._vector_index = Index.restore(str(vpath), view=True)
            return self._vector_index

    def has_vectors(self) -> bool:
        return self._load_vector_index() is not None

    # ------------------------------------------------------------------
    # Search (FTS5, Vector, Hybrid RRF)
    # ------------------------------------------------------------------

    def _filter_sql(
        self,
        *,
        alias: str = "c",
        source: str | None = None,
        doc_type: str | None = None,
        bwb_id: str | None = None,
        court: str | None = None,
        jurisdiction: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        include_withdrawn: bool = False,
    ) -> tuple[list[str], list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if not include_withdrawn:
            clauses.append(f"{alias}.status != 'withdrawn'")
        if source:
            clauses.append(f"{alias}.source = ?")
            params.append(source.strip().lower())
        if doc_type:
            clauses.append(f"{alias}.doc_type = ?")
            params.append(doc_type.strip().lower())
        if bwb_id:
            resolved_bwb, _ = resolve_code_to_bwb(bwb_id)
            clauses.append(f"{alias}.bwb_id = ?")
            params.append(resolved_bwb or bwb_id.strip().upper())
        if court:
            clauses.append(f"LOWER({alias}.court) LIKE ?")
            params.append(f"%{court.strip().lower()}%")
        if jurisdiction:
            clauses.append(f"LOWER({alias}.jurisdiction) = ?")
            params.append(jurisdiction.strip().lower())
        if date_from:
            clauses.append(f"{alias}.date >= ?")
            params.append(date_from.strip())
        if date_to:
            clauses.append(f"{alias}.date <= ?")
            params.append(date_to.strip())
        return clauses, params

    def _fts_search(
        self,
        query: str,
        *,
        limit: int,
        filters: dict[str, Any],
    ) -> list[tuple[int, float, sqlite3.Row]]:
        and_q, or_q = _build_fts_queries(query)
        if not and_q:
            return []

        clauses, params = self._filter_sql(alias="c", **filters)
        where_extra = (" AND " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT c.rowid AS _rid, c.*,
                   bm25(chunks_fts, 2.0, 1.5, 1.0, 3.0, 3.0, 2.0, 2.0, 1.0, 1.5) AS _bm25
            FROM chunks_fts
            JOIN chunks c ON c.rowid = chunks_fts.rowid
            WHERE chunks_fts MATCH ?{where_extra}
            ORDER BY _bm25 ASC
            LIMIT ?
        """

        results: list[tuple[int, float, sqlite3.Row]] = []
        seen: set[int] = set()

        for row in self.conn.execute(sql, [and_q, *params, limit]):
            rid = int(row["_rid"])
            seen.add(rid)
            results.append((rid, float(-row["_bm25"]), row))

        if len(results) < limit and or_q:
            for row in self.conn.execute(sql, [or_q, *params, limit * 2]):
                rid = int(row["_rid"])
                if rid in seen:
                    continue
                seen.add(rid)
                results.append((rid, float(-row["_bm25"]) * 0.5, row))
                if len(results) >= limit:
                    break

        return results

    def _vector_search(
        self,
        query_vector: Sequence[float],
        *,
        limit: int,
        filters: dict[str, Any],
    ) -> list[tuple[int, float, sqlite3.Row]]:
        vindex = self._load_vector_index()
        if vindex is None:
            return []
        import numpy as np

        vec = np.asarray(query_vector, dtype=np.float32)
        k_fetch = max(limit * 5, 50)
        matches = vindex.search(vec, count=k_fetch)
        if len(matches) == 0:
            return []

        ordered_pairs: list[tuple[int, float]] = [
            (int(k), float(d)) for k, d in zip(matches.keys, matches.distances)
        ]
        rowids = [rid for rid, _ in ordered_pairs]
        placeholders = ",".join("?" for _ in rowids)
        clauses, params = self._filter_sql(alias="c", **filters)
        where_extra = (" AND " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT c.rowid AS _rid, c.* FROM chunks c WHERE c.rowid IN ({placeholders}){where_extra}"
        rows_by_id = {
            int(r["_rid"]): r for r in self.conn.execute(sql, [*rowids, *params])
        }

        out: list[tuple[int, float, sqlite3.Row]] = []
        for rid, dist in ordered_pairs:
            row = rows_by_id.get(rid)
            if row is None:
                continue
            # Convert cosine distance to similarity-like score.
            out.append((rid, float(1.0 - dist), row))
            if len(out) >= limit:
                break
        return out

    def search(
        self,
        query: str,
        *,
        source: str | None = None,
        doc_type: str | None = None,
        bwb_id: str | None = None,
        court: str | None = None,
        jurisdiction: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        include_withdrawn: bool = False,
        limit: int = 10,
        mode: str = "auto",
        query_vector: Sequence[float] | None = None,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """Search the corpus using FTS5 BM25, USearch vectors, or RRF hybrid fusion."""
        limit = max(1, min(int(limit), 100))
        req_mode = (mode or "auto").strip().lower()
        filters = {
            "source": source,
            "doc_type": doc_type,
            "bwb_id": bwb_id,
            "court": court,
            "jurisdiction": jurisdiction,
            "date_from": date_from,
            "date_to": date_to,
            "include_withdrawn": include_withdrawn,
        }

        can_vector = self.has_vectors() and (query_vector is not None or self.embedder is not None)
        if req_mode == "auto":
            effective_mode = "hybrid" if can_vector else "fts"
        elif req_mode in {"fts", "bm25"}:
            effective_mode = "fts"
        elif req_mode in {"vector", "hybrid"}:
            if not can_vector:
                raise RuntimeError(
                    f"Search mode '{req_mode}' requires both a loaded USearch index and a query embedder (or query_vector)."
                )
            effective_mode = req_mode
        else:
            raise ValueError(f"Unknown search mode: {mode!r}. Use auto, fts, vector, or hybrid.")

        candidate_k = max(limit * 3, 30) if (effective_mode == "hybrid" or self.reranker) else limit
        qvec = query_vector
        if effective_mode in {"vector", "hybrid"} and qvec is None:
            assert self.embedder is not None
            qvec = self.embedder.embed_query(query)

        with self._lock:
            if effective_mode == "fts":
                fts_hits = self._fts_search(query, limit=candidate_k, filters=filters)
                results = []
                for rank, (_, score, row) in enumerate(fts_hits, start=1):
                    item = _row_to_dict(row)
                    item["score"] = round(score, 6)
                    item["fts_rank"] = rank
                    item["search_mode"] = "fts"
                    results.append(item)
            elif effective_mode == "vector":
                assert qvec is not None
                vec_hits = self._vector_search(qvec, limit=candidate_k, filters=filters)
                results = []
                for rank, (_, score, row) in enumerate(vec_hits, start=1):
                    item = _row_to_dict(row)
                    item["score"] = round(score, 6)
                    item["vector_rank"] = rank
                    item["search_mode"] = "vector"
                    results.append(item)
            else:
                assert qvec is not None
                fts_hits = self._fts_search(query, limit=candidate_k, filters=filters)
                vec_hits = self._vector_search(qvec, limit=candidate_k, filters=filters)

                rrf_scores: dict[int, float] = {}
                rows_map: dict[int, sqlite3.Row] = {}
                fts_ranks: dict[int, int] = {}
                vec_ranks: dict[int, int] = {}

                for rank, (rid, _, row) in enumerate(fts_hits, start=1):
                    rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (rrf_k + rank)
                    rows_map[rid] = row
                    fts_ranks[rid] = rank

                for rank, (rid, _, row) in enumerate(vec_hits, start=1):
                    rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (rrf_k + rank)
                    rows_map[rid] = row
                    vec_ranks[rid] = rank

                ranked_rids = sorted(rrf_scores.keys(), key=lambda r: rrf_scores[r], reverse=True)
                results = []
                for rid in ranked_rids[:candidate_k]:
                    item = _row_to_dict(rows_map[rid])
                    item["score"] = round(rrf_scores[rid], 6)
                    if rid in fts_ranks:
                        item["fts_rank"] = fts_ranks[rid]
                    if rid in vec_ranks:
                        item["vector_rank"] = vec_ranks[rid]
                    item["search_mode"] = "hybrid"
                    results.append(item)

        if self.reranker is not None and results:
            return self.reranker.rerank(query, results, top_k=limit)
        return results[:limit]

    # ------------------------------------------------------------------
    # Exact lookups & citation resolution
    # ------------------------------------------------------------------

    def get_article(
        self,
        bwb_id: str,
        article_number: str,
        lid_number: int | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch exact legislation article chunks by BWB ID (or Dutch code shorthand) and article number."""
        resolved_bwb, clean_art = resolve_code_to_bwb(bwb_id, article_number)
        target_bwb = resolved_bwb or bwb_id.strip().upper()
        candidates = [clean_art]
        # Also try book-prefixed form if a BW book was given without prefix or vice versa.
        book = BWB_TO_BW_BOOK.get(target_bwb)
        if book:
            if ":" in clean_art:
                candidates.append(clean_art.split(":", 1)[1])
            else:
                candidates.append(f"{book}:{clean_art}")

        placeholders = ",".join("?" for _ in candidates)
        with self._lock:
            rows = self.conn.execute(
                f"""
                SELECT * FROM chunks
                WHERE bwb_id = ? AND article_number IN ({placeholders})
                ORDER BY lid_number ASC, chunk_id ASC
                """,
                [target_bwb, *candidates],
            ).fetchall()

        if lid_number is not None and rows:
            exact_lid = [r for r in rows if int(r["lid_number"]) == int(lid_number)]
            if exact_lid:
                rows = exact_lid

        return [_row_to_dict(r) for r in rows]

    def get_case(self, doc_id: str) -> dict[str, Any] | None:
        """Fetch a full case or commentary document by ECLI, CELEX, or GDPRhub page ID."""
        key = doc_id.strip()
        if not key:
            return None

        upper = key.upper()
        gdpr_key = f"gdprhub:{key}" if key.isdigit() else key

        with self._lock:
            rows = self.conn.execute(
                """
                SELECT * FROM chunks
                WHERE doc_id = ?
                   OR UPPER(doc_id) = ?
                   OR UPPER(ecli) = ?
                   OR UPPER(celex) = ?
                   OR doc_id = ?
                ORDER BY
                    CASE WHEN section_type = 'summary' THEN 0 ELSE 1 END,
                    rowid ASC
                """,
                (key, upper, upper, upper, gdpr_key),
            ).fetchall()

        if not rows:
            return None

        first = rows[0]
        all_citations: set[str] = set()
        chunk_list: list[dict[str, Any]] = []
        for r in rows:
            d = _row_to_dict(r)
            all_citations.update(d["citations"])
            chunk_list.append(
                {
                    "chunk_id": d["chunk_id"],
                    "section_type": d["section_type"],
                    "section_title": d["section_title"],
                    "raw_text": d["raw_text"],
                    "text": d["text"],
                }
            )

        return {
            "doc_id": first["doc_id"],
            "source": first["source"],
            "doc_type": first["doc_type"],
            "status": first["status"],
            "withdrawn_at": first["withdrawn_at"],
            "date": first["date"],
            "title": first["title"],
            "language": first["language"],
            "court": first["court"],
            "court_level": first["court_level"],
            "ecli": first["ecli"],
            "celex": first["celex"],
            "jurisdiction": first["jurisdiction"],
            "citations": sorted(all_citations),
            "chunk_count": len(chunk_list),
            "chunks": chunk_list,
        }

    def resolve_citation(
        self,
        citation: str,
        *,
        include_withdrawn: bool = False,
        citing_limit: int = 20,
    ) -> dict[str, Any]:
        """Normalize a legal citation, resolve its target text if indexed, and list citing chunks."""
        with self._lock:
            return self._resolve_citation_locked(
                citation, include_withdrawn=include_withdrawn, citing_limit=citing_limit
            )

    def _resolve_citation_locked(
        self,
        citation: str,
        *,
        include_withdrawn: bool = False,
        citing_limit: int = 20,
    ) -> dict[str, Any]:
        parsed = parse_citation(citation)
        result: dict[str, Any] = {
            "raw": parsed.raw,
            "kind": parsed.kind,
            "normalized": parsed.normalized,
            "bwb_id": parsed.bwb_id,
            "code": parsed.code,
            "article_number": parsed.article_number,
            "lid_number": parsed.lid_number,
            "ecli": parsed.ecli,
            "celex": parsed.celex,
            "target_articles": [],
            "target_case": None,
            "citing_chunks": [],
        }

        if parsed.kind == "bwb_article" and parsed.bwb_id and parsed.article_number:
            result["target_articles"] = self.get_article(
                parsed.bwb_id, parsed.article_number, lid_number=parsed.lid_number
            )
        elif parsed.kind == "bwb" and parsed.bwb_id:
            rows = self.conn.execute(
                "SELECT * FROM chunks WHERE bwb_id = ? ORDER BY rowid ASC LIMIT 10",
                (parsed.bwb_id,),
            ).fetchall()
            result["target_articles"] = [_row_to_dict(r) for r in rows]
        elif parsed.kind == "ecli" and parsed.ecli:
            result["target_case"] = self.get_case(parsed.ecli)
        elif parsed.kind == "celex" and parsed.celex:
            result["target_case"] = self.get_case(parsed.celex)

        # Find chunks citing this normalized key (excluding the target itself).
        lookup_keys = [k for k in dict.fromkeys([parsed.normalized, parsed.bwb_id if parsed.kind == "bwb" else ""]) if k]
        if lookup_keys:
            placeholders = ",".join("?" for _ in lookup_keys)
            status_clause = "" if include_withdrawn else "AND c.status != 'withdrawn'"
            target_doc_ids = {a["doc_id"] for a in result["target_articles"]}
            if result["target_case"]:
                target_doc_ids.add(result["target_case"]["doc_id"])

            rows = self.conn.execute(
                f"""
                SELECT DISTINCT c.*
                FROM chunk_citations cc
                JOIN chunks c ON c.rowid = cc.chunk_rowid
                WHERE cc.citation IN ({placeholders})
                  {status_clause}
                ORDER BY c.date DESC, c.rowid ASC
                LIMIT ?
                """,
                [*lookup_keys, citing_limit + len(target_doc_ids)],
            ).fetchall()

            citing: list[dict[str, Any]] = []
            for r in rows:
                if r["doc_id"] in target_doc_ids and r["doc_type"] == "legislation" and parsed.kind == "bwb_article":
                    if r["article_number"] == parsed.article_number:
                        continue
                if r["doc_id"] in target_doc_ids and parsed.kind in {"ecli", "celex"}:
                    continue
                citing.append(_row_to_dict(r, include_text=False))
                if len(citing) >= citing_limit:
                    break
            result["citing_chunks"] = citing

        return result

    def stats(self) -> dict[str, Any]:
        """Return corpus counts, breakdowns, date spans, and vector index status."""
        with self._lock:
            return self._stats_locked()

    def _stats_locked(self) -> dict[str, Any]:
        total_chunks = int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        total_docs = int(self.conn.execute("SELECT COUNT(DISTINCT doc_id) FROM chunks").fetchone()[0])
        total_citations = int(self.conn.execute("SELECT COUNT(*) FROM chunk_citations").fetchone()[0])

        by_source: dict[str, dict[str, Any]] = {}
        for row in self.conn.execute(
            """
            SELECT source,
                   COUNT(*) AS chunks,
                   COUNT(DISTINCT doc_id) AS docs,
                   SUM(CASE WHEN status = 'withdrawn' THEN 1 ELSE 0 END) AS withdrawn_chunks,
                   MIN(NULLIF(date, '')) AS min_date,
                   MAX(NULLIF(date, '')) AS max_date
            FROM chunks
            GROUP BY source
            ORDER BY source
            """
        ):
            by_source[str(row["source"])] = {
                "chunks": int(row["chunks"]),
                "docs": int(row["docs"]),
                "withdrawn_chunks": int(row["withdrawn_chunks"] or 0),
                "min_date": row["min_date"] or "",
                "max_date": row["max_date"] or "",
            }

        by_doc_type = {
            str(r["doc_type"]): int(r["cnt"])
            for r in self.conn.execute("SELECT doc_type, COUNT(*) AS cnt FROM chunks GROUP BY doc_type")
        }
        by_status = {
            str(r["status"]): int(r["cnt"])
            for r in self.conn.execute("SELECT status, COUNT(*) AS cnt FROM chunks GROUP BY status")
        }

        vpath = self.vector_path
        vector_available = vpath.exists()
        return {
            "db_path": str(self.db_path),
            "total_chunks": total_chunks,
            "total_docs": total_docs,
            "total_citations": total_citations,
            "by_source": by_source,
            "by_doc_type": by_doc_type,
            "by_status": by_status,
            "vectors": {
                "available": vector_available,
                "path": str(vpath) if vector_available else "",
                "ndim": int(self._get_meta("vector_ndim") or 0),
                "count": int(self._get_meta("vector_count") or 0),
                "metric": self._get_meta("vector_metric"),
                "model": self._get_meta("vector_model"),
            },
        }
