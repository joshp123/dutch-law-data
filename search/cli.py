"""CLI for indexing, adding vectors, querying, looking up, and inspecting the legal search store."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .embed_client import create_embedder, create_reranker
from .store import LegalSearchStore


def _expand_input_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            for ext in ("*.parquet", "*.pq", "*.jsonl", "*.jsonl.gz"):
                files.extend(sorted(p.rglob(ext)))
        else:
            files.append(p)
    return files


def cmd_index(args: argparse.Namespace) -> int:
    files = _expand_input_files(args.inputs)
    if not files:
        print("Error: no input chunk files found.", file=sys.stderr)
        return 2
    with LegalSearchStore(args.db) as store:
        total = 0
        for f in files:
            n = store.index_file(f, batch_size=args.batch_size)
            total += n
            print(f"Indexed {n:,} chunks from {f}", file=sys.stderr)
        print(f"Total indexed: {total:,} chunks into {args.db}", file=sys.stderr)
    return 0


def cmd_add_vectors(args: argparse.Namespace) -> int:
    with LegalSearchStore(args.db, vector_path=args.vectors) as store:
        n = store.add_vectors(
            args.parquets,
            vector_path=args.vectors,
            metric=args.metric,
            dtype=args.dtype,
            model_name=args.model or "",
        )
        print(f"Added {n:,} vectors to {store.vector_path}", file=sys.stderr)
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    embedder = create_embedder(args.embedder, model=args.embed_model)
    reranker = create_reranker(args.reranker, model=args.reranker_model)
    with LegalSearchStore(
        args.db,
        vector_path=args.vectors,
        embedder=embedder,
        reranker=reranker,
        read_only=True,
    ) as store:
        hits = store.search(
            args.query,
            source=args.source,
            doc_type=args.doc_type,
            bwb_id=args.bwb_id,
            court=args.court,
            jurisdiction=args.jurisdiction,
            date_from=args.date_from,
            date_to=args.date_to,
            include_withdrawn=args.include_withdrawn,
            limit=args.limit,
            mode=args.mode,
        )
    if args.json:
        print(json.dumps(hits, ensure_ascii=False, indent=2))
        return 0
    if not hits:
        print("No results.")
        return 0
    for i, hit in enumerate(hits, start=1):
        status_tag = f" [WITHDRAWN {hit['withdrawn_at']}]" if hit["status"] == "withdrawn" else ""
        print(
            f"{i}. [{hit['source']}/{hit['doc_type']}] {hit['title']}{status_tag} "
            f"(score={hit['score']}, mode={hit['search_mode']})"
        )
        if hit.get("section_title"):
            print(f"   Section: {hit['section_title']}")
        snippet = (hit.get("raw_text") or "").replace("\n", " ")[:240]
        print(f"   {snippet}")
    return 0


def cmd_lookup(args: argparse.Namespace) -> int:
    with LegalSearchStore(args.db, read_only=True) as store:
        if args.article:
            bwb_id, art_num = args.article
            payload = store.get_article(bwb_id, art_num, lid_number=args.lid)
        elif args.case:
            payload = store.get_case(args.case)
        elif args.citation:
            payload = store.resolve_citation(
                args.citation, include_withdrawn=args.include_withdrawn
            )
        else:
            print("Error: specify one of --article, --case, or --citation.", file=sys.stderr)
            return 2
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    with LegalSearchStore(args.db, vector_path=args.vectors, read_only=True) as store:
        info = store.stats()
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    print(f"Database:  {info['db_path']}")
    print(f"Documents: {info['total_docs']:,}")
    print(f"Chunks:    {info['total_chunks']:,}")
    print(f"Citations: {info['total_citations']:,}")
    for src, s in info["by_source"].items():
        w = f", withdrawn={s['withdrawn_chunks']:,}" if s["withdrawn_chunks"] else ""
        print(f"  - {src}: {s['docs']:,} docs, {s['chunks']:,} chunks ({s['min_date']}..{s['max_date']}{w})")
    vec = info["vectors"]
    if vec["available"]:
        print(f"Vectors:   {vec['count']:,} x {vec['ndim']}d ({vec['metric']}) at {vec['path']}")
    else:
        print("Vectors:   none (FTS5 BM25 mode)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dutch-law-search",
        description="Index and search Dutch and EU legal corpora locally with SQLite FTS5 and optional USearch vectors.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Index JSONL or Parquet chunk files into SQLite FTS5.")
    p_idx.add_argument("--db", required=True, type=Path, help="Path to SQLite search database.")
    p_idx.add_argument("--batch-size", type=int, default=2000)
    p_idx.add_argument("inputs", nargs="+", type=Path, help="Chunk files or directories (.jsonl/.parquet).")
    p_idx.set_defaults(func=cmd_index)

    p_vec = sub.add_parser("add-vectors", help="Build a memory-mapped USearch HNSW index from embedding Parquet files.")
    p_vec.add_argument("--db", required=True, type=Path, help="Path to SQLite search database.")
    p_vec.add_argument("--vectors", type=Path, default=None, help="Output .usearch index path.")
    p_vec.add_argument("--metric", default="cos", help="USearch metric (default: cos).")
    p_vec.add_argument("--dtype", default="f16", help="USearch quantization dtype (default: f16).")
    p_vec.add_argument("--model", default="", help="Optional embedding model identifier to record in metadata.")
    p_vec.add_argument("parquets", nargs="+", type=Path, help="Embedding Parquet files or directories.")
    p_vec.set_defaults(func=cmd_add_vectors)

    p_q = sub.add_parser("query", help="Search legislation and case law.")
    p_q.add_argument("--db", required=True, type=Path)
    p_q.add_argument("--vectors", type=Path, default=None)
    p_q.add_argument("query", help="Search query text.")
    p_q.add_argument("--source", choices=["bwb", "rechtspraak", "eurlex", "gdprhub"])
    p_q.add_argument("--doc-type", choices=["legislation", "case", "commentary"])
    p_q.add_argument("--bwb-id", default=None)
    p_q.add_argument("--court", default=None)
    p_q.add_argument("--jurisdiction", default=None)
    p_q.add_argument("--date-from", default=None)
    p_q.add_argument("--date-to", default=None)
    p_q.add_argument("--include-withdrawn", action="store_true")
    p_q.add_argument("--limit", type=int, default=10)
    p_q.add_argument("--mode", choices=["auto", "fts", "vector", "hybrid"], default="auto")
    p_q.add_argument("--embedder", default="none", help="Query embedder: none, sentence-transformers, ollama, openai, voyage.")
    p_q.add_argument("--embed-model", default=None)
    p_q.add_argument("--reranker", default="none", help="Optional reranker: none, cross-encoder.")
    p_q.add_argument("--reranker-model", default=None)
    p_q.add_argument("--json", action="store_true", help="Output raw JSON.")
    p_q.set_defaults(func=cmd_query)

    p_lu = sub.add_parser("lookup", help="Exact article, case, or citation lookup.")
    p_lu.add_argument("--db", required=True, type=Path)
    grp = p_lu.add_mutually_exclusive_group(required=True)
    grp.add_argument("--article", nargs=2, metavar=("BWB_ID", "ARTICLE"), help="Look up a statutory article.")
    grp.add_argument("--case", metavar="DOC_ID", help="Look up a case by ECLI, CELEX, or GDPRhub ID.")
    grp.add_argument("--citation", metavar="CITATION", help="Normalize and resolve a legal citation.")
    p_lu.add_argument("--lid", type=int, default=None, help="Optional lid number for --article.")
    p_lu.add_argument("--include-withdrawn", action="store_true")
    p_lu.set_defaults(func=cmd_lookup)

    p_st = sub.add_parser("stats", help="Show corpus and index statistics.")
    p_st.add_argument("--db", required=True, type=Path)
    p_st.add_argument("--vectors", type=Path, default=None)
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=cmd_stats)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
