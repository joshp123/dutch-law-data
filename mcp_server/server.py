"""Stdio MCP server for Dutch and EU legislation and case law search.

Supports both MCP Python SDK v2 (`mcp.server.mcpserver.MCPServer`) and v1
(`mcp.server.fastmcp.FastMCP`).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from search.embed_client import create_embedder, create_reranker
from search.store import LegalSearchStore


def _load_mcp_server_class() -> type[Any]:
    try:
        from mcp.server.mcpserver import MCPServer

        return MCPServer
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP

            return FastMCP
        except ImportError as exc:
            raise ImportError(
                "The 'mcp' package is required to run the MCP server. "
                "Install it with `pip install 'dutch-law-data[mcp]'`."
            ) from exc


def create_server(store: LegalSearchStore) -> Any:
    """Create and configure an MCP server bound to an open LegalSearchStore."""
    ServerCls = _load_mcp_server_class()
    server = ServerCls(
        name="dutch-law-data",
        instructions=(
            "Search and look up Dutch legislation (BWB), Dutch court decisions (Rechtspraak), "
            "EU court case law (EUR-Lex / CJEU), and GDPR decisions/commentary (GDPRhub). "
            "Withdrawn court decisions are excluded from search results by default unless "
            "include_withdrawn=True is explicitly requested."
        ),
    )

    @server.tool()
    def search_legislation(
        query: str,
        bwb_id: str | None = None,
        limit: int = 10,
        mode: str = "auto",
    ) -> dict[str, Any]:
        """Search Dutch legislation (BWB) by keywords or natural language.

        Args:
            query: Search query in Dutch or English.
            bwb_id: Optional BWB identifier (e.g. 'BWBR0005290') or code shorthand (e.g. 'BW-7', 'Awb', 'Sr').
            limit: Maximum number of chunks to return (1-100, default 10).
            mode: Retrieval mode: 'auto' (hybrid if vectors loaded, else FTS5), 'fts', 'vector', or 'hybrid'.
        """
        results = store.search(
            query,
            source="bwb",
            doc_type="legislation",
            bwb_id=bwb_id,
            limit=limit,
            mode=mode,
        )
        return {"query": query, "count": len(results), "results": results}

    @server.tool()
    def search_cases(
        query: str,
        source: str | None = None,
        court: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        include_withdrawn: bool = False,
        limit: int = 10,
        mode: str = "auto",
    ) -> dict[str, Any]:
        """Search court decisions and DPA rulings across Rechtspraak, EUR-Lex, and GDPRhub.

        Args:
            query: Search query text.
            source: Optional source filter: 'rechtspraak', 'eurlex', or 'gdprhub'.
            court: Optional substring filter on court or authority name (e.g. 'Hoge Raad', 'CJEU').
            date_from: Optional inclusive start date (YYYY-MM-DD).
            date_to: Optional inclusive end date (YYYY-MM-DD).
            include_withdrawn: Include court decisions marked as withdrawn (default False).
            limit: Maximum number of chunks to return (1-100, default 10).
            mode: Retrieval mode: 'auto', 'fts', 'vector', or 'hybrid'.
        """
        doc_type = None if source == "gdprhub" else "case"
        results = store.search(
            query,
            source=source,
            doc_type=doc_type,
            court=court,
            date_from=date_from,
            date_to=date_to,
            include_withdrawn=include_withdrawn,
            limit=limit,
            mode=mode,
        )
        return {"query": query, "count": len(results), "results": results}

    @server.tool()
    def get_article(
        bwb_id: str,
        article_number: str,
        lid_number: int | None = None,
    ) -> dict[str, Any]:
        """Retrieve exact statutory text for a Dutch legislation article.

        Args:
            bwb_id: BWB identifier (e.g. 'BWBR0005290') or Dutch code shorthand (e.g. 'BW-7', 'Awb', 'Sr').
            article_number: Article number (e.g. '162', '6:162', '1:3', '287').
            lid_number: Optional paragraph ('lid') number if the article is split by lid.
        """
        articles = store.get_article(bwb_id, article_number, lid_number=lid_number)
        return {
            "bwb_id": bwb_id,
            "article_number": article_number,
            "lid_number": lid_number,
            "found": bool(articles),
            "chunks": articles,
        }

    @server.tool()
    def get_case(doc_id: str) -> dict[str, Any]:
        """Retrieve a full decision or commentary by ECLI, CELEX number, or GDPRhub page ID.

        Args:
            doc_id: ECLI (e.g. 'ECLI:NL:HR:2024:100'), CELEX (e.g. '62020CJ0123'), or GDPRhub ID (e.g. 'gdprhub:10000' or '10000').
        """
        case = store.get_case(doc_id)
        if case is None:
            return {"doc_id": doc_id, "found": False, "case": None}
        return {"doc_id": case["doc_id"], "found": True, "case": case}

    @server.tool()
    def resolve_citation(citation: str) -> dict[str, Any]:
        """Normalize a Dutch or EU legal citation, resolve its target text, and list citing chunks.

        Args:
            citation: Citation string such as 'art. 6:162 BW', 'art. 1:3 Awb', 'Article 6 GDPR', 'BWBR0005289', 'ECLI:NL:HR:2024:100', or '62020CJ0123'.
        """
        return store.resolve_citation(citation)

    @server.tool()
    def corpus_stats() -> dict[str, Any]:
        """Return indexed document/chunk counts by source, date ranges, withdrawn counts, and vector index status."""
        return store.stats()

    return server


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dutch-law-mcp",
        description="Run the dutch-law-data stdio MCP server.",
    )
    p.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Path to SQLite search database (or set DATABASE_PATH env var).",
    )
    p.add_argument(
        "--vectors",
        type=Path,
        default=None,
        help="Optional path to USearch .usearch index (or set VECTORS_PATH env var).",
    )
    p.add_argument(
        "--embedder",
        default=None,
        help="Optional query embedder: none, sentence-transformers, ollama, openai, voyage (or EMBEDDER_PROVIDER).",
    )
    p.add_argument(
        "--embed-model",
        default=None,
        help="Optional embedding model name (or EMBEDDER_MODEL).",
    )
    p.add_argument(
        "--reranker",
        default=None,
        help="Optional reranker: none, cross-encoder (or RERANKER_PROVIDER).",
    )
    p.add_argument(
        "--reranker-model",
        default=None,
        help="Optional reranker model name (or RERANKER_MODEL).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    db_raw = str(args.db) if args.db else os.environ.get("DATABASE_PATH", "")
    if not db_raw:
        print(
            "Error: provide --db /path/to/legal.sqlite or set DATABASE_PATH.",
            file=sys.stderr,
        )
        return 2

    db_path = Path(db_raw)
    if not db_path.exists():
        print(f"Error: database does not exist: {db_path}", file=sys.stderr)
        return 2

    vectors_raw = str(args.vectors) if args.vectors else os.environ.get("VECTORS_PATH", "")
    embedder_provider = args.embedder or os.environ.get("EMBEDDER_PROVIDER", "none")
    embedder_model = args.embed_model or os.environ.get("EMBEDDER_MODEL")
    reranker_provider = args.reranker or os.environ.get("RERANKER_PROVIDER", "none")
    reranker_model = args.reranker_model or os.environ.get("RERANKER_MODEL")

    embedder = create_embedder(embedder_provider, model=embedder_model)
    reranker = create_reranker(reranker_provider, model=reranker_model)

    with LegalSearchStore(
        db_path,
        vector_path=Path(vectors_raw) if vectors_raw else None,
        embedder=embedder,
        reranker=reranker,
        read_only=True,
    ) as store:
        server = create_server(store)
        server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
