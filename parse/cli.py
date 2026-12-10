"""CLI for parsing Dutch and EU legal source dumps into JSONL or Parquet chunks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterator

from .bwb import iter_bwb_chunks
from .eurlex import iter_eurlex_chunks
from .gdprhub import iter_gdprhub_chunks
from .rechtspraak import iter_rechtspraak_chunks
from .schema import Chunk, write_chunks

SOURCES = ("bwb", "rechtspraak", "eurlex", "gdprhub", "all")


def _iter_source(
    source: str,
    data_dir: Path,
    *,
    limit: int | None,
    max_chars: int,
    all_versions: bool,
) -> Iterator[Chunk]:
    if source == "bwb":
        yield from iter_bwb_chunks(
            data_dir, limit=limit, max_chars=max_chars, all_versions=all_versions
        )
    elif source == "rechtspraak":
        yield from iter_rechtspraak_chunks(data_dir, limit=limit, max_chars=max_chars)
    elif source == "eurlex":
        yield from iter_eurlex_chunks(data_dir, limit=limit, max_chars=max_chars)
    elif source == "gdprhub":
        yield from iter_gdprhub_chunks(data_dir, limit=limit, max_chars=max_chars)
    elif source == "all":
        mapping: list[tuple[str, list[str]]] = [
            ("bwb", ["bwb-current", "bwb"]),
            ("rechtspraak", ["rechtspraak"]),
            ("eurlex", ["eurlex"]),
            ("gdprhub", ["gdprhub"]),
        ]
        for sub_source, candidates in mapping:
            chosen = next((data_dir / c for c in candidates if (data_dir / c).is_dir()), None)
            if chosen is None:
                continue
            print(f"[parse] {sub_source}: {chosen}", file=sys.stderr)
            yield from _iter_source(
                sub_source,
                chosen,
                limit=limit,
                max_chars=max_chars,
                all_versions=all_versions,
            )
    else:
        raise ValueError(f"Unknown source: {source}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dutch-law-parse",
        description="Parse BWB, Rechtspraak, EUR-Lex, or GDPRhub dumps into canonical chunks (JSONL or Parquet).",
    )
    p.add_argument("source", choices=SOURCES, help="Corpus source to parse (or 'all' for a parent directory).")
    p.add_argument("--data-dir", required=True, type=Path, help="Path to the unpacked dump directory.")
    p.add_argument("--out", required=True, type=Path, help="Output path (.jsonl, .jsonl.gz, or .parquet).")
    p.add_argument("--limit", type=int, default=None, help="Maximum number of source files to parse (per source in 'all' mode).")
    p.add_argument("--max-chars", type=int, default=4000, help="Target maximum characters per chunk (default: 4000).")
    p.add_argument("--all-versions", action="store_true", help="BWB only: parse all historical XML versions instead of latest only.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.data_dir.exists():
        print(f"Error: data directory does not exist: {args.data_dir}", file=sys.stderr)
        return 2

    chunks = _iter_source(
        args.source,
        args.data_dir,
        limit=args.limit,
        max_chars=args.max_chars,
        all_versions=args.all_versions,
    )
    count = write_chunks(chunks, args.out)
    print(f"Wrote {count:,} chunks to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
