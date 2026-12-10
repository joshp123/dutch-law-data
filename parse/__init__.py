"""Structural parsers for Dutch and EU legal corpora."""

from .bwb import iter_bwb_chunks, parse_bwb_file
from .citations import (
    ParsedCitation,
    extract_citations,
    normalize_bwb_article_key,
    normalize_citation,
    parse_citation,
    resolve_code_to_bwb,
)
from .eurlex import iter_eurlex_chunks, parse_eurlex_file
from .gdprhub import iter_gdprhub_chunks, parse_gdprhub_file, strip_wikitext
from .rechtspraak import iter_rechtspraak_chunks, parse_rechtspraak_file
from .schema import CHUNK_FIELDS, Chunk, iter_jsonl, iter_parquet, read_chunks, write_chunks, write_jsonl, write_parquet

__all__ = [
    "CHUNK_FIELDS",
    "Chunk",
    "ParsedCitation",
    "extract_citations",
    "iter_bwb_chunks",
    "iter_eurlex_chunks",
    "iter_gdprhub_chunks",
    "iter_jsonl",
    "iter_parquet",
    "iter_rechtspraak_chunks",
    "normalize_bwb_article_key",
    "normalize_citation",
    "parse_bwb_file",
    "parse_citation",
    "parse_eurlex_file",
    "parse_gdprhub_file",
    "parse_rechtspraak_file",
    "read_chunks",
    "resolve_code_to_bwb",
    "strip_wikitext",
    "write_chunks",
    "write_jsonl",
    "write_parquet",
]
