# AGENTS.md

Agent-readable architecture map and extension guide for `dutch-law-data`.

## Repository Layout

| Path | Role | Dependencies |
|---|---|---|
| `bwb/sync.py` | Mirror & update Dutch legislation (Basiswettenbestand, SRU + KOOP XML repository) | Python 3.10+ stdlib |
| `rechtspraak/sync.py` | Mirror & update Dutch court decisions (`data.rechtspraak.nl`); soft-revokes withdrawn ECLIs by default (`--purge-withdrawn` opt-in) | Python 3.10+ stdlib |
| `eurlex/sync.py` | Mirror & update EU court case law (Publications Office SPARQL + Cellar HTML) | Python 3.10+ stdlib |
| `gdprhub/sync.py` | Mirror & update GDPRhub wiki pages (MediaWiki API, CC BY-NC-SA 4.0) | Python 3.10+ stdlib |
| `pack.py` | Stream-pack any data directory into `< 2 GB` GitHub Release assets with SHA-256 and `manifest.json` | Python 3.10+ stdlib (`pigz`/`gzip`/`zstd` optional) |
| `parse/` | Structural XML/HTML/JSON parsers, chunkers, and Dutch/EU citation extractor -> canonical JSONL/Parquet chunks | Stdlib (optional `pyarrow` for Parquet) |
| `search/` | Local SQLite FTS5 (BM25) + exact citation/article/case lookup + optional memory-mapped USearch HNSW hybrid vector index | Stdlib for FTS5; optional `usearch`, `pyarrow`, `numpy` |
| `mcp_server/` | Stdio MCP server over `search/` (`mcp_server/server.py`, named to avoid shadowing the `mcp` PyPI package) | `mcp` (+ optional `search` extras) |
| `embed/` | Portable dense embedding worker (`local`, `api`, `s3`, `dummy`), Dec 2026 model presets, AWS Batch Spot Terraform/OpenTofu, CUDA Dockerfile | Optional `pyarrow`, `sentence-transformers`, `torch`, `boto3` |
| `tests/` | Unit & integration tests (`test_rechtspraak_revoke.py`, `test_parse_search_mcp.py`, `test_embed.py`) | `pytest` + optional extras |

Keep all four `*/sync.py` scripts and `pack.py` strictly Python 3.10+ standard library only.

## On-Disk Dump Layouts

- **BWB (`bwb-current/` or `bwb/`):**
  - `catalog.jsonl`: one JSON object per version (`bwb_id`, `version`, `xml_filename`, `title`, `type`, `valid_from`, `valid_until`, `rechtsgebieden`, URLs).
  - `state.json`, optional `errors.jsonl`, `DUMP_INFO.json`.
  - `regulations/<BWB_ID>/manifest.xml`, `<BWB_ID>.WTI`, `<BWB_ID>_<VERSION>.xml`.
- **Rechtspraak (`rechtspraak/`):**
  - `index.sqlite`: tables `meta(key, value)` and `decisions(ecli, updated, fetched_updated, has_doc, seen_run, failed_at, last_error, status, withdrawn_at)`. Note: dumps from 2026-12-10 predate `status`/`withdrawn_at`; `rechtspraak/sync.py` migrates them automatically in `open_db()`, and `parse/rechtspraak.py` supports both schemas.
  - `xml/<year>/<ECLI_with_underscores>.xml` (`rdf:RDF` metadata + `<inhoudsindicatie>` + `<uitspraak>` or `<conclusie>`).
- **EUR-Lex (`eurlex/`):**
  - `index.sqlite`: tables `meta`, `catalog_years`, `cases(celex, ecli, court, doc_type, resource_type, decision_date, origin_country, cellar_uri, modified_at, status, content_lang, file_path, ...)`.
  - `cases/<year>/<CELEX>.html` (Cellar XHTML/HTML).
- **GDPRhub (`gdprhub/`):**
  - `index.sqlite`: tables `meta`, `pages(page_id, title, kind, jurisdiction, authority, ecli, decision_date, gdpr_articles, latest_rev_id, fetched_rev_id, file_path)`.
  - `pages/<page_id % 100:02d>/<page_id>.json` (MediaWiki revision wikitext + extracted infobox metadata).

## Canonical Chunk Schema (`parse/schema.py`)

`parse/cli.py` emits chunks in JSONL (`.jsonl`, `.jsonl.gz`) or Parquet (`.parquet`) with 22 fixed columns (`CHUNK_FIELDS`):

| Column | Type | Notes |
|---|---|---|
| `chunk_id` | string | Globally unique deterministic key (e.g. `BWBR0005289:art:162:lid:2`, `ECLI:NL:HR:2024:123:summary`) |
| `doc_id` | string | Source document ID (`BWBR...`, `ECLI:...`, `CELEX`, or `gdprhub:<page_id>`) |
| `source` | string | `bwb`, `rechtspraak`, `eurlex`, or `gdprhub` |
| `doc_type` | string | `legislation`, `case`, or `commentary` |
| `status` | string | `active` or `withdrawn` |
| `withdrawn_at` | string | ISO-8601 UTC timestamp if withdrawn, else `""` |
| `date` | string | Effective date (legislation) or decision date (`YYYY-MM-DD`) |
| `title` | string | Citation title or case subject/title |
| `section_type` | string | `article`, `lid`, `summary`, `section`, `body`, etc. |
| `section_title` | string | Heading/hierarchy breadcrumb |
| `text` | string | Contextualized text for FTS5 indexing and dense embedding |
| `raw_text` | string | Clean source text without synthetic header prefix |
| `language` | string | ISO code (`nl`, `en`, etc.) |
| `court` | string | Issuing court or authority |
| `court_level` | string | Normalized court tier (`hoge_raad`, `gerechtshof`, `rechtbank`, `cjeu`, `dpa`, etc.) |
| `ecli` | string | ECLI if applicable |
| `celex` | string | CELEX if applicable |
| `bwb_id` | string | BWB ID if applicable |
| `article_number` | string | Statutory article number (e.g. `6:162` or `162`) |
| `lid_number` | int32 | Paragraph/lid number (`0` when not split by lid) |
| `jurisdiction` | string | `NL`, `EU`, or country name (GDPRhub) |
| `citations` | list[string] | Normalized citation keys (`BW-6:162`, `BWBR0005289`, `ECLI:...`, `AVG-6`, `CELEX:...`) |

`embed/worker.py` reads any file with `chunk_id`, `doc_id`, `source`, and `text`, and writes Parquet with `chunk_id`, `doc_id`, `source`, `model`, `dim`, and `embedding` (`FixedSizeList<float16|float32>[dim]`). `search/store.py` (`add_vectors`) consumes `chunk_id` and `embedding` directly.

## Search & MCP Contracts

- **SQLite FTS5 (`search/store.py`):** Works out of the box with zero GPU, zero API keys, and zero embeddings. Excludes `status = 'withdrawn'` rows from search unless `include_withdrawn=True`.
- **Hybrid vectors:** Optional memory-mapped `usearch` HNSW file (`vectors.usearch`) combined with BM25 via Reciprocal Rank Fusion (RRF), plus optional cross-encoder reranking (`search/embed_client.py`).
- **MCP tools (`mcp_server/server.py`):**
  - `search_legislation(query, bwb_id?, limit?, mode?)`
  - `search_cases(query, source?, court?, date_from?, date_to?, include_withdrawn?, limit?, mode?)`
  - `get_article(bwb_id, article_number, lid_number?)`
  - `get_case(doc_id)`
  - `resolve_citation(citation)`
  - `corpus_stats()`

## How to Extend

- **Add a new legal source (e.g. EUR-Lex legislation, Kamerstukken, Staatscourant):**
  1. Create `<source>/sync.py` (stdlib only) implementing `fetch`, `update`, and `status` over `--data-dir`, writing atomic files and storing sync state in `index.sqlite` (`meta` table) or `state.json` so `pack.py` picks up metadata automatically.
  2. Add `parse/<source>.py` yielding `parse.schema.Chunk` objects and register it in `parse/cli.py`.
  3. Add fixture tests in `tests/test_parse_search_mcp.py`.
- **Add or swap an embedding model:**
  1. Add a `ModelPreset` entry to `embed/presets.py` with exact Hugging Face/API ID, native/Matryoshka dimensions, and query/document prompt templates.
  2. Ensure query-time formatting in `search/embed_client.py` uses the same preset/prompt format as offline indexing.
- **Add an MCP tool:** Add the query method on `LegalSearchStore` in `search/store.py`, expose it in `mcp_server/server.py` with JSON-serializable output, and test it in `tests/test_parse_search_mcp.py`.

## Verification Commands

```sh
# Pure stdlib test (sync revocation logic)
python3 -m unittest -v tests/test_rechtspraak_revoke.py

# Full test suite (parsers, FTS5, USearch hybrid, MCP tools, embedding worker & batch)
uv run --no-project --with pytest --with pyarrow --with usearch --with numpy --with mcp \
  pytest -v tests/

# Validate OpenTofu / Terraform stack (no cloud calls, $0)
cd embed/terraform && tofu init -backend=false && tofu validate
```
