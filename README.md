# dutch-law-data

One-off December 2026 snapshots of Dutch and EU legal open data, paired with self-service sync scripts, structural parsers, a local full-text/hybrid search engine, an MCP server, and an optional GPU embedding pipeline.

The official sources are open, but building a complete local copy from scratch is slow: Dutch case law has no bulk download and caps requests at 10/second, while the official Basiswettenbestand bulk archive requires a request form and a wait. The releases here give you a complete starting snapshot so you only ever need incremental updates from the official sources.

> **One-off snapshot:** The GitHub releases are static December 2026 snapshots and are not automatically refreshed. Run the included `sync.py update` scripts whenever you want to bring your own local copy up to date.

For coding agents and contributors extending the pipeline, see [`AGENTS.md`](AGENTS.md).

## Releases

Each snapshot is published as a [GitHub Release](../../releases) named `<dump>-<date>` with SHA-256 checksums and a self-describing `manifest.json`.

| Release | Source | Contents | Download | Data Licence |
|---|---|---|---|---|
| `bwb-current-2026-12-09` | [Basiswettenbestand](https://wetten.overheid.nl) | 22,378 Dutch regulations in force (XML, WTI metadata, manifests) | 0.4 GB | CC0 1.0 |
| `bwb-2026-12-09` | Basiswettenbestand | 47,159 regulations, 149,285 historical & repealed versions | 6.6 GB (4 parts) | CC0 1.0 |
| `rechtspraak-2026-12-10` | [Rechtspraak Open Data](https://www.rechtspraak.nl/uitspraken/open-data) | 982,587 Dutch court decisions with full text (XML + SQLite index) | 5.4 GB (3 parts) | Public domain / CC0 |
| `eurlex-2026-12-10` | [EU Publications Office](https://publications.europa.eu) | 43,451 EU court decisions & opinions since 1954 (HTML + SQLite index) | 0.7 GB | Free reuse with source acknowledgement |
| `gdprhub-2026-12-09` | [GDPRhub (noyb.eu)](https://gdprhub.eu) | 5,313 DPA, national court & CJEU GDPR summaries and article pages (JSON + SQLite index) | 64 MB | CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike) |

## 1. Download a Dump

```sh
gh release download bwb-current-2026-12-09 --repo joshp123/dutch-law-data
shasum -a 256 -c bwb-current-2026-12-09.sha256      # sha256sum -c on Linux
tar -xzf bwb-current-2026-12-09.tar.gz
```

Multi-part releases (`< 2 GB` per asset):

```sh
gh release download rechtspraak-2026-12-10 --repo joshp123/dutch-law-data
shasum -a 256 -c rechtspraak-2026-12-10.sha256
cat rechtspraak-2026-12-10.tar.gz.part* | tar -xzf -
```

## 2. Bring Your Copy Up to Date

Every unpacked dump is directly usable as the `--data-dir` for its sync script. All sync scripts and `pack.py` use only the Python 3.10+ standard library and are safe to interrupt and resume.

```sh
python3 bwb/sync.py update --data-dir ./bwb-current
python3 rechtspraak/sync.py update --data-dir ./rechtspraak
python3 eurlex/sync.py update --data-dir ./eurlex
python3 gdprhub/sync.py update --data-dir ./gdprhub
```

Use `fetch` instead of `update` to build a copy from scratch, and `status` to compare your local directory with the upstream source.

### Withdrawn Dutch court decisions

Dutch courts occasionally withdraw a previously published decision (`deleted="doc"` or `deleted="ecli"`), usually due to a redaction/anonymisation error or a clerical rectification.

By default, `rechtspraak/sync.py update` **retains** the local XML file and marks the row `status = 'withdrawn'` with a `withdrawn_at` timestamp in `index.sqlite` (and the search/MCP layer hides withdrawn cases from default results unless `include_withdrawn=true` is requested). If you need to remove withdrawn XML files for AVG/GDPR hygiene or before republishing, pass `--purge-withdrawn` (or run `python3 rechtspraak/sync.py purge-withdrawn --data-dir ./rechtspraak`), which deletes the local XML while keeping the tombstone row in SQLite.

## 3. Parse, Search Locally (No GPU), and Run the MCP Server

Out of the box, local search uses SQLite FTS5 (BM25) plus exact Dutch/EU citation lookup (`art. 6:162 BW`, `BWBR0005289`, `ECLI:NL:HR:...`, `CELEX`, `Article 6 GDPR`) with zero GPU or API costs.

```sh
# 1. Parse unpacked dumps into canonical JSONL (or .parquet with pyarrow)
python3 -m parse.cli bwb --data-dir ./bwb-current --out ./chunks/bwb.jsonl
python3 -m parse.cli rechtspraak --data-dir ./rechtspraak --out ./chunks/rechtspraak.jsonl
python3 -m parse.cli eurlex --data-dir ./eurlex --out ./chunks/eurlex.jsonl
python3 -m parse.cli gdprhub --data-dir ./gdprhub --out ./chunks/gdprhub.jsonl

# 2. Build a local SQLite FTS5 index
python3 -m search.cli index --db ./legal.sqlite ./chunks/*.jsonl

# 3. Query or resolve citations from the CLI
python3 -m search.cli query --db ./legal.sqlite "onrechtmatige daad schadevergoeding"
python3 -m search.cli lookup --db ./legal.sqlite --citation "art. 6:162 BW"

# 4. Serve over MCP (stdio) to Claude Code, Codex, or any MCP client
uv run --with mcp python3 -m mcp_server.server --db ./legal.sqlite
```

See [`mcp_server/README.md`](mcp_server/README.md) for full tool documentation and client configuration snippets.

## 4. Optional: Build Your Own Embeddings (Local, API, or AWS Batch Spot)

If you want hybrid semantic + BM25 search, [`embed/`](embed/README.md) provides:

- Curated December 2026 multilingual model presets (`microsoft/harrier-oss-v1-0.6b` default, `Qwen/Qwen3-Embedding-4B/8B/0.6B`, `jinaai/jina-embeddings-v5-text-small/nano`, `voyageai/voyage-4-nano` + Voyage 4 shared-space API, and `BAAI/bge-m3`).
- A portable worker (`embed/worker.py`) supporting local GPU/Apple Silicon MPS/CPU, Voyage or OpenAI-compatible APIs, and resumable AWS Batch Spot array jobs.
- A self-contained OpenTofu/Terraform stack (`embed/terraform/`) for AWS Batch Spot GPUs (`g6.xlarge` L4 / `g5.xlarge` A10G, scales to 0 when idle) with measured corpus token counts (~5.04B tokens across active legislation, Dutch case law, and EU case law) and realistic cost estimates.
- One-command loading of generated Parquet vectors into a memory-mapped USearch HNSW index:

```sh
python3 -m search.cli add-vectors --db ./legal.sqlite --vectors ./legal.usearch ./embeddings/*.parquet
```

## Known Gaps in the Source Data

- Illustrations referenced from Dutch legislation (traffic signs, diagrams). The legal text and metadata are complete.
- About 220 withdrawn BWB regulations for which KOOP holds a metadata record but no text.
- A handful of files the official KOOP repository fails to serve (listed in each dump's `errors.jsonl`, including 1 regulation in `bwb-current`).
- 1,835 EU court decisions (mostly General Court 2010–2017) that the Publications Office holds without digital text.
- Dutch court decisions registered with an ECLI that were never published with a full text.
- EU legislation (EUR-Lex Sector 3).

## Licences

- **Code and scripts in this repository:** [MIT License](LICENSE).
- **Downloaded legal data:** Subject to each upstream publisher's licence listed in the table above (in particular, GDPRhub content is CC BY-NC-SA 4.0 by noyb.eu).
