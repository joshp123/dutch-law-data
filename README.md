# dutch-law-data

Dumps of Dutch and EU legal data from December 2026, plus the scripts used to fetch, update, parse, search, and embed them.

The official sources are free to use, but pulling a full copy takes time. Dutch case law has no bulk download and caps requests at 10 a second; the full Dutch legislation archive needs a request form and a wait. The dumps in [Releases](../../releases) let you skip the initial crawl.

This is a one-off drop, not a maintained project. Use what you want, fork it if you need changes, and do not expect updates or support.

## Dumps

| Release | Source | Contents | Size | Data licence |
|---|---|---|---|---|
| `bwb-current-2026-12-09` | [wetten.overheid.nl](https://wetten.overheid.nl) | 22,378 Dutch regulations in force (XML, WTI, manifests) | 0.4 GB | CC0 1.0 |
| `bwb-2026-12-09` | [wetten.overheid.nl](https://wetten.overheid.nl) | 47,159 regulations, 149,285 historical and repealed versions | 6.6 GB (4 parts) | CC0 1.0 |
| `rechtspraak-2026-12-10` | [Rechtspraak](https://www.rechtspraak.nl/uitspraken/open-data) | 982,587 Dutch court decisions with full text (XML + SQLite index) | 5.4 GB (3 parts) | Public domain |
| `eurlex-2026-12-10` | [EU Publications Office](https://publications.europa.eu) | 43,451 EU court decisions and opinions since 1954 (HTML + SQLite index) | 0.7 GB | Reuse with source acknowledgement |
| `gdprhub-2026-12-09` | [GDPRhub](https://gdprhub.eu) | 5,313 GDPR decision summaries and article pages (JSON + SQLite index) | 64 MB | CC BY-NC-SA 4.0 |

Download and unpack a single-file release:

```sh
gh release download bwb-current-2026-12-09 --repo joshp123/dutch-law-data
shasum -a 256 -c bwb-current-2026-12-09.sha256   # sha256sum -c on Linux
tar -xzf bwb-current-2026-12-09.tar.gz
```

Multi-part releases split into files under 2 GB:

```sh
gh release download rechtspraak-2026-12-10 --repo joshp123/dutch-law-data
shasum -a 256 -c rechtspraak-2026-12-10.sha256
cat rechtspraak-2026-12-10.tar.gz.part* | tar -xzf -
```

## Updating a local copy

Each sync script uses only the Python 3.10+ standard library and resumes if interrupted. Point it at an unpacked dump to fetch changes since December 2026, or run `fetch` instead of `update` to crawl from scratch:

```sh
python3 bwb/sync.py update --data-dir ./bwb-current
python3 rechtspraak/sync.py update --data-dir ./rechtspraak
python3 eurlex/sync.py update --data-dir ./eurlex
python3 gdprhub/sync.py update --data-dir ./gdprhub
```

When a Dutch court withdraws a decision, `rechtspraak/sync.py update` keeps the XML file on disk and marks the row `withdrawn` in `index.sqlite`. Pass `--purge-withdrawn` (or run `rechtspraak/sync.py purge-withdrawn`) to delete withdrawn XML files while keeping the row in SQLite. Courts usually withdraw decisions because of an anonymisation mistake, so purge them if you republish or serve the text to others.

## Local search and MCP

The repo includes parsers (`parse/`), a local SQLite FTS5 search index (`search/`), and a stdio MCP server (`mcp_server/`). Full-text search and citation lookup need no GPU and no API keys.

```sh
python3 -m parse.cli bwb --data-dir ./bwb-current --out ./chunks/bwb.jsonl
python3 -m parse.cli rechtspraak --data-dir ./rechtspraak --out ./chunks/rechtspraak.jsonl
python3 -m search.cli index --db ./legal.sqlite ./chunks/*.jsonl
python3 -m search.cli query --db ./legal.sqlite "onrechtmatige daad schadevergoeding"
python3 -m search.cli lookup --db ./legal.sqlite --citation "art. 6:162 BW"
uv run --with mcp python3 -m mcp_server.server --db ./legal.sqlite
```

Client config and tool definitions are in [mcp_server/README.md](mcp_server/README.md).

## Embeddings (optional)

No embeddings are included in the releases. If you want semantic or hybrid search, [embed/README.md](embed/README.md) has a worker (`embed/worker.py`) for local GPUs, APIs, or AWS Batch Spot instances, along with an OpenTofu/Terraform stack (`embed/terraform/`) and cost estimates for the ~5B-token corpus. Load generated Parquet vectors into USearch with:

```sh
python3 -m search.cli add-vectors --db ./legal.sqlite --vectors ./legal.usearch ./embeddings/*.parquet
```

## Layout and schemas

See [AGENTS.md](AGENTS.md) for the directory map, on-disk formats, chunk schema, and test commands.

## Known gaps

- Images referenced inside Dutch legislation (such as traffic signs). Text and metadata are complete.
- About 220 withdrawn BWB regulations that have metadata records at KOOP but no text.
- A few files KOOP fails to serve (listed in each dump's `errors.jsonl`, including 1 regulation in `bwb-current`).
- 1,835 EU court decisions (mostly General Court 2010–2017) with no digital text at the Publications Office.
- Dutch court decisions registered with an ECLI that were never published with full text.
- EU legislation (EUR-Lex Sector 3).

## Licence

All code in this repo is [MIT](LICENSE). The data keeps each source's licence listed above.
