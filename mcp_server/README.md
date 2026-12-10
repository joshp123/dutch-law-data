# dutch-law-data MCP server

Local stdio Model Context Protocol (MCP) server over your SQLite FTS5 index (with optional USearch vector hybrid search).

## Tools

- `search_legislation(query, bwb_id?, limit?, mode?)` — search Dutch legislation (BWB)
- `search_cases(query, source?, court?, date_from?, date_to?, include_withdrawn?, limit?, mode?)` — search Dutch & EU court decisions and DPA rulings (withdrawn decisions excluded by default)
- `get_article(bwb_id, article_number, lid_number?)` — exact statutory article lookup (accepts BWB IDs or Dutch code shorthand like `BW-7`, `Awb`, `Sr`)
- `get_case(doc_id)` — full decision lookup by ECLI, CELEX, or GDPRhub page ID
- `resolve_citation(citation)` — normalize a citation (`art. 6:162 BW`, `Article 6 GDPR`, `ECLI:...`, `62020CJ0123`, `BWBR0005289`), resolve target text, and return citing chunks
- `corpus_stats()` — document/chunk counts, date ranges, withdrawn counts, and vector index status

## Configuration

Pass the SQLite database path via `--db` or the `DATABASE_PATH` environment variable. Optional hybrid vector settings: `VECTORS_PATH`, `EMBEDDER_PROVIDER` (`none`, `ollama`, `openai`, `voyage`, `sentence-transformers`), and `EMBEDDER_MODEL`.

### Claude Code (`.mcp.json` or `~/.claude.json`)

```json
{
  "mcpServers": {
    "dutch-law-data": {
      "command": "uv",
      "args": ["run", "--with", "mcp", "python3", "-m", "mcp_server.server", "--db", "/path/to/legal.sqlite"]
    }
  }
}
```

### Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.dutch-law-data]
command = "dutch-law-mcp"
args = ["--db", "/path/to/legal.sqlite"]
```

### Generic MCP client (using `DATABASE_PATH`)

```json
{
  "mcpServers": {
    "dutch-law-data": {
      "command": "python3",
      "args": ["-m", "mcp_server.server"],
      "env": {
        "DATABASE_PATH": "/path/to/legal.sqlite"
      }
    }
  }
}
```
