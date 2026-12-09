# Basiswettenbestand (BWB) — Dutch Legislation

Open-data mirror and sync tool for the Dutch national consolidated legislation database ([wetten.overheid.nl](https://wetten.overheid.nl)), published by KOOP under CC0 1.0 (public domain).

`sync.py` uses only the Python 3 standard library and talks directly to the two official KOOP endpoints:

- **SRU index:** `https://zoekservice.overheid.nl/sru/Search?x-connection=BWB`
- **File repository:** `https://repository.officiele-overheidspublicaties.nl/bwb/`

## Usage

Fetch only the text currently in force today (all ~22,400 active Dutch laws, decrees, ministerial regulations, treaties, and policy rules):

```sh
python3 bwb/sync.py fetch --data-dir ./data/bwb --scope current
```

Fetch the complete historical Basiswettenbestand (all ~45,000 regulations and ~149,000 historical versions, downloading currently-in-force regulations first):

```sh
python3 bwb/sync.py fetch --data-dir ./data/bwb --scope all
```

Bring an existing dump or mirror up to date (queries `dcterms.modified>=<last_sync_date>` via SRU, typically a few dozen changes per day):

```sh
python3 bwb/sync.py update --data-dir ./data/bwb
```

Verify local files against `catalog.jsonl` and live SRU counts:

```sh
python3 bwb/sync.py status --data-dir ./data/bwb
```

Both `fetch` and `update` write every file atomically (`*.tmp.*` then `os.replace`) and are safe to interrupt and rerun.

## Data Directory Layout

```text
<data-dir>/
  catalog.jsonl            # SRU metadata index (one JSON object per toestand/version)
  state.json               # Sync cursor, scope ("current" or "all"), and verified counts
  regulations/
    <BWB_ID>/              # e.g. BWBR0005290, BWBV0001000, BWBW33099
      manifest.xml         # Official KOOP manifest (versions, validity dates, SHA-512 hashes)
      <BWB_ID>.WTI         # Wettechnische informatie (metadata, relations, parliamentary dossiers)
      <BWB_ID>_<VER>.xml   # Consolidated legal text XML ("toestand", e.g. BWBR0005290_2026-12-09_0.xml)
```

Illustrations referenced from the XML (`<illustratie>` images such as traffic signs) are not downloaded; the legal text, metadata and manifests are complete.

Requests to the repository are paced at 10 a second by default (`--rate`).

If a file fails after retries, it is recorded in `errors.jsonl` and `state.json` marks `"complete": false` until a rerun fetches it. A file the source itself does not serve (a dead link or redirect loop in the repository) is recorded there as `"unavailable": true` and counted in `unavailable_at_source`; every rerun tries it again.
