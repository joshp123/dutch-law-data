# dutch-law-data

Ready-made dumps of Dutch and EU legal source data, and the scripts that built them.

The official sources are open, but getting a complete copy is slow. Dutch case law has no bulk download and a limit of 10 requests a second. The complete legislation set needs a request form and a wait. These dumps save you that. The scripts rebuild a dump from the official source from nothing, or bring a copy you already have up to date.

## What is here

| Dump | Source | Contents | Licence |
|---|---|---|---|
| `bwb-current` | [Basiswettenbestand](https://wetten.overheid.nl) | Every Dutch regulation in force on the dump date: the consolidated text as XML, with its metadata and manifest | CC0 |
| `bwb` | Basiswettenbestand | The same, plus every historical version and every repealed regulation | CC0 |
| `rechtspraak` | [Rechtspraak open data](https://www.rechtspraak.nl/uitspraken/open-data) | Every published Dutch court decision with full text, as XML | Public domain |
| `eurlex` | [EU Publications Office](https://publications.europa.eu) | Decisions and opinions of the EU courts since 1954, as HTML | Free reuse with acknowledgement of the source |

Each dump is a [release](../../releases) named `<dump>-<date>`. Exact counts, the date the data was read from the source, and checksums are in the release's `manifest.json`.

## Get a dump

```sh
gh release download bwb-current-2026-12-09 --repo joshp123/dutch-law-data
shasum -a 256 -c bwb-current-2026-12-09.sha256      # sha256sum -c on Linux
tar -xzf bwb-current-2026-12-09.tar.gz
```

Large dumps come in parts of under 2 GB:

```sh
cat rechtspraak-2026-12-10.tar.gz.part* | tar -xzf -
```

## Keep it current

An unpacked dump is the working directory of its script. Each script uses only the Python standard library.

```sh
python3 bwb/sync.py update --data-dir ./bwb-current
python3 rechtspraak/sync.py update --data-dir ./rechtspraak
python3 eurlex/sync.py update --data-dir ./eurlex
```

`update` fetches what changed at the source since the copy was made. For case law that includes removing decisions the courts have withdrawn and replacing ones they have corrected, so run it before you rely on or republish the data.

To build a copy from nothing, use `fetch` instead of `update`. Both can be interrupted and rerun. `status` compares a copy with what the source reports.

## What is not here

- Illustrations referenced from legislation (traffic signs and the like). The text and metadata are complete.
- About 220 withdrawn regulations for which the Basiswettenbestand holds a metadata record but no text.
- A handful of files the official repository itself fails to serve. Each dump lists them in `errors.jsonl`.
- EU court decisions that the Publications Office holds without a digital text, mostly General Court decisions of 2010 to 2017.
- Court decisions that are registered but were never published with a text.
- EU legislation.
