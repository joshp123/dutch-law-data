"""End-to-end tests for parse/, search/, and mcp_server/."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mcp_server.server import create_server
from parse.bwb import iter_bwb_chunks, parse_bwb_file
from parse.citations import extract_citations, normalize_citation, parse_citation
from parse.cli import main as parse_cli_main
from parse.eurlex import iter_eurlex_chunks
from parse.gdprhub import iter_gdprhub_chunks, strip_wikitext
from parse.rechtspraak import iter_rechtspraak_chunks
from parse.schema import CHUNK_FIELDS, Chunk, read_chunks, write_chunks
from search.cli import main as search_cli_main
from search.embed_client import EmbedClient, Reranker, create_embedder
from search.store import LegalSearchStore

# ---------------------------------------------------------------------------
# Realistic fixtures (generic Dutch & EU legal structure, zero private data)
# ---------------------------------------------------------------------------

BWB_SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<toestand bwb-id="BWBR0005290" inwerkingtreding="2026-01-01">
  <bwb-inputbestand/>
  <wetgeving dtdversie="2.0" soort="wet" xml:lang="nl" inwerkingtredingsdatum="1992-01-01">
    <intitule>Wet van 22 november 1991, houdende vaststelling van Boek 7 van het Burgerlijk Wetboek<meta-data><brondata><publicatienr>600</publicatienr></brondata></meta-data></intitule>
    <citeertitel status="officieel">Burgerlijk Wetboek Boek 7<meta-data><brondata><publicatiejaar>1991</publicatiejaar></brondata></meta-data></citeertitel>
    <wet-besluit>
      <wettekst>
        <boek>
          <kop><label>Boek</label><nr>7</nr><titel>Bijzondere overeenkomsten</titel></kop>
          <titeldeel>
            <kop><label>Titel</label><nr>10</nr><titel>Arbeidsovereenkomst</titel></kop>
            <afdeling>
              <kop><label>Afdeling</label><nr>9</nr><titel>Einde van de arbeidsovereenkomst</titel></kop>
              <artikel label="Artikel 669">
                <kop><label>Artikel</label><nr>669</nr></kop>
                <lid>
                  <lidnr>1</lidnr>
                  <al>De werkgever kan de arbeidsovereenkomst opzeggen indien daar een redelijke grond voor is en herplaatsing binnen een redelijke termijn niet mogelijk is.</al>
                </lid>
                <lid>
                  <lidnr>3</lidnr>
                  <al>Onder een redelijke grond als bedoeld in lid 1 wordt verstaan:</al>
                  <lijst>
                    <li><li.nr>a.</li.nr><al>het vervallen van arbeidsplaatsen als gevolg van bedrijfseconomische omstandigheden;</al></li>
                    <li><li.nr>d.</li.nr><al>de ongeschiktheid van de werknemer tot het verrichten van de bedongen arbeid, anders dan ten gevolge van ziekte, met verwijzing naar <extref doc="jci1.3:c:BWBR0005289&amp;artikel=162" bwb-id="BWBR0005289">artikel 6:162 BW</extref>.</al></li>
                  </lijst>
                </lid>
                <meta-data><brondata><publicatienr>Stb.2014-216</publicatienr></brondata></meta-data>
              </artikel>
              <artikel label="Artikel 677">
                <kop><label>Artikel</label><nr>677</nr></kop>
                <lid>
                  <lidnr>1</lidnr>
                  <al>Ieder der partijen is bevoegd de arbeidsovereenkomst onverwijld op te zeggen om een dringende reden, onder onverwijlde mededeling van die reden aan de wederpartij.</al>
                </lid>
              </artikel>
            </afdeling>
          </titeldeel>
        </boek>
      </wettekst>
    </wet-besluit>
  </wetgeving>
</toestand>
"""

RECHTSPRAAK_ACTIVE_XML = """<?xml version="1.0" encoding="utf-8"?>
<open-rechtspraak>
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
           xmlns:dcterms="http://purl.org/dc/terms/"
           xmlns:bwb="bwb-dl"
           xmlns:psi="http://psi.rechtspraak.nl/"
           xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
    <rdf:Description>
      <dcterms:identifier>ECLI:NL:HR:2024:100</dcterms:identifier>
      <dcterms:language>nl</dcterms:language>
      <dcterms:creator rdfs:label="Instantie">Hoge Raad</dcterms:creator>
      <dcterms:date rdfs:label="Uitspraakdatum">2024-05-17</dcterms:date>
      <psi:zaaknummer rdfs:label="Zaaknr">23/01234</psi:zaaknummer>
      <dcterms:type>Uitspraak</dcterms:type>
      <psi:procedure>Cassatie</psi:procedure>
      <dcterms:subject>Civiel recht</dcterms:subject>
      <dcterms:references bwb:resourceIdentifier="jci1.31:c:BWBR0005290&amp;artikel=669&amp;g=2024-01-01">Burgerlijk Wetboek Boek 7 669</dcterms:references>
      <dcterms:hasVersion>
        <rdf:list>
          <rdf:li>Rechtspraak.nl</rdf:li>
          <rdf:li>NJ 2024/210</rdf:li>
        </rdf:list>
      </dcterms:hasVersion>
    </rdf:Description>
  </rdf:RDF>
  <inhoudsindicatie xmlns="http://www.rechtspraak.nl/schema/rechtspraak-1.0">
    <parablock>
      <para>Arbeidsrecht. Ontbinding op grond van art. 7:669 lid 3 BW en de herplaatsingsverplichting van de werkgever.</para>
    </parablock>
  </inhoudsindicatie>
  <uitspraak xmlns="http://www.rechtspraak.nl/schema/rechtspraak-1.0">
    <section>
      <title>3. Beoordeling van het middel</title>
      <para>3.1 Bij de toepassing van art. 7:669 lid 3 BW dient de rechter te onderzoeken of een redelijke grond bestaat en of herplaatsing binnen een redelijke termijn in de rede ligt. Zie ook art. 6:162 BW en ECLI:NL:HR:2020:500.</para>
    </section>
  </uitspraak>
</open-rechtspraak>
"""

RECHTSPRAAK_WITHDRAWN_XML = """<?xml version="1.0" encoding="utf-8"?>
<open-rechtspraak>
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
           xmlns:dcterms="http://purl.org/dc/terms/"
           xmlns:psi="http://psi.rechtspraak.nl/"
           xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
    <rdf:Description>
      <dcterms:identifier>ECLI:NL:RBAMS:2024:999</dcterms:identifier>
      <dcterms:language>nl</dcterms:language>
      <dcterms:creator rdfs:label="Instantie">Rechtbank Amsterdam</dcterms:creator>
      <dcterms:date rdfs:label="Uitspraakdatum">2024-06-01</dcterms:date>
      <dcterms:type>Uitspraak</dcterms:type>
    </rdf:Description>
  </rdf:RDF>
  <inhoudsindicatie xmlns="http://www.rechtspraak.nl/schema/rechtspraak-1.0">
    <para>Ingetrokken uitspraak over opzegging en herplaatsingsverplichting onder art. 7:669 lid 3 BW.</para>
  </inhoudsindicatie>
  <uitspraak xmlns="http://www.rechtspraak.nl/schema/rechtspraak-1.0">
    <section>
      <title>Beoordeling</title>
      <para>Deze uitspraak is later ingetrokken door de rechtbank wegens anonimisering.</para>
    </section>
  </uitspraak>
</open-rechtspraak>
"""

EURLEX_SAMPLE_HTML = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
<head>
  <title>62020CJ0123</title>
  <style>.hidden { display: none; }</style>
</head>
<body>
  <p class="sum-title-1">Judgment of the Court</p>
  <p class="C04Titre1"><b>Legal context</b></p>
  <p class="C01PointnumeroteAltN"><a name="point1">1</a>&nbsp;&nbsp;Under Article 6(1)(f) GDPR, processing of personal data is lawful only when necessary for legitimate interests.</p>
  <p class="C04Titre1"><b>Consideration of the questions referred</b></p>
  <p class="C01PointnumeroteAltN"><a name="point2">2</a>&nbsp;&nbsp;In light of ECLI:EU:C:2020:559 and Article 82 GDPR, non-material damage requires actual harm rather than a mere infringement.</p>
</body>
</html>
"""

GDPRHUB_SAMPLE_JSON = {
    "page_id": 10000,
    "title": "AP (Netherlands) - Fine on unlawful tracking",
    "url": "https://gdprhub.eu/index.php?curid=10000",
    "rev_id": 51739,
    "rev_timestamp": "2025-03-10T09:00:00Z",
    "kind": "dpa_decision",
    "metadata": {
        "jurisdiction": "Netherlands",
        "authority": "AP (Netherlands)",
        "case_number": "AP-2025-01",
        "ecli": "ECLI:NL:AP:2025:1",
        "gdpr_articles": "6,17,82",
    },
    "wikitext": (
        "{{DPAdecisionBOX\n"
        "|Jurisdiction=Netherlands\n"
        "|DPA_With_Country=AP (Netherlands)\n"
        "|Date_Decided=15.02.2025\n"
        "}}\n"
        "The Dutch DPA imposed an administrative fine for processing personal data without a legal basis under [[Article 6 GDPR|Article 6(1) GDPR]].<ref>Original press release</ref>\n\n"
        "== Holding ==\n"
        "The authority held that consent must be freely given and specific, citing '''Article 6(1)(a) GDPR''' and 62020CJ0123.\n"
        "[[Category:Netherlands]]\n"
    ),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeEmbedder(EmbedClient):
    """Deterministic 4-dimensional embedder for offline vector/hybrid tests."""

    def embed_query(self, text: str) -> list[float]:
        low = text.lower()
        return [
            1.0 if ("arbeids" in low or "ontslag" in low or "herplaatsing" in low) else 0.05,
            1.0 if ("gdpr" in low or "personal data" in low or "consent" in low or "avg" in low) else 0.05,
            1.0 if ("damage" in low or "harm" in low or "legitimate" in low) else 0.05,
            0.1,
        ]


class _ReverseReranker(Reranker):
    def rerank(self, query: str, results: list[dict[str, Any]], *, top_k: int) -> list[dict[str, Any]]:
        out = []
        for idx, item in enumerate(reversed(results)):
            copy = dict(item)
            copy["rerank_score"] = float(len(results) - idx)
            out.append(copy)
        return out[:top_k]


def _build_fixture_corpora(tmp_path: Path, *, soft_revoke_schema: bool = True) -> dict[str, Path]:
    # BWB
    bwb_dir = tmp_path / "bwb"
    reg_dir = bwb_dir / "regulations" / "BWBR0005290"
    reg_dir.mkdir(parents=True)
    (reg_dir / "BWBR0005290_2026-01-01_0.xml").write_text(BWB_SAMPLE_XML, encoding="utf-8")
    (bwb_dir / "catalog.jsonl").write_text(
        json.dumps(
            {
                "bwb_id": "BWBR0005290",
                "xml_filename": "BWBR0005290_2026-01-01_0.xml",
                "title": "Burgerlijk Wetboek Boek 7",
                "language": "nl",
                "valid_from": "2026-01-01",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Rechtspraak
    rs_dir = tmp_path / "rechtspraak"
    rs_xml = rs_dir / "xml" / "2024"
    rs_xml.mkdir(parents=True)
    (rs_xml / "ECLI_NL_HR_2024_100.xml").write_text(RECHTSPRAAK_ACTIVE_XML, encoding="utf-8")
    (rs_xml / "ECLI_NL_RBAMS_2024_999.xml").write_text(RECHTSPRAAK_WITHDRAWN_XML, encoding="utf-8")
    con = sqlite3.connect(rs_dir / "index.sqlite")
    if soft_revoke_schema:
        con.execute(
            "CREATE TABLE decisions (ecli TEXT PRIMARY KEY, updated TEXT, status TEXT DEFAULT 'active', withdrawn_at TEXT)"
        )
        con.execute(
            "INSERT INTO decisions VALUES (?, ?, ?, ?)",
            ("ECLI:NL:HR:2024:100", "2024-05-18", "active", ""),
        )
        con.execute(
            "INSERT INTO decisions VALUES (?, ?, ?, ?)",
            ("ECLI:NL:RBAMS:2024:999", "2024-06-02", "withdrawn", "2026-12-10T09:00:00Z"),
        )
    else:
        # 2026-12-10 dump schema without status column
        con.execute("CREATE TABLE decisions (ecli TEXT PRIMARY KEY, updated TEXT NOT NULL)")
        con.execute("INSERT INTO decisions VALUES (?, ?)", ("ECLI:NL:HR:2024:100", "2024-05-18"))
        con.execute("INSERT INTO decisions VALUES (?, ?)", ("ECLI:NL:RBAMS:2024:999", "2024-06-02"))
    con.commit()
    con.close()

    # EUR-Lex
    el_dir = tmp_path / "eurlex"
    el_cases = el_dir / "cases" / "2020"
    el_cases.mkdir(parents=True)
    (el_cases / "62020CJ0123.html").write_text(EURLEX_SAMPLE_HTML, encoding="utf-8")
    con = sqlite3.connect(el_dir / "index.sqlite")
    con.execute(
        """
        CREATE TABLE cases (
            celex TEXT PRIMARY KEY, ecli TEXT, court TEXT, doc_type TEXT,
            resource_type TEXT, decision_date TEXT, origin_country TEXT,
            content_lang TEXT, file_path TEXT, status TEXT
        )
        """
    )
    con.execute(
        "INSERT INTO cases VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "62020CJ0123",
            "ECLI:EU:C:2021:456",
            "CJEU",
            "CJ",
            "JUDG",
            "2021-06-15",
            "NLD",
            "eng",
            "cases/2020/62020CJ0123.html",
            "ok",
        ),
    )
    con.commit()
    con.close()

    # GDPRhub
    gh_dir = tmp_path / "gdprhub"
    gh_pages = gh_dir / "pages" / "00"
    gh_pages.mkdir(parents=True)
    (gh_pages / "10000.json").write_text(json.dumps(GDPRHUB_SAMPLE_JSON), encoding="utf-8")

    return {"bwb": bwb_dir, "rechtspraak": rs_dir, "eurlex": el_dir, "gdprhub": gh_dir}


# ---------------------------------------------------------------------------
# 1. Citations & Schema Tests
# ---------------------------------------------------------------------------

def test_citations_extraction_and_parsing():
    text = (
        "Zie art. 7:669 lid 3 BW, artikel 1:3 Awb, art. 287 Sr, art. 359 Sv, "
        "art. 21 Rv, art. 120 Gw, art. 1 Fw, art. 25 WOR, Article 6(1)(f) GDPR, "
        "artikel 82 AVG, BWBR0005290, ECLI:NL:HR:2024:100 en 62020CJ0123."
    )
    cites = extract_citations(text)
    for expected in [
        "BW-7:669",
        "Awb-1:3",
        "Sr-287",
        "Sv-359",
        "Rv-21",
        "Gw-120",
        "Fw-1",
        "WOR-25",
        "AVG-6",
        "AVG-82",
        "BWBR0005290",
        "ECLI:NL:HR:2024:100",
        "62020CJ0123",
    ]:
        assert expected in cites

    p_bw = parse_citation("art. 7:669 lid 3 BW")
    assert p_bw.kind == "bwb_article"
    assert p_bw.normalized == "BW-7:669"
    assert p_bw.bwb_id == "BWBR0005290"
    assert p_bw.article_number == "669"
    assert p_bw.lid_number == 3

    p_jci = parse_citation("jci1.31:c:BWBR0005290&artikel=669&g=2025-01-01")
    assert p_jci.normalized == "BW-7:669"
    assert p_jci.bwb_id == "BWBR0005290"
    assert p_jci.article_number == "669"

    assert normalize_citation("Article 17 GDPR") == "AVG-17"
    assert normalize_citation("ECLI:EU:C:2021:456") == "ECLI:EU:C:2021:456"


def test_schema_jsonl_and_parquet_roundtrip(tmp_path: Path):
    chunks = [
        Chunk(
            chunk_id="BWBR0005290:art:669",
            doc_id="BWBR0005290",
            source="bwb",
            doc_type="legislation",
            status="active",
            date="2026-01-01",
            title="Burgerlijk Wetboek Boek 7",
            section_type="article",
            section_title="Boek 7 > Titel 10",
            text="Burgerlijk Wetboek Boek 7 — Artikel 7:669\nRedelijke grond",
            raw_text="Redelijke grond",
            language="nl",
            bwb_id="BWBR0005290",
            article_number="669",
            lid_number=0,
            jurisdiction="NL",
            citations=["BW-7:669", "BWBR0005290"],
        )
    ]

    jsonl_path = tmp_path / "chunks.jsonl"
    assert write_chunks(chunks, jsonl_path) == 1
    loaded_jsonl = list(read_chunks(jsonl_path))
    assert loaded_jsonl == chunks

    pq_path = tmp_path / "chunks.parquet"
    assert write_chunks(chunks, pq_path) == 1
    loaded_pq = list(read_chunks(pq_path))
    assert loaded_pq == chunks
    assert tuple(loaded_pq[0].to_dict().keys()) == CHUNK_FIELDS


# ---------------------------------------------------------------------------
# 2. Parser Tests (BWB, Rechtspraak, EUR-Lex, GDPRhub, CLI)
# ---------------------------------------------------------------------------

def test_bwb_parser_hierarchy_metadata_stripping_and_lid_split(tmp_path: Path):
    corpora = _build_fixture_corpora(tmp_path)
    chunks = list(iter_bwb_chunks(corpora["bwb"]))
    assert len(chunks) == 2

    art669 = next(c for c in chunks if c.article_number == "669")
    assert art669.bwb_id == "BWBR0005290"
    assert art669.title == "Burgerlijk Wetboek Boek 7"
    assert "Stb.2014-216" not in art669.raw_text  # <meta-data> stripped
    assert "1991" not in art669.title
    assert "Boek 7 Bijzondere overeenkomsten" in art669.section_title
    assert "BW-6:162" in art669.citations
    assert "BWBR0005289" in art669.citations
    assert "BW-7:669" in art669.citations

    # Long-article lid splitting when max_chars is tight
    xml_path = corpora["bwb"] / "regulations" / "BWBR0005290" / "BWBR0005290_2026-01-01_0.xml"
    split_chunks = parse_bwb_file(xml_path, max_chars=200)
    art669_lids = [c for c in split_chunks if c.article_number == "669"]
    assert {c.lid_number for c in art669_lids} == {1, 3}


def test_rechtspraak_parser_both_sqlite_schemas(tmp_path: Path):
    # Soft-revoke schema (status + withdrawn_at)
    corpora = _build_fixture_corpora(tmp_path / "soft", soft_revoke_schema=True)
    chunks = list(iter_rechtspraak_chunks(corpora["rechtspraak"]))
    active_chunks = [c for c in chunks if c.ecli == "ECLI:NL:HR:2024:100"]
    withdrawn_chunks = [c for c in chunks if c.ecli == "ECLI:NL:RBAMS:2024:999"]

    assert len(active_chunks) == 2  # summary + 1 section
    assert all(c.status == "active" for c in active_chunks)
    assert active_chunks[0].court == "Hoge Raad"
    assert active_chunks[0].court_level == "supreme"
    assert "BW-7:669" in active_chunks[0].citations
    assert "NJ 2024/210" in active_chunks[0].text

    assert len(withdrawn_chunks) == 2
    assert all(c.status == "withdrawn" for c in withdrawn_chunks)
    assert all(c.withdrawn_at == "2026-12-10T09:00:00Z" for c in withdrawn_chunks)

    # Legacy 2026-12-10 schema (no status column)
    legacy = _build_fixture_corpora(tmp_path / "legacy", soft_revoke_schema=False)
    legacy_chunks = list(iter_rechtspraak_chunks(legacy["rechtspraak"]))
    assert len(legacy_chunks) == 4
    assert all(c.status == "active" and c.withdrawn_at == "" for c in legacy_chunks)


def test_eurlex_and_gdprhub_parsers_and_parse_cli(tmp_path: Path):
    corpora = _build_fixture_corpora(tmp_path)

    el_chunks = list(iter_eurlex_chunks(corpora["eurlex"]))
    assert len(el_chunks) >= 1
    assert el_chunks[0].celex == "62020CJ0123"
    assert el_chunks[0].ecli == "ECLI:EU:C:2021:456"
    assert el_chunks[0].court == "CJEU"
    assert el_chunks[0].court_level == "eu_supreme"
    assert el_chunks[0].language == "en"
    assert "AVG-6" in el_chunks[0].citations
    assert "AVG-82" in el_chunks[0].citations

    gh_chunks = list(iter_gdprhub_chunks(corpora["gdprhub"]))
    assert len(gh_chunks) == 2  # intro + Holding
    assert gh_chunks[0].jurisdiction == "Netherlands"
    assert gh_chunks[0].court == "AP (Netherlands)"
    assert gh_chunks[0].court_level == "dpa"
    assert gh_chunks[0].ecli == "ECLI:NL:AP:2025:1"
    assert gh_chunks[0].date == "2025-02-15"
    assert "{{" not in gh_chunks[0].raw_text
    assert "[[" not in gh_chunks[0].raw_text
    assert "AVG-6" in gh_chunks[0].citations
    assert "62020CJ0123" in gh_chunks[1].citations

    # Verify parse.cli 'all' mode -> Parquet
    out_pq = tmp_path / "all_chunks.parquet"
    rc = parse_cli_main(["all", "--data-dir", str(tmp_path), "--out", str(out_pq)])
    assert rc == 0
    all_loaded = list(read_chunks(out_pq))
    assert {c.source for c in all_loaded} == {"bwb", "rechtspraak", "eurlex", "gdprhub"}


def test_strip_wikitext_removes_nested_templates_and_tables():
    wt = (
        "{{Outer|a={{Inner|x=1}}}}\n"
        "{| class='wikitable'\n| cell\n|}\n"
        "Plain [[Target|Visible Label]] and '''bold''' text.\n"
        "== Section One ==\n"
        "* Bullet item\n"
    )
    sections = strip_wikitext(wt)
    assert sections[0] == ("", "Plain Visible Label and bold text.")
    assert sections[1] == ("Section One", "- Bullet item")


# ---------------------------------------------------------------------------
# 3. Search Store (FTS5, Exact Lookup, Citations, Withdrawn, USearch Hybrid)
# ---------------------------------------------------------------------------

def test_search_store_fts_lookup_citations_and_withdrawn_filtering(tmp_path: Path):
    corpora = _build_fixture_corpora(tmp_path)
    out_jsonl = tmp_path / "corpus.jsonl"
    assert parse_cli_main(["all", "--data-dir", str(tmp_path), "--out", str(out_jsonl)]) == 0

    db_path = tmp_path / "legal.sqlite"
    assert search_cli_main(["index", "--db", str(db_path), str(out_jsonl)]) == 0

    with LegalSearchStore(db_path, read_only=True) as store:
        # FTS5-only mode (no embeddings, no vectors)
        assert not store.has_vectors()

        # Search legislation with punctuation-heavy legal query
        leg_hits = store.search("redelijke grond (art. 7:669 lid 3 BW)", source="bwb")
        assert leg_hits
        assert leg_hits[0]["bwb_id"] == "BWBR0005290"
        assert leg_hits[0]["article_number"] == "669"
        assert leg_hits[0]["search_mode"] == "fts"

        # Withdrawn filtering: default excludes ECLI:NL:RBAMS:2024:999
        case_hits_default = store.search("herplaatsingsverplichting", source="rechtspraak")
        eclis_default = {h["ecli"] for h in case_hits_default}
        assert "ECLI:NL:HR:2024:100" in eclis_default
        assert "ECLI:NL:RBAMS:2024:999" not in eclis_default

        # include_withdrawn=True surfaces the withdrawn decision with metadata
        case_hits_all = store.search(
            "herplaatsingsverplichting", source="rechtspraak", include_withdrawn=True
        )
        by_ecli = {h["ecli"]: h for h in case_hits_all}
        assert "ECLI:NL:RBAMS:2024:999" in by_ecli
        assert by_ecli["ECLI:NL:RBAMS:2024:999"]["status"] == "withdrawn"
        assert by_ecli["ECLI:NL:RBAMS:2024:999"]["withdrawn_at"] == "2026-12-10T09:00:00Z"

        # Exact article lookup (BWB ID, book:art notation, and code shorthand)
        a1 = store.get_article("BWBR0005290", "669")
        a2 = store.get_article("BWBR0005290", "7:669")
        a3 = store.get_article("BW-7", "669")
        assert len(a1) == 1 and a1[0]["chunk_id"] == a2[0]["chunk_id"] == a3[0]["chunk_id"]

        # Exact case lookups across all 3 case sources
        assert store.get_case("ECLI:NL:HR:2024:100")["court"] == "Hoge Raad"
        assert store.get_case("62020CJ0123")["ecli"] == "ECLI:EU:C:2021:456"
        assert store.get_case("ECLI:EU:C:2021:456")["celex"] == "62020CJ0123"
        assert store.get_case("10000")["doc_id"] == "gdprhub:10000"
        assert store.get_case("gdprhub:10000")["court"] == "AP (Netherlands)"
        # Direct lookup of withdrawn case still returns it with withdrawn status visible
        w_case = store.get_case("ECLI:NL:RBAMS:2024:999")
        assert w_case is not None and w_case["status"] == "withdrawn"

        # Citation resolution: art. 7:669 lid 3 BW -> target article + active citing case (not withdrawn)
        resolved = store.resolve_citation("art. 7:669 lid 3 BW")
        assert resolved["normalized"] == "BW-7:669"
        assert len(resolved["target_articles"]) == 1
        citing_eclis = {c["ecli"] for c in resolved["citing_chunks"]}
        assert "ECLI:NL:HR:2024:100" in citing_eclis
        assert "ECLI:NL:RBAMS:2024:999" not in citing_eclis

        # Stats
        st = store.stats()
        assert st["total_docs"] == 5
        assert st["by_status"]["withdrawn"] == 2
        assert st["vectors"]["available"] is False

    # Verify CLI query/lookup/stats exit cleanly
    assert search_cli_main(["stats", "--db", str(db_path), "--json"]) == 0
    assert search_cli_main(["query", "--db", str(db_path), "redelijke grond", "--json"]) == 0
    assert search_cli_main(["lookup", "--db", str(db_path), "--citation", "art. 7:669 BW"]) == 0


def test_usearch_vectors_hybrid_rrf_and_reranker(tmp_path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    corpora = _build_fixture_corpora(tmp_path)
    out_pq = tmp_path / "corpus.parquet"
    assert parse_cli_main(["all", "--data-dir", str(tmp_path), "--out", str(out_pq)]) == 0

    db_path = tmp_path / "legal.sqlite"
    embedder = _FakeEmbedder()

    with LegalSearchStore(db_path) as store:
        store.index_file(out_pq)
        all_chunks = list(read_chunks(out_pq))

        # Write embedding Parquet in the exact format produced by embed/worker.py
        emb_path = tmp_path / "embeddings.parquet"
        table = pa.table(
            {
                "chunk_id": [c.chunk_id for c in all_chunks],
                "embedding": [embedder.embed_query(c.text) for c in all_chunks],
            }
        )
        pq.write_table(table, emb_path)

        added = store.add_vectors([emb_path], model_name="fake-4d")
        assert added == len(all_chunks)

    # Re-open read-only with memory-mapped USearch + embedder
    with LegalSearchStore(db_path, embedder=embedder, read_only=True) as store:
        assert store.has_vectors()
        st = store.stats()
        assert st["vectors"]["available"] is True
        assert st["vectors"]["ndim"] == 4
        assert st["vectors"]["count"] == len(all_chunks)

        # Pure vector search respects withdrawn filter
        vec_default = store.search("herplaatsing ontslag", source="rechtspraak", mode="vector")
        assert all(r["status"] != "withdrawn" for r in vec_default)

        vec_all = store.search(
            "herplaatsing ontslag", source="rechtspraak", mode="vector", include_withdrawn=True
        )
        assert any(r["status"] == "withdrawn" for r in vec_all)

        # Auto mode upgrades to hybrid RRF when vectors + embedder are present
        hybrid = store.search("personal data consent GDPR", mode="auto", limit=5)
        assert hybrid
        assert hybrid[0]["search_mode"] == "hybrid"
        assert "vector_rank" in hybrid[0]

    # Reranker hook reorders candidates
    with LegalSearchStore(
        db_path, embedder=embedder, reranker=_ReverseReranker(), read_only=True
    ) as store:
        reranked = store.search("personal data consent GDPR", mode="hybrid", limit=3)
        assert len(reranked) == 3
        assert reranked[0]["rerank_score"] > reranked[-1]["rerank_score"]

    assert create_embedder("none") is None


# ---------------------------------------------------------------------------
# 4. MCP Server End-to-End Tests
# ---------------------------------------------------------------------------

def test_mcp_server_tools_end_to_end(tmp_path: Path):
    corpora = _build_fixture_corpora(tmp_path)
    out_jsonl = tmp_path / "corpus.jsonl"
    assert parse_cli_main(["all", "--data-dir", str(tmp_path), "--out", str(out_jsonl)]) == 0

    db_path = tmp_path / "legal.sqlite"
    with LegalSearchStore(db_path) as store:
        store.index_file(out_jsonl)

    async def _run_mcp_checks() -> None:
        with LegalSearchStore(db_path, read_only=True) as store:
            server = create_server(store)
            tools = await server.list_tools()
            tool_names = {t.name for t in tools}
            assert tool_names == {
                "search_legislation",
                "search_cases",
                "get_article",
                "get_case",
                "resolve_citation",
                "corpus_stats",
            }

            async def call_json(name: str, args: dict[str, Any]) -> dict[str, Any]:
                res = await server.call_tool(name, args)
                # Support both mcp 2.x CallToolResult and mcp 1.x tuple/list returns.
                if hasattr(res, "structuredContent") and res.structuredContent is not None:
                    return dict(res.structuredContent)
                if hasattr(res, "structured_content") and res.structured_content is not None:
                    return dict(res.structured_content)
                content = res.content if hasattr(res, "content") else res
                if isinstance(content, tuple):
                    content = content[0]
                return json.loads(content[0].text)

            leg = await call_json("search_legislation", {"query": "redelijke grond", "bwb_id": "BW-7"})
            assert leg["count"] >= 1
            assert leg["results"][0]["bwb_id"] == "BWBR0005290"

            cases_default = await call_json(
                "search_cases", {"query": "herplaatsingsverplichting", "source": "rechtspraak"}
            )
            assert all(r["status"] != "withdrawn" for r in cases_default["results"])

            cases_withdrawn = await call_json(
                "search_cases",
                {
                    "query": "herplaatsingsverplichting",
                    "source": "rechtspraak",
                    "include_withdrawn": True,
                },
            )
            assert any(r["status"] == "withdrawn" for r in cases_withdrawn["results"])

            art = await call_json("get_article", {"bwb_id": "BWBR0005290", "article_number": "669"})
            assert art["found"] is True
            assert "redelijke grond" in art["chunks"][0]["raw_text"]

            case = await call_json("get_case", {"doc_id": "ECLI:NL:HR:2024:100"})
            assert case["found"] is True
            assert case["case"]["court"] == "Hoge Raad"

            cit = await call_json("resolve_citation", {"citation": "art. 7:669 lid 3 BW"})
            assert cit["normalized"] == "BW-7:669"
            assert len(cit["target_articles"]) == 1

            stats = await call_json("corpus_stats", {})
            assert stats["total_docs"] == 5

    asyncio.run(_run_mcp_checks())
