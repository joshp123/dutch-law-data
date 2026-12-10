"""Rechtspraak Open Data XML parser using Python stdlib xml.etree.ElementTree."""

from __future__ import annotations

import re
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

from .citations import extract_citations
from .schema import Chunk

NS = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "dcterms": "http://purl.org/dc/terms/",
    "psi": "http://psi.rechtspraak.nl/",
    "bwb": "bwb-dl",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "rs": "http://www.rechtspraak.nl/schema/rechtspraak-1.0",
}

BWB_RES_ATTR = "{bwb-dl}resourceIdentifier"
RDFS_LABEL_ATTR = "{http://www.w3.org/2000/01/rdf-schema#}label"

_WS_RE = re.compile(r"[ \t\r\f\v]+")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _clean_text(text: str) -> str:
    return _WS_RE.sub(" ", text.replace("\xa0", " ")).strip()


def _element_text(el: ET.Element) -> str:
    return _clean_text(" ".join(el.itertext()))


def infer_court_level(ecli: str, court: str = "") -> str:
    """Classify Dutch court level from ECLI court code or court name."""
    parts = ecli.upper().split(":")
    code = parts[2] if len(parts) >= 3 else ""
    if code in {"HR", "PHR"}:
        return "supreme"
    if code in {"RVS", "CRVB", "CBB"}:
        return "highest_administrative"
    if code.startswith("GH"):
        return "appellate"
    if code.startswith("RB"):
        return "district"
    if code.startswith("T") or "tucht" in court.lower():
        return "disciplinary"
    low = court.lower()
    if "hoge raad" in low:
        return "supreme"
    if "gerechtshof" in low:
        return "appellate"
    if "rechtbank" in low:
        return "district"
    return "other" if (code or court) else ""


def load_rechtspraak_status_map(data_dir: str | Path) -> dict[str, tuple[str, str]]:
    """Read ecli -> (status, withdrawn_at) from index.sqlite.

    Supports both the 2026-12-10 schema (no status column) and the soft-revoke
    schema (status='active'|'withdrawn', withdrawn_at ISO timestamp).
    """
    db_path = Path(data_dir) / "index.sqlite"
    if not db_path.exists():
        return {}
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cols = {row[1] for row in con.execute("PRAGMA table_info(decisions)").fetchall()}
        if "status" not in cols:
            return {}
        has_withdrawn_at = "withdrawn_at" in cols
        query = (
            "SELECT ecli, status, COALESCE(withdrawn_at, '') FROM decisions"
            if has_withdrawn_at
            else "SELECT ecli, status, '' FROM decisions"
        )
        return {
            str(ecli): (str(status or "active"), str(withdrawn_at or ""))
            for ecli, status, withdrawn_at in con.execute(query)
        }
    except sqlite3.Error:
        return {}
    finally:
        con.close()


def _extract_paragraphs(container: ET.Element) -> list[str]:
    """Extract clean paragraphs from an element without duplicating nested blocks."""
    paras: list[str] = []

    def walk(node: ET.Element) -> None:
        tag = _local(node.tag)
        if tag in {"inlinemediaobject", "mediaobject", "imagedata", "imageobject"}:
            return
        if tag in {"para", "bridgehead"}:
            txt = _element_text(node)
            if txt:
                paras.append(txt)
            return
        if tag == "title":
            return
        if tag in {"itemizedlist", "orderedlist"}:
            for item in node:
                if _local(item.tag) == "listitem":
                    txt = _element_text(item)
                    if txt:
                        paras.append(f"- {txt}")
            return
        for child in node:
            walk(child)

    walk(container)
    return paras


def _group_paragraphs(paras: list[str], max_chars: int) -> list[str]:
    if not paras:
        return []
    out: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for p in paras:
        if len(p) > max_chars:
            if buf:
                out.append("\n\n".join(buf))
                buf = []
                buf_len = 0
            start = 0
            while start < len(p):
                end = min(start + max_chars, len(p))
                if end < len(p):
                    cut = p.rfind(". ", start + max_chars // 2, end)
                    if cut == -1:
                        cut = p.rfind(" ", start + max_chars // 2, end)
                    if cut > start:
                        end = cut + 1
                out.append(p[start:end].strip())
                start = end
            continue
        add_len = len(p) + (2 if buf else 0)
        if buf and buf_len + add_len > max_chars:
            out.append("\n\n".join(buf))
            buf = [p]
            buf_len = len(p)
        else:
            buf.append(p)
            buf_len += add_len

    if buf:
        out.append("\n\n".join(buf))
    return out


def parse_rechtspraak_file(
    xml_path: str | Path,
    *,
    status: str = "active",
    withdrawn_at: str = "",
    max_chars: int = 4000,
) -> list[Chunk]:
    """Parse a single Rechtspraak XML decision into summary and section Chunks."""
    path = Path(xml_path)
    tree = ET.parse(path)
    root = tree.getroot()

    # Locate primary RDF description (the one without rdf:about or containing ECLI identifier).
    ecli = ""
    court = ""
    date = ""
    issued = ""
    language = "nl"
    decision_kind = ""
    case_numbers: list[str] = []
    subjects: list[str] = []
    procedures: list[str] = []
    publications: list[str] = []
    rdf_citations: set[str] = set()

    for desc in root.findall(".//rdf:Description", NS):
        ident = (desc.findtext("dcterms:identifier", namespaces=NS) or "").strip()
        if ident.startswith("ECLI:") and not ecli:
            ecli = ident

        creator = (desc.findtext("dcterms:creator", namespaces=NS) or "").strip()
        if creator and not court:
            court = creator

        for d_el in desc.findall("dcterms:date", NS):
            val = (d_el.text or "").strip()
            if not val:
                continue
            label = (d_el.attrib.get(RDFS_LABEL_ATTR) or "").lower()
            if "uitspraak" in label or not date:
                date = val[:10]

        iss = (desc.findtext("dcterms:issued", namespaces=NS) or "").strip()
        if iss and not issued:
            issued = iss[:10]

        lang = (desc.findtext("dcterms:language", namespaces=NS) or "").strip().lower()
        if lang:
            language = lang

        dtype = (desc.findtext("dcterms:type", namespaces=NS) or "").strip()
        if dtype and not decision_kind:
            decision_kind = dtype

        for el in desc.findall("psi:zaaknummer", NS):
            if el.text and el.text.strip():
                case_numbers.append(el.text.strip())

        for el in desc.findall("dcterms:subject", NS):
            if el.text and el.text.strip():
                subjects.append(el.text.strip())

        for el in desc.findall("psi:procedure", NS):
            if el.text and el.text.strip():
                procedures.append(el.text.strip())

        for el in desc.findall("dcterms:hasVersion//rdf:li", NS):
            if el.text and el.text.strip():
                publications.append(el.text.strip())

        for el in desc.findall("dcterms:references", NS):
            res_id = el.attrib.get(BWB_RES_ATTR, "")
            if res_id:
                rdf_citations.update(extract_citations(res_id))
            if el.text:
                rdf_citations.update(extract_citations(el.text))

        for el in desc.findall("dcterms:relation", NS):
            if el.text:
                rdf_citations.update(extract_citations(el.text))

    if not ecli:
        ecli = path.stem.replace("_", ":")

    date = date or issued
    court_level = infer_court_level(ecli, court)

    title_parts = [ecli]
    if court:
        title_parts.append(court)
    if date:
        title_parts.append(date)
    if case_numbers:
        title_parts.append(f"zaaknr. {', '.join(dict.fromkeys(case_numbers))}")
    title = " — ".join(title_parts)

    meta_header_lines = [title]
    meta_bits: list[str] = []
    if decision_kind:
        meta_bits.append(decision_kind)
    if subjects:
        meta_bits.append(f"Rechtsgebied: {', '.join(dict.fromkeys(subjects))}")
    if procedures:
        meta_bits.append(f"Procedure: {', '.join(dict.fromkeys(procedures))}")
    if publications:
        pub_filtered = [p for p in dict.fromkeys(publications) if p != "Rechtspraak.nl"]
        if pub_filtered:
            meta_bits.append(f"Vindplaatsen: {', '.join(pub_filtered[:5])}")
    if meta_bits:
        meta_header_lines.append(" | ".join(meta_bits))
    base_header = "\n".join(meta_header_lines)

    chunks: list[Chunk] = []

    # 1. Summary (<inhoudsindicatie>)
    inhoud = root.find("rs:inhoudsindicatie", NS)
    if inhoud is None:
        for child in root:
            if _local(child.tag) == "inhoudsindicatie":
                inhoud = child
                break
    if inhoud is not None:
        summary_paras = _extract_paragraphs(inhoud)
        summary_raw = "\n\n".join(summary_paras).strip()
        if summary_raw and summary_raw != "-":
            cites = sorted(rdf_citations | set(extract_citations(summary_raw)))
            chunks.append(
                Chunk(
                    chunk_id=f"{ecli}:summary",
                    doc_id=ecli,
                    source="rechtspraak",
                    doc_type="case",
                    status=status,
                    withdrawn_at=withdrawn_at,
                    date=date,
                    title=title,
                    section_type="summary",
                    section_title="Inhoudsindicatie",
                    text=f"{base_header}\nInhoudsindicatie\n{summary_raw}",
                    raw_text=summary_raw,
                    language=language,
                    court=court,
                    court_level=court_level,
                    ecli=ecli,
                    jurisdiction="NL",
                    citations=cites,
                )
            )

    # 2. Body (<uitspraak> or <conclusie>)
    body_el = None
    body_kind = "section"
    for child in root:
        tag = _local(child.tag)
        if tag in {"uitspraak", "conclusie"}:
            body_el = child
            body_kind = "opinion" if tag == "conclusie" else "section"
            break

    if body_el is None:
        return chunks

    sections: list[tuple[str, list[str]]] = []

    # Collect info block if present and informative, then each <section>.
    direct_sections = [c for c in body_el if _local(c.tag) == "section"]
    if direct_sections:
        for sec in direct_sections:
            sec_title = ""
            for sub in sec:
                if _local(sub.tag) == "title":
                    sec_title = _element_text(sub)
                    break
            paras = _extract_paragraphs(sec)
            if paras:
                sections.append((sec_title, paras))
    else:
        paras = _extract_paragraphs(body_el)
        if paras:
            sections.append(("", paras))

    # Merge tiny adjacent untitled/short sections or split large sections cleanly.
    sec_counter = 0
    for sec_title, paras in sections:
        for part in _group_paragraphs(paras, max_chars):
            sec_counter += 1
            cites = sorted(rdf_citations | set(extract_citations(part)))
            ctx_prefix = f"{base_header}\n{sec_title}\n" if sec_title else f"{base_header}\n"
            chunks.append(
                Chunk(
                    chunk_id=f"{ecli}:s{sec_counter}",
                    doc_id=ecli,
                    source="rechtspraak",
                    doc_type="case",
                    status=status,
                    withdrawn_at=withdrawn_at,
                    date=date,
                    title=title,
                    section_type=body_kind,
                    section_title=sec_title,
                    text=f"{ctx_prefix}{part}",
                    raw_text=part,
                    language=language,
                    court=court,
                    court_level=court_level,
                    ecli=ecli,
                    jurisdiction="NL",
                    citations=cites,
                )
            )

    return chunks


def _iter_xml_files(root_dir: Path) -> Iterator[Path]:
    """Yield XML files lazily in deterministic sorted directory order."""
    base = root_dir / "xml" if (root_dir / "xml").is_dir() else root_dir
    entries = sorted(base.iterdir())
    for entry in entries:
        if entry.is_file() and entry.suffix.lower() == ".xml":
            yield entry
        elif entry.is_dir():
            for child in sorted(entry.iterdir()):
                if child.is_file() and child.suffix.lower() == ".xml":
                    yield child


def iter_rechtspraak_chunks(
    data_dir: str | Path,
    *,
    limit: int | None = None,
    max_chars: int = 4000,
) -> Iterator[Chunk]:
    """Iterate Chunks across Rechtspraak XML decisions in data_dir."""
    root_dir = Path(data_dir)
    status_map = load_rechtspraak_status_map(root_dir)
    seen = 0

    for xml_path in _iter_xml_files(root_dir):
        if limit is not None and seen >= limit:
            break
        seen += 1
        ecli_guess = xml_path.stem.replace("_", ":")
        status, withdrawn_at = status_map.get(ecli_guess, ("active", ""))
        try:
            chunks = parse_rechtspraak_file(
                xml_path,
                status=status,
                withdrawn_at=withdrawn_at,
                max_chars=max_chars,
            )
        except ET.ParseError:
            continue
        yield from chunks
