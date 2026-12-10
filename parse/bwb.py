"""BWB (Basiswettenbestand) XML parser using Python stdlib xml.etree.ElementTree."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterator

from .citations import BWB_TO_BW_BOOK, extract_citations, normalize_bwb_article_key
from .schema import Chunk

XML_LANG_ATTR = "{http://www.w3.org/XML/1998/namespace}lang"

SKIP_TAGS = frozenset(
    {
        "meta-data",
        "brondata",
        "wijziging",
        "bwb-inputbestand",
        "bwb-wijzigingen",
        "redactionele-correcties",
        "plaatje",
        "illustratie",
    }
)

HIERARCHY_TAGS = frozenset(
    {
        "boek",
        "deel",
        "hoofdstuk",
        "titeldeel",
        "afdeling",
        "paragraaf",
        "sub-paragraaf",
        "bijlage",
    }
)

_WS_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _clean_inline(text: str) -> str:
    return _WS_RE.sub(" ", text.replace("\xa0", " ")).strip()


def _clean_block(text: str) -> str:
    lines = [_clean_inline(line) for line in text.splitlines()]
    joined = "\n".join(line for line in lines if line)
    return _MULTI_NL_RE.sub("\n\n", joined).strip()


def _inline_text(el: ET.Element) -> str:
    """Recursively collect inline text from an element while skipping metadata blocks."""
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        tag = _local(node.tag)
        if tag in SKIP_TAGS:
            return
        if node.text:
            parts.append(node.text)
        for child in node:
            ctag = _local(child.tag)
            if ctag not in SKIP_TAGS:
                if ctag in {"br", "al"}:
                    parts.append(" ")
                walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(el)
    return _clean_inline("".join(parts))


def _render_list(lijst_el: ET.Element) -> list[str]:
    """Render a BWB <lijst> element into clean bulleted/lettered lines."""
    items: list[str] = []
    for child in lijst_el:
        ctag = _local(child.tag)
        if ctag in SKIP_TAGS:
            continue
        if ctag == "li":
            nr = ""
            body_parts: list[str] = []
            for sub in child:
                stag = _local(sub.tag)
                if stag in SKIP_TAGS:
                    continue
                if stag == "li.nr":
                    nr = _inline_text(sub)
                elif stag == "lijst":
                    nested = _render_list(sub)
                    if nested:
                        body_parts.append("\n  ".join(nested))
                else:
                    txt = _inline_text(sub)
                    if txt:
                        body_parts.append(txt)
            body = " ".join(body_parts).strip()
            if nr and body:
                items.append(f"{nr} {body}")
            elif body:
                items.append(body)
        else:
            txt = _inline_text(child)
            if txt:
                items.append(txt)
    return items


def _render_block_children(parent: ET.Element, *, skip_tags: frozenset[str] = frozenset()) -> list[str]:
    """Extract paragraph/list blocks from direct children of an <artikel> or <lid>."""
    blocks: list[str] = []
    for child in parent:
        tag = _local(child.tag)
        if tag in SKIP_TAGS or tag in skip_tags:
            continue
        if tag == "lijst":
            blocks.extend(_render_list(child))
        elif tag == "table":
            rows: list[str] = []
            for row in child.iter():
                if _local(row.tag) == "row":
                    cells = [_inline_text(c) for c in row if _local(c.tag) == "entry"]
                    row_txt = " | ".join(c for c in cells if c)
                    if row_txt:
                        rows.append(row_txt)
            if rows:
                blocks.append("\n".join(rows))
        else:
            txt = _inline_text(child)
            if txt:
                blocks.append(txt)
    return blocks


def _kop_text(container: ET.Element) -> str:
    kop = None
    for child in container:
        if _local(child.tag) == "kop":
            kop = child
            break
    if kop is None:
        return ""
    parts: list[str] = []
    for child in kop:
        tag = _local(child.tag)
        if tag in SKIP_TAGS:
            continue
        txt = _inline_text(child)
        if txt:
            parts.append(txt)
    return " ".join(parts).strip()


def _extract_extref_citations(el: ET.Element) -> list[str]:
    found: set[str] = set()
    for node in el.iter():
        if _local(node.tag) != "extref":
            continue
        bwb_attr = (node.attrib.get("bwb-id") or "").strip().upper()
        doc_attr = (node.attrib.get("doc") or "").strip()
        if bwb_attr:
            found.add(bwb_attr)
        if doc_attr:
            found.update(extract_citations(doc_attr))
    return sorted(found)


def _split_blocks(blocks: list[str], max_chars: int) -> list[str]:
    """Group blocks into chunks of at most max_chars without cutting mid-block unless forced."""
    if not blocks:
        return []
    groups: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for block in blocks:
        if not block:
            continue
        if len(block) > max_chars:
            if buf:
                groups.append("\n".join(buf))
                buf = []
                buf_len = 0
            # Hard split oversized single paragraph on sentence or whitespace boundary.
            start = 0
            while start < len(block):
                end = min(start + max_chars, len(block))
                if end < len(block):
                    cut = block.rfind(". ", start + max_chars // 2, end)
                    if cut == -1:
                        cut = block.rfind(" ", start + max_chars // 2, end)
                    if cut > start:
                        end = cut + 1
                groups.append(block[start:end].strip())
                start = end
            continue

        add_len = len(block) + (1 if buf else 0)
        if buf and buf_len + add_len > max_chars:
            groups.append("\n".join(buf))
            buf = [block]
            buf_len = len(block)
        else:
            buf.append(block)
            buf_len += add_len

    if buf:
        groups.append("\n".join(buf))
    return groups


def load_bwb_catalog(data_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Load catalog.jsonl metadata indexed by xml_filename and fallback bwb_id."""
    catalog_path = Path(data_dir) / "catalog.jsonl"
    if not catalog_path.exists():
        return {}
    index: dict[str, dict[str, Any]] = {}
    with open(catalog_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            xml_name = rec.get("xml_filename")
            bwb_id = rec.get("bwb_id")
            if xml_name:
                index[xml_name] = rec
            if bwb_id and bwb_id not in index:
                index[bwb_id] = rec
    return index


def parse_bwb_file(
    xml_path: str | Path,
    *,
    catalog_entry: dict[str, Any] | None = None,
    max_chars: int = 4000,
    version_suffix: str = "",
) -> list[Chunk]:
    """Parse a single BWB XML file into article-level (or lid-split) Chunks."""
    path = Path(xml_path)
    tree = ET.parse(path)
    root = tree.getroot()
    root_tag = _local(root.tag)

    wet = root if root_tag == "wetgeving" else root.find(".//wetgeving")
    if wet is None:
        return []

    bwb_id = (
        root.attrib.get("bwb-id")
        or (catalog_entry or {}).get("bwb_id")
        or path.stem.split("_", 1)[0]
    ).strip().upper()

    citeertitel = ""
    intitule = ""
    for child in wet:
        ctag = _local(child.tag)
        if ctag == "citeertitel" and not citeertitel:
            citeertitel = _inline_text(child)
        elif ctag == "intitule" and not intitule:
            intitule = _inline_text(child)

    title = citeertitel or (catalog_entry or {}).get("title") or intitule or bwb_id
    date = (
        root.attrib.get("inwerkingtreding")
        or (catalog_entry or {}).get("valid_from")
        or wet.attrib.get("inwerkingtredingsdatum")
        or (catalog_entry or {}).get("modified")
        or ""
    ).strip()
    language = (
        wet.attrib.get(XML_LANG_ATTR)
        or (catalog_entry or {}).get("language")
        or "nl"
    ).strip().lower()

    doc_id = f"{bwb_id}@{version_suffix}" if version_suffix else bwb_id
    chunks: list[Chunk] = []
    seen_chunk_ids: set[str] = set()

    def unique_chunk_id(base: str) -> str:
        if base not in seen_chunk_ids:
            seen_chunk_ids.add(base)
            return base
        n = 2
        while f"{base}#{n}" in seen_chunk_ids:
            n += 1
        cid = f"{base}#{n}"
        seen_chunk_ids.add(cid)
        return cid

    def make_header(section_path: list[str], article_number: str, lid_num: int = 0) -> str:
        parts = [title]
        if section_path:
            parts.append(" > ".join(section_path))
        art_label = f"Artikel {article_number}" if article_number else "Artikel"
        if bwb_id in BWB_TO_BW_BOOK and article_number and ":" not in article_number:
            art_label = f"Artikel {BWB_TO_BW_BOOK[bwb_id]}:{article_number}"
        if lid_num > 0:
            art_label = f"{art_label} lid {lid_num}"
        parts.append(art_label)
        return " — ".join(parts)

    def emit_article(art_el: ET.Element, section_path: list[str]) -> None:
        kop = None
        art_nr = ""
        for child in art_el:
            if _local(child.tag) == "kop":
                kop = child
                for ksub in child:
                    if _local(ksub.tag) == "nr":
                        art_nr = _inline_text(ksub)
                        break
                break
        if not art_nr:
            label_attr = art_el.attrib.get("label", "")
            m = re.search(r"([0-9]+[a-zA-Z0-9.:-]*)$", label_attr.strip())
            art_nr = m.group(1) if m else ""

        section_title = " > ".join(section_path)
        lids = [c for c in art_el if _local(c.tag) == "lid"]
        self_key = normalize_bwb_article_key(bwb_id, art_nr) if art_nr else bwb_id

        # Render full article first to check length.
        preamble_blocks = _render_block_children(art_el, skip_tags=frozenset({"kop", "lid"}))
        lid_entries: list[tuple[int, str, list[str], list[str]]] = []
        for idx, lid_el in enumerate(lids, start=1):
            lidnr_str = ""
            for sub in lid_el:
                if _local(sub.tag) == "lidnr":
                    lidnr_str = _inline_text(sub)
                    break
            lid_num = int(m.group(1)) if (m := re.match(r"(\d+)", lidnr_str)) else idx
            lid_blocks = _render_block_children(lid_el, skip_tags=frozenset({"lidnr"}))
            if not lid_blocks:
                continue
            lid_blocks[0] = f"{lidnr_str or lid_num}. {lid_blocks[0]}"
            lid_cites = _extract_extref_citations(lid_el)
            lid_entries.append((lid_num, lidnr_str or str(lid_num), lid_blocks, lid_cites))

        all_blocks = list(preamble_blocks)
        for _, _, lblocks, _ in lid_entries:
            all_blocks.extend(lblocks)

        full_raw = _clean_block("\n".join(all_blocks))
        if not full_raw:
            return

        if len(full_raw) <= max_chars:
            cites = sorted(
                set(_extract_extref_citations(art_el))
                | set(extract_citations(full_raw))
                | {bwb_id, self_key}
            )
            header = make_header(section_path, art_nr)
            chunks.append(
                Chunk(
                    chunk_id=unique_chunk_id(f"{doc_id}:art:{art_nr or len(chunks) + 1}"),
                    doc_id=doc_id,
                    source="bwb",
                    doc_type="legislation",
                    status="active",
                    date=date,
                    title=title,
                    section_type="article",
                    section_title=section_title,
                    text=f"{header}\n{full_raw}",
                    raw_text=full_raw,
                    language=language,
                    bwb_id=bwb_id,
                    article_number=art_nr,
                    lid_number=0,
                    jurisdiction="NL",
                    citations=cites,
                )
            )
            return

        # Long article: split by lid if present, otherwise by list items / paragraphs.
        if lid_entries:
            if preamble_blocks:
                pre_raw = _clean_block("\n".join(preamble_blocks))
                if pre_raw:
                    cites = sorted(set(extract_citations(pre_raw)) | {bwb_id, self_key})
                    header = make_header(section_path, art_nr)
                    chunks.append(
                        Chunk(
                            chunk_id=unique_chunk_id(f"{doc_id}:art:{art_nr or len(chunks) + 1}:p0"),
                            doc_id=doc_id,
                            source="bwb",
                            doc_type="legislation",
                            status="active",
                            date=date,
                            title=title,
                            section_type="article",
                            section_title=section_title,
                            text=f"{header}\n{pre_raw}",
                            raw_text=pre_raw,
                            language=language,
                            bwb_id=bwb_id,
                            article_number=art_nr,
                            lid_number=0,
                            jurisdiction="NL",
                            citations=cites,
                        )
                    )
            for lid_num, lidnr_str, lblocks, lcites in lid_entries:
                sub_parts = _split_blocks(lblocks, max_chars)
                for p_idx, part_raw in enumerate(sub_parts, start=1):
                    cites = sorted(
                        set(lcites)
                        | set(extract_citations(part_raw))
                        | {bwb_id, self_key}
                    )
                    header = make_header(section_path, art_nr, lid_num=lid_num)
                    base_id = f"{doc_id}:art:{art_nr or len(chunks) + 1}:lid:{lidnr_str}"
                    if len(sub_parts) > 1:
                        base_id = f"{base_id}:p{p_idx}"
                    chunks.append(
                        Chunk(
                            chunk_id=unique_chunk_id(base_id),
                            doc_id=doc_id,
                            source="bwb",
                            doc_type="legislation",
                            status="active",
                            date=date,
                            title=title,
                            section_type="article",
                            section_title=section_title,
                            text=f"{header}\n{part_raw}",
                            raw_text=part_raw,
                            language=language,
                            bwb_id=bwb_id,
                            article_number=art_nr,
                            lid_number=lid_num,
                            jurisdiction="NL",
                            citations=cites,
                        )
                    )
        else:
            ext_cites = _extract_extref_citations(art_el)
            for p_idx, part_raw in enumerate(_split_blocks(all_blocks, max_chars), start=1):
                cites = sorted(set(ext_cites) | set(extract_citations(part_raw)) | {bwb_id, self_key})
                header = make_header(section_path, art_nr)
                chunks.append(
                    Chunk(
                        chunk_id=unique_chunk_id(f"{doc_id}:art:{art_nr or len(chunks) + 1}:p{p_idx}"),
                        doc_id=doc_id,
                        source="bwb",
                        doc_type="legislation",
                        status="active",
                        date=date,
                        title=title,
                        section_type="article",
                        section_title=section_title,
                        text=f"{header}\n{part_raw}",
                        raw_text=part_raw,
                        language=language,
                        bwb_id=bwb_id,
                        article_number=art_nr,
                        lid_number=0,
                        jurisdiction="NL",
                        citations=cites,
                    )
                )

    def walk_tree(el: ET.Element, section_path: list[str]) -> None:
        tag = _local(el.tag)
        if tag in SKIP_TAGS:
            return
        if tag == "artikel":
            emit_article(el, section_path)
            return
        next_path = section_path
        if tag in HIERARCHY_TAGS:
            heading = _kop_text(el)
            if heading:
                next_path = [*section_path, heading]
        for child in el:
            walk_tree(child, next_path)

    walk_tree(wet, [])
    return chunks


def _iter_bwb_xml_files(
    data_dir: Path, *, all_versions: bool = False
) -> Iterator[tuple[Path, str]]:
    """Yield (xml_path, version_suffix) pairs lazily for regulations in a BWB data directory."""
    reg_dir = data_dir / "regulations"
    if not reg_dir.exists():
        for p in sorted(data_dir.glob("*.xml")):
            if p.name != "manifest.xml":
                yield p, ""
        return

    for bwb_folder in sorted(p for p in reg_dir.iterdir() if p.is_dir()):
        xmls = sorted(p for p in bwb_folder.glob("*.xml") if p.name != "manifest.xml")
        if not xmls:
            continue
        if not all_versions:
            yield xmls[-1], ""
        else:
            latest = xmls[-1]
            for p in xmls:
                if p == latest:
                    yield p, ""
                else:
                    ver = p.stem.split("_", 1)[1] if "_" in p.stem else p.stem
                    yield p, ver


def iter_bwb_chunks(
    data_dir: str | Path,
    *,
    limit: int | None = None,
    max_chars: int = 4000,
    all_versions: bool = False,
) -> Iterator[Chunk]:
    """Iterate Chunks across all BWB regulations in data_dir."""
    root_dir = Path(data_dir)
    catalog = load_bwb_catalog(root_dir)
    seen = 0

    for xml_path, ver_suffix in _iter_bwb_xml_files(root_dir, all_versions=all_versions):
        if limit is not None and seen >= limit:
            break
        seen += 1
        bwb_id = xml_path.stem.split("_", 1)[0].upper()
        cat_entry = catalog.get(xml_path.name) or catalog.get(bwb_id)
        try:
            chunks = parse_bwb_file(
                xml_path,
                catalog_entry=cat_entry,
                max_chars=max_chars,
                version_suffix=ver_suffix,
            )
        except ET.ParseError:
            continue
        yield from chunks
