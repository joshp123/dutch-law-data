"""GDPRhub MediaWiki JSON parser with clean wikitext stripping."""

from __future__ import annotations

import html
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterator

from .citations import extract_citations
from .schema import Chunk

_INFOBOX_FIELD_RE = re.compile(r"^\|\s*([A-Za-z0-9_-]+)\s*=\s*(.*)$")
_HEADING_RE = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$")
_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_REF_TAG_RE = re.compile(r"<ref[^>]*>[\s\S]*?</ref>|<ref[^/]*/>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?(?:br|p|div|span|b|i|u|s|em|strong|small|sup|sub|blockquote|center|nowiki|references|table|tr|td|th|ul|ol|li)[^>]*>", re.IGNORECASE)
_CATEGORY_RE = re.compile(r"\[\[(?:Category|File|Image):[^\]]+\]\]", re.IGNORECASE)
_WIKILINK_RE = re.compile(r"\[\[([^|\]]+)(?:\|([^\]]+))?\]\]")
_EXTLINK_RE = re.compile(r"\[https?://[^\s\]]+\s+([^\]]+)\]")
_BARE_EXTLINK_RE = re.compile(r"\[https?://[^\s\]]+\]")
_MAGIC_WORD_RE = re.compile(r"__(?:TOC|NOTOC|FORCETOC|NOEDITSECTION)__")
_BOLD_ITALIC_RE = re.compile(r"'{2,5}")
_WS_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def _remove_balanced(text: str, open_tok: str, close_tok: str) -> str:
    """Remove potentially nested balanced delimiters like {{ ... }} or {| ... |}."""
    out: list[str] = []
    i = 0
    n = len(text)
    olen = len(open_tok)
    clen = len(close_tok)
    depth = 0
    while i < n:
        if text.startswith(open_tok, i):
            depth += 1
            i += olen
        elif depth > 0 and text.startswith(close_tok, i):
            depth -= 1
            i += clen
        elif depth == 0:
            out.append(text[i])
            i += 1
        else:
            i += 1
    return "".join(out)


def _extract_infobox_fields(wikitext: str) -> dict[str, str]:
    """Pull key fields from {{COURTdecisionBOX ...}} / {{DPAdecisionBOX ...}} before stripping."""
    fields: dict[str, str] = {}
    in_box = False
    depth = 0
    for line in wikitext.splitlines():
        stripped = line.strip()
        if not in_box:
            if stripped.startswith("{{") and "BOX" in stripped.upper():
                in_box = True
                depth = stripped.count("{{") - stripped.count("}}")
                continue
        else:
            depth += stripped.count("{{") - stripped.count("}}")
            m = _INFOBOX_FIELD_RE.match(stripped)
            if m:
                k, v = m.group(1), m.group(2).strip()
                if v and k not in fields:
                    fields[k] = v
            if depth <= 0:
                break
    return fields


def _normalize_date(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    if m := re.match(r"^(\d{4})-(\d{2})-(\d{2})", s):
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    if m := re.match(r"^(\d{2})[./-](\d{2})[./-](\d{4})$", s):
        return f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
    if m := re.match(r"^(\d{4})$", s):
        return m.group(1)
    return ""


def strip_wikitext(wikitext: str) -> list[tuple[str, str]]:
    """Strip MediaWiki markup and return clean (section_title, section_body) pairs."""
    if not wikitext:
        return []

    txt = _COMMENT_RE.sub("", wikitext)
    txt = _remove_balanced(txt, "{{", "}}")
    txt = _remove_balanced(txt, "{|", "|}")
    txt = _REF_TAG_RE.sub("", txt)
    txt = _CATEGORY_RE.sub("", txt)
    txt = _MAGIC_WORD_RE.sub("", txt)

    def _replace_wikilink(m: re.Match[str]) -> str:
        target = m.group(1).strip()
        label = (m.group(2) or "").strip()
        return label or target

    txt = _WIKILINK_RE.sub(_replace_wikilink, txt)
    txt = _EXTLINK_RE.sub(r"\1", txt)
    txt = _BARE_EXTLINK_RE.sub("", txt)
    txt = _BOLD_ITALIC_RE.sub("", txt)
    txt = _HTML_TAG_RE.sub("\n", txt)
    txt = html.unescape(txt).replace("\xa0", " ")

    sections: list[tuple[str, list[str]]] = []
    current_heading = ""
    current_lines: list[str] = []

    def push_section() -> None:
        cleaned = _MULTI_NL_RE.sub("\n\n", "\n".join(current_lines)).strip()
        if cleaned:
            sections.append((current_heading, [cleaned]))
        current_lines.clear()

    for raw_line in txt.splitlines():
        line = raw_line.strip()
        if not line:
            if current_lines and current_lines[-1] != "":
                current_lines.append("")
            continue
        if line in {"----", "---"}:
            continue
        m = _HEADING_RE.match(line)
        if m:
            push_section()
            current_heading = _WS_RE.sub(" ", m.group(2)).strip()
            continue
        # Normalize MediaWiki bullet/numbered prefixes.
        if line.startswith("*"):
            line = "- " + line.lstrip("* ").strip()
        elif line.startswith("#"):
            line = "- " + line.lstrip("# ").strip()
        line = _WS_RE.sub(" ", line).strip()
        if line:
            current_lines.append(line)

    push_section()
    return [(h, "\n\n".join(parts)) for h, parts in sections]


def _chunk_sections(
    sections: list[tuple[str, str]], max_chars: int
) -> list[tuple[str, str]]:
    """Split oversized sections on paragraph boundaries."""
    out: list[tuple[str, str]] = []
    for heading, body in sections:
        if len(body) <= max_chars:
            out.append((heading, body))
            continue
        paras = [p.strip() for p in body.split("\n\n") if p.strip()]
        buf: list[str] = []
        buf_len = 0
        for p in paras:
            if len(p) > max_chars:
                if buf:
                    out.append((heading, "\n\n".join(buf)))
                    buf.clear()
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
                    out.append((heading, p[start:end].strip()))
                    start = end
                continue
            add_len = len(p) + (2 if buf else 0)
            if buf and buf_len + add_len > max_chars:
                out.append((heading, "\n\n".join(buf)))
                buf = [p]
                buf_len = len(p)
            else:
                buf.append(p)
                buf_len += add_len
        if buf:
            out.append((heading, "\n\n".join(buf)))
    return out


def _parse_gdpr_article_list(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        items = [str(x).strip() for x in raw]
    else:
        items = [x.strip() for x in str(raw).split(",")]
    cites: list[str] = []
    for item in items:
        if re.fullmatch(r"\d+[a-z]?", item, re.IGNORECASE):
            cites.append(f"AVG-{item}")
    return cites


def load_gdprhub_sqlite_meta(data_dir: str | Path) -> dict[int, dict[str, Any]]:
    """Load page_id -> metadata from gdprhub/index.sqlite if present."""
    db_path = Path(data_dir) / "index.sqlite"
    if not db_path.exists():
        return {}
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT page_id, title, kind, jurisdiction, authority, ecli, "
            "decision_date, gdpr_articles FROM pages"
        ).fetchall()
        return {int(r["page_id"]): dict(r) for r in rows}
    except sqlite3.Error:
        return {}
    finally:
        con.close()


def parse_gdprhub_file(
    json_path: str | Path,
    *,
    sqlite_meta: dict[str, Any] | None = None,
    max_chars: int = 4000,
) -> list[Chunk]:
    """Parse a single GDPRhub page JSON file into clean section Chunks."""
    path = Path(json_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    page_id = data.get("page_id")
    if page_id is None:
        try:
            page_id = int(path.stem)
        except ValueError:
            page_id = path.stem

    meta = data.get("metadata") or {}
    sql = sqlite_meta or {}
    wikitext = str(data.get("wikitext") or "")
    infobox = _extract_infobox_fields(wikitext)

    title = str(data.get("title") or sql.get("title") or f"GDPRhub {page_id}").strip()
    kind = str(data.get("kind") or sql.get("kind") or "").strip().lower()
    if kind in {"court_decision", "dpa_decision"}:
        doc_type = "case"
    else:
        doc_type = "commentary"

    jurisdiction = str(
        meta.get("jurisdiction")
        or sql.get("jurisdiction")
        or infobox.get("Jurisdiction")
        or ""
    ).strip()

    authority = str(
        meta.get("authority")
        or sql.get("authority")
        or infobox.get("Court_With_Country")
        or infobox.get("DPA_With_Country")
        or infobox.get("Court_English_Name")
        or infobox.get("DPA_English_Name")
        or ""
    ).strip()

    ecli = str(
        meta.get("ecli")
        or sql.get("ecli")
        or infobox.get("ECLI")
        or ""
    ).strip().upper()
    if ecli and not ecli.startswith("ECLI:"):
        ecli = ""

    date = ""
    for candidate in (
        meta.get("decision_date"),
        sql.get("decision_date"),
        infobox.get("Date_Decided"),
        infobox.get("Date_Published"),
        data.get("rev_timestamp"),
    ):
        norm = _normalize_date(str(candidate or ""))
        if norm:
            date = norm
            break

    court_level = ""
    if kind == "dpa_decision":
        court_level = "dpa"
    elif kind == "court_decision":
        court_level = "court"

    gdpr_cites = _parse_gdpr_article_list(
        meta.get("gdpr_articles") or sql.get("gdpr_articles")
    )
    # Cap extremely noisy article-index pages (like Article 87 GDPR navigation box listing all 99 articles).
    if len(gdpr_cites) > 30 and doc_type == "commentary":
        m_art = re.search(r"Article\s+(\d+)", title, re.IGNORECASE)
        gdpr_cites = [f"AVG-{m_art.group(1)}"] if m_art else []

    base_cites = set(gdpr_cites)
    if ecli:
        base_cites.add(ecli)

    sections = _chunk_sections(strip_wikitext(wikitext), max_chars=max_chars)
    if not sections:
        return []

    doc_id = f"gdprhub:{page_id}"
    header_bits = [title]
    if authority and authority not in title:
        header_bits.append(authority)
    if jurisdiction and jurisdiction not in " ".join(header_bits):
        header_bits.append(jurisdiction)
    if date:
        header_bits.append(date)
    base_header = " — ".join(header_bits)

    chunks: list[Chunk] = []
    for idx, (sec_title, body) in enumerate(sections, start=1):
        cites = sorted(base_cites | set(extract_citations(body)))
        ctx_prefix = f"{base_header}\n{sec_title}\n" if sec_title else f"{base_header}\n"
        sec_type = "summary" if (idx == 1 and not sec_title) else "section"
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}:s{idx}",
                doc_id=doc_id,
                source="gdprhub",
                doc_type=doc_type,
                status="active",
                date=date,
                title=title,
                section_type=sec_type,
                section_title=sec_title,
                text=f"{ctx_prefix}{body}",
                raw_text=body,
                language="en",
                court=authority,
                court_level=court_level,
                ecli=ecli,
                jurisdiction=jurisdiction,
                citations=cites,
            )
        )
    return chunks


def _iter_json_files(root_dir: Path) -> Iterator[Path]:
    base = root_dir / "pages" if (root_dir / "pages").is_dir() else root_dir
    for entry in sorted(base.iterdir()):
        if entry.is_file() and entry.suffix.lower() == ".json":
            yield entry
        elif entry.is_dir():
            for child in sorted(entry.iterdir()):
                if child.is_file() and child.suffix.lower() == ".json":
                    yield child


def iter_gdprhub_chunks(
    data_dir: str | Path,
    *,
    limit: int | None = None,
    max_chars: int = 4000,
) -> Iterator[Chunk]:
    """Iterate Chunks across GDPRhub JSON files in data_dir."""
    root_dir = Path(data_dir)
    sql_meta = load_gdprhub_sqlite_meta(root_dir)
    seen = 0

    for json_path in _iter_json_files(root_dir):
        if limit is not None and seen >= limit:
            break
        seen += 1
        try:
            pid = int(json_path.stem)
        except ValueError:
            pid = -1
        try:
            chunks = parse_gdprhub_file(
                json_path,
                sqlite_meta=sql_meta.get(pid),
                max_chars=max_chars,
            )
        except (json.JSONDecodeError, OSError):
            continue
        yield from chunks
