"""EUR-Lex Cellar HTML parser using Python stdlib html.parser."""

from __future__ import annotations

import html
import re
import sqlite3
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterator

from .citations import extract_citations
from .schema import Chunk

LANG3_TO_LANG2: dict[str, str] = {
    "eng": "en",
    "nld": "nl",
    "fra": "fr",
    "deu": "de",
    "spa": "es",
    "ita": "it",
    "pol": "pl",
    "por": "pt",
    "ces": "cs",
    "ron": "ro",
    "ell": "el",
    "hun": "hu",
    "swe": "sv",
    "bul": "bg",
    "dan": "da",
    "fin": "fi",
    "slk": "sk",
    "hrv": "hr",
    "lit": "lt",
    "slv": "sl",
    "lav": "lv",
    "est": "et",
    "gle": "ga",
    "mlt": "mt",
}

COURT_LEVEL_MAP: dict[str, str] = {
    "CJEU": "eu_supreme",
    "GC": "eu_general",
    "CST": "eu_tribunal",
}

_WS_RE = re.compile(r"[ \t\r\f\v\n]+")
_HEADING_CLASS_RE = re.compile(r"(?:titre|title|sum-title|heading)", re.IGNORECASE)


def _norm_lang(lang: str | None) -> str:
    if not lang:
        return ""
    low = lang.strip().lower()
    if low in LANG3_TO_LANG2:
        return LANG3_TO_LANG2[low]
    return low[:2] if len(low) >= 2 else low


def _clean_text(text: str) -> str:
    return _WS_RE.sub(" ", html.unescape(text).replace("\xa0", " ")).strip()


class _EurlexHTMLParser(HTMLParser):
    """Extract ordered (kind, text) blocks ('heading' or 'para') and <title> from Cellar HTML."""

    BLOCK_TAGS = frozenset({"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "blockquote"})
    HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
    SKIP_TAGS = frozenset({"script", "style", "head"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: str = ""
        self.blocks: list[tuple[str, str]] = []
        self._in_title = False
        self._skip_depth = 0
        self._buf: list[str] = []
        self._current_kind = "para"
        self._title_buf: list[str] = []

    def _flush(self) -> None:
        if not self._buf:
            return
        txt = _clean_text("".join(self._buf))
        self._buf.clear()
        if txt:
            self.blocks.append((self._current_kind, txt))
        self._current_kind = "para"

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = True
            return
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "br":
            self._buf.append(" ")
            return
        if t in self.BLOCK_TAGS:
            self._flush()
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            cls_attr = attr_map.get("class", "")
            if t in self.HEADING_TAGS or (cls_attr and _HEADING_CLASS_RE.search(cls_attr)):
                self._current_kind = "heading"
            else:
                self._current_kind = "para"

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
            self.title = _clean_text("".join(self._title_buf))
            self._title_buf.clear()
            return
        if t in self.SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t in self.BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_buf.append(data)
            return
        if self._skip_depth > 0:
            return
        self._buf.append(data)


def _group_sections(
    blocks: list[tuple[str, str]], max_chars: int
) -> list[tuple[str, str]]:
    """Group (kind, text) blocks into (section_title, body_text) chunks up to max_chars."""
    results: list[tuple[str, str]] = []
    current_heading = ""
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf_len
        if buf:
            results.append((current_heading, "\n\n".join(buf)))
            buf.clear()
            buf_len = 0

    for kind, text in blocks:
        if kind == "heading" and len(text) <= 220:
            # Flush before starting a new major section if buffer already has meaningful text.
            if buf and buf_len >= max_chars // 4:
                flush()
            current_heading = text
            continue

        if len(text) > max_chars:
            flush()
            start = 0
            while start < len(text):
                end = min(start + max_chars, len(text))
                if end < len(text):
                    cut = text.rfind(". ", start + max_chars // 2, end)
                    if cut == -1:
                        cut = text.rfind(" ", start + max_chars // 2, end)
                    if cut > start:
                        end = cut + 1
                results.append((current_heading, text[start:end].strip()))
                start = end
            continue

        add_len = len(text) + (2 if buf else 0)
        if buf and buf_len + add_len > max_chars:
            flush()
        buf.append(text)
        buf_len += add_len

    flush()
    return results


def load_eurlex_metadata(data_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Read celex -> metadata row from eurlex/index.sqlite if present."""
    db_path = Path(data_dir) / "index.sqlite"
    if not db_path.exists():
        return {}
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT celex, ecli, court, doc_type, resource_type, decision_date, "
            "origin_country, content_lang, file_path, status FROM cases"
        ).fetchall()
        return {str(r["celex"]).upper(): dict(r) for r in rows if r["celex"]}
    except sqlite3.Error:
        return {}
    finally:
        con.close()


def parse_eurlex_file(
    html_path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
    max_chars: int = 4000,
) -> list[Chunk]:
    """Parse a single EUR-Lex Cellar HTML file into paragraph-grouped Chunks."""
    path = Path(html_path)
    raw_html = path.read_text(encoding="utf-8", errors="replace")
    parser = _EurlexHTMLParser()
    parser.feed(raw_html)
    parser.close()
    parser._flush()

    meta = metadata or {}
    celex = str(meta.get("celex") or path.stem).strip().upper()
    ecli = str(meta.get("ecli") or "").strip().upper()
    court = str(meta.get("court") or "").strip()
    if not court and len(celex) >= 7:
        code = celex[5:7]
        if code.startswith("C"):
            court = "CJEU"
        elif code.startswith("T"):
            court = "GC"
        elif code.startswith("F"):
            court = "CST"
    court_level = COURT_LEVEL_MAP.get(court, "eu_court" if court else "")
    date = str(meta.get("decision_date") or "").strip()[:10]
    language = _norm_lang(meta.get("content_lang")) or "en"
    resource_type = str(meta.get("resource_type") or "").strip()

    doc_title_parts = [p for p in [celex, ecli, court, date] if p]
    html_title = parser.title
    if html_title and html_title.upper() != celex and html_title.upper() not in celex:
        doc_title_parts.append(html_title)
    title = " — ".join(doc_title_parts)

    section_type = "opinion" if "OPIN" in resource_type.upper() else "section"
    grouped = _group_sections(parser.blocks, max_chars=max_chars)
    if not grouped:
        return []

    base_cites = {c for c in [celex, ecli] if c}
    chunks: list[Chunk] = []
    for idx, (sec_title, body) in enumerate(grouped, start=1):
        cites = sorted(base_cites | set(extract_citations(body)))
        ctx_prefix = f"{title}\n{sec_title}\n" if sec_title else f"{title}\n"
        chunks.append(
            Chunk(
                chunk_id=f"{celex}:s{idx}",
                doc_id=celex,
                source="eurlex",
                doc_type="case",
                status="active",
                date=date,
                title=title,
                section_type=section_type,
                section_title=sec_title,
                text=f"{ctx_prefix}{body}",
                raw_text=body,
                language=language,
                court=court,
                court_level=court_level,
                ecli=ecli,
                celex=celex,
                jurisdiction="EU",
                citations=cites,
            )
        )
    return chunks


def _iter_html_files(root_dir: Path) -> Iterator[Path]:
    base = root_dir / "cases" if (root_dir / "cases").is_dir() else root_dir
    for entry in sorted(base.iterdir()):
        if entry.is_file() and entry.suffix.lower() == ".html":
            yield entry
        elif entry.is_dir():
            for child in sorted(entry.iterdir()):
                if child.is_file() and child.suffix.lower() == ".html":
                    yield child


def iter_eurlex_chunks(
    data_dir: str | Path,
    *,
    limit: int | None = None,
    max_chars: int = 4000,
) -> Iterator[Chunk]:
    """Iterate Chunks across EUR-Lex HTML files in data_dir."""
    root_dir = Path(data_dir)
    meta_map = load_eurlex_metadata(root_dir)
    seen = 0

    for html_path in _iter_html_files(root_dir):
        if limit is not None and seen >= limit:
            break
        seen += 1
        celex = html_path.stem.upper()
        yield from parse_eurlex_file(
            html_path,
            metadata=meta_map.get(celex),
            max_chars=max_chars,
        )
