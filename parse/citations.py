"""Dutch and EU legal citation extraction and normalization.

Covers standard Dutch statutory codes (BW, Sr, Sv, Rv, Awb, Gw, Fw, WOR, AWR,
Wvw, WvK, UAVG), EU instruments (AVG/GDPR, EVRM/ECHR, VWEU/TFEU, VEU/TEU),
explicit BWB identifiers and JCI URIs, ECLIs, and CELEX numbers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Canonical Dutch law code -> BWB ID mapping for major statutory codes.
BW_BOOK_TO_BWB: dict[str, str] = {
    "1": "BWBR0002656",
    "2": "BWBR0003045",
    "3": "BWBR0005291",
    "4": "BWBR0002761",
    "5": "BWBR0005288",
    "6": "BWBR0005289",
    "7": "BWBR0005290",
    "7A": "BWBR0005292",
    "8": "BWBR0005034",
    "10": "BWBR0030068",
}

BWB_TO_BW_BOOK: dict[str, str] = {v: k for k, v in BW_BOOK_TO_BWB.items()}

CODE_TO_BWB: dict[str, str] = {
    "Sr": "BWBR0001854",
    "Sv": "BWBR0001903",
    "Rv": "BWBR0001827",
    "Awb": "BWBR0005537",
    "Gw": "BWBR0001840",
    "Fw": "BWBR0001860",
    "WOR": "BWBR0002747",
    "AWR": "BWBR0002320",
    "Wvw": "BWBR0006622",
    "WvK": "BWBR0001838",
    "UAVG": "BWBR0040940",
}

BWB_TO_CODE: dict[str, str] = {v: k for k, v in CODE_TO_BWB.items()}

# Alias -> canonical code name.
CODE_ALIASES: dict[str, str] = {
    "bw": "BW",
    "burgerlijk wetboek": "BW",
    "sr": "Sr",
    "wvsr": "Sr",
    "wetboek van strafrecht": "Sr",
    "sv": "Sv",
    "wvsv": "Sv",
    "wetboek van strafvordering": "Sv",
    "rv": "Rv",
    "brv": "Rv",
    "wetboek van burgerlijke rechtsvordering": "Rv",
    "awb": "Awb",
    "algemene wet bestuursrecht": "Awb",
    "gw": "Gw",
    "grondwet": "Gw",
    "fw": "Fw",
    "faillissementswet": "Fw",
    "wor": "WOR",
    "wet op de ondernemingsraden": "WOR",
    "awr": "AWR",
    "algemene wet inzake rijksbelastingen": "AWR",
    "wvw": "Wvw",
    "wvw 1994": "Wvw",
    "wegenverkeerswet": "Wvw",
    "wegenverkeerswet 1994": "Wvw",
    "wvk": "WvK",
    "wetboek van koophandel": "WvK",
    "uavg": "UAVG",
    "avg": "AVG",
    "gdpr": "AVG",
    "evrm": "EVRM",
    "echr": "EVRM",
    "vweu": "VWEU",
    "tfeu": "VWEU",
    "veu": "VEU",
    "teu": "VEU",
}

ORDINAL_NL: dict[str, int] = {
    "eerste": 1,
    "tweede": 2,
    "derde": 3,
    "vierde": 4,
    "vijfde": 5,
    "zesde": 6,
    "zevende": 7,
    "achtste": 8,
    "negende": 9,
    "tiende": 10,
}

# Explicit identifier patterns.
ECLI_RE = re.compile(r"\bECLI:[A-Z]{2}:[A-Z0-9]{1,10}:[0-9]{4}:[A-Z0-9._-]{1,40}\b")
BWB_ID_RE = re.compile(r"\bBWB[RVW][0-9]{7}\b")
CELEX_RE = re.compile(r"\b[0-9CE][0-9]{4}[A-Z]{1,2}[0-9]{4}(?:\([0-9]+\))?\b")
JCI_RE = re.compile(
    r"jci1\.\d+:c:(BWB[RVW][0-9]{7})(?:[^\"'\s<>]*?artikel=([0-9A-Za-z:.-]+))?",
    re.IGNORECASE,
)

# Article number token like "7:669", "7:669a", "6:162", "1:3", "287", "82", "1612a".
_ART_NUM = r"(?:[0-9]+[A-Za-z]?:)?[0-9]+[a-z]{0,3}"

# Optional clause/paragraph qualifier between article number and code name.
_LID_QUAL = (
    r"(?:"
    r",?\s*(?:lid|leden)\s*[0-9]+(?:\s*(?:en|tot en met|t/m|-)\s*[0-9]+)?"
    r"|,?\s*(?:eerste|tweede|derde|vierde|vijfde|zesde|zevende|achtste|negende|tiende)\s+lid"
    r"|\s*\([0-9]+\)(?:\([a-z0-9]+\))*"
    r"|,?\s*(?:aanhef\s+en\s+)?(?:onder|sub)\s+[a-z0-9]+(?:\s*(?:en|of)\s+[a-z0-9]+)?"
    r"|,?\s*jo\.?"
    r")*"
)

_CODE_TOKEN = (
    r"(?:"
    r"BW|Burgerlijk\s+Wetboek|"
    r"Awb|Algemene\s+wet\s+bestuursrecht|"
    r"WvSr|Sr|Wetboek\s+van\s+Strafrecht|"
    r"WvSv|Sv|Wetboek\s+van\s+Strafvordering|"
    r"Rv|Brv|Wetboek\s+van\s+Burgerlijke\s+Rechtsvordering|"
    r"Gw|Grondwet|"
    r"Fw|Faillissementswet|"
    r"WOR|Wet\s+op\s+de\s+ondernemingsraden|"
    r"AWR|Algemene\s+wet\s+inzake\s+rijksbelastingen|"
    r"Wvw(?:\s+1994)?|Wegenverkeerswet(?:\s+1994)?|"
    r"WvK|Wetboek\s+van\s+Koophandel|"
    r"UAVG|AVG|GDPR|EVRM|ECHR|VWEU|TFEU|VEU|TEU"
    r")"
)

STATUTE_CITATION_RE = re.compile(
    rf"\b(?:art(?:ikel|ikelen)?\.?|Article|Articles)\s+"
    rf"(?P<art>{_ART_NUM})"
    rf"(?P<qual>{_LID_QUAL})"
    rf"\s+(?:(?:van\s+)?(?:de|het)\s+)?"
    rf"(?P<code>{_CODE_TOKEN})\b",
    re.IGNORECASE,
)

# Standalone BW book:article syntax without explicit "BW" only when preceded by art./artikel.
# Example: "art. 7:669 lid 3" when followed by punctuation or non-code word.
BW_BOOK_ART_RE = re.compile(
    r"\b(?:art(?:ikel|ikelen)?\.?)\s+"
    r"(?P<book>10|[1-8]|7A):(?P<art>[0-9]+[a-z]{0,3})\b"
    r"(?P<qual>" + _LID_QUAL + r")",
    re.IGNORECASE,
)

LID_NUM_RE = re.compile(
    r"(?:\blid\s+(?P<num>[0-9]+)"
    r"|\((?P<paren>[0-9]+)\)"
    r"|\b(?P<ord>eerste|tweede|derde|vierde|vijfde|zesde|zevende|achtste|negende|tiende)\s+lid\b)",
    re.IGNORECASE,
)


@dataclass(slots=True)
class ParsedCitation:
    """Structured interpretation of a user or document legal citation."""

    raw: str
    kind: str  # "bwb_article" | "bwb" | "ecli" | "celex" | "gdpr" | "code_article" | "unknown"
    normalized: str
    bwb_id: str = ""
    code: str = ""
    article_number: str = ""
    lid_number: int | None = None
    ecli: str = ""
    celex: str = ""


def _canonical_code(raw_code: str) -> str:
    key = re.sub(r"\s+", " ", raw_code.strip().lower())
    return CODE_ALIASES.get(key, raw_code.strip())


def _extract_lid(text: str) -> int | None:
    m = LID_NUM_RE.search(text)
    if not m:
        return None
    if m.group("num"):
        return int(m.group("num"))
    if m.group("paren"):
        return int(m.group("paren"))
    if m.group("ord"):
        return ORDINAL_NL.get(m.group("ord").lower())
    return None


def resolve_code_to_bwb(code_or_bwb: str, article_number: str = "") -> tuple[str, str]:
    """Map a BWB ID or Dutch code shorthand (e.g. 'BW-7', 'BW', 'Sr') to (bwb_id, clean_article)."""
    token = code_or_bwb.strip()
    art = re.sub(r"^(?:art(?:ikel)?\.?\s*)", "", article_number.strip(), flags=re.IGNORECASE)

    if BWB_ID_RE.fullmatch(token.upper()):
        bwb_id = token.upper()
        # If caller passed "7:669" for BWBR0005290 (BW Boek 7), keep "669" as bare article.
        book = BWB_TO_BW_BOOK.get(bwb_id)
        if book and art.upper().startswith(f"{book.upper()}:"):
            art = art.split(":", 1)[1]
        return bwb_id, art

    upper = token.upper()
    if upper.startswith("BW-"):
        book = upper.split("-", 1)[1]
        bwb_id = BW_BOOK_TO_BWB.get(book, "")
        if book and art.upper().startswith(f"{book}:"):
            art = art.split(":", 1)[1]
        return bwb_id, art

    canon = _canonical_code(token)
    if canon == "BW":
        if ":" in art:
            book, bare = art.split(":", 1)
            return BW_BOOK_TO_BWB.get(book.upper(), ""), bare
        return "", art

    return CODE_TO_BWB.get(canon, ""), art


def normalize_bwb_article_key(bwb_id: str, article_number: str) -> str:
    """Return canonical citation key for a BWB article (e.g. 'BW-7:669', 'Awb-1:3', or 'BWBR0040940:1')."""
    bwb_id = bwb_id.strip().upper()
    art = article_number.strip()
    if not art:
        return bwb_id
    if bwb_id in BWB_TO_BW_BOOK:
        book = BWB_TO_BW_BOOK[bwb_id]
        bare = art.split(":", 1)[1] if ":" in art else art
        return f"BW-{book}:{bare}"
    if bwb_id in BWB_TO_CODE:
        return f"{BWB_TO_CODE[bwb_id]}-{art}"
    return f"{bwb_id}:{art}"


def parse_citation(citation: str) -> ParsedCitation:
    """Parse a single citation string into a structured ParsedCitation."""
    raw = citation.strip()
    if not raw:
        return ParsedCitation(raw=raw, kind="unknown", normalized="")

    # 1. ECLI
    m = ECLI_RE.search(raw.upper())
    if m:
        ecli = m.group(0)
        return ParsedCitation(raw=raw, kind="ecli", normalized=ecli, ecli=ecli)

    # 2. JCI URI
    m = JCI_RE.search(raw)
    if m:
        bwb_id = m.group(1).upper()
        art = (m.group(2) or "").strip()
        if art:
            norm = normalize_bwb_article_key(bwb_id, art)
            _, bare_art = resolve_code_to_bwb(bwb_id, art)
            return ParsedCitation(
                raw=raw,
                kind="bwb_article",
                normalized=norm,
                bwb_id=bwb_id,
                code=BWB_TO_CODE.get(bwb_id, "BW" if bwb_id in BWB_TO_BW_BOOK else ""),
                article_number=bare_art,
                lid_number=_extract_lid(raw),
            )
        return ParsedCitation(raw=raw, kind="bwb", normalized=bwb_id, bwb_id=bwb_id)

    # 3. Direct canonical forms: "BW-7:669", "Awb-1:3", "AVG-6", "BWBR0005290:669"
    m_canon = re.fullmatch(
        r"(BW)-(10|[1-8]|7A):([0-9]+[a-z]{0,3})(?:\s+lid\s+([0-9]+))?",
        raw,
        re.IGNORECASE,
    )
    if m_canon:
        book = m_canon.group(2).upper()
        art = m_canon.group(3)
        lid = int(m_canon.group(4)) if m_canon.group(4) else None
        bwb_id = BW_BOOK_TO_BWB.get(book, "")
        return ParsedCitation(
            raw=raw,
            kind="bwb_article" if bwb_id else "code_article",
            normalized=f"BW-{book}:{art}",
            bwb_id=bwb_id,
            code="BW",
            article_number=art,
            lid_number=lid,
        )

    m_code_dash = re.fullmatch(
        r"([A-Za-z]+)-((?:[0-9]+:)?[0-9]+[a-z]{0,3})(?:\s+lid\s+([0-9]+))?",
        raw,
    )
    if m_code_dash:
        code = _canonical_code(m_code_dash.group(1))
        art = m_code_dash.group(2)
        lid = int(m_code_dash.group(3)) if m_code_dash.group(3) else None
        bwb_id = CODE_TO_BWB.get(code, "")
        kind = "gdpr" if code == "AVG" else ("bwb_article" if bwb_id else "code_article")
        return ParsedCitation(
            raw=raw,
            kind=kind,
            normalized=f"{code}-{art}",
            bwb_id=bwb_id,
            code=code,
            article_number=art,
            lid_number=lid,
        )

    m_bwb_art = re.fullmatch(
        r"(BWB[RVW][0-9]{7})(?:[:/\s]+(?:art(?:ikel)?\.?\s*)?([0-9A-Za-z:.-]+))?",
        raw,
        re.IGNORECASE,
    )
    if m_bwb_art:
        bwb_id = m_bwb_art.group(1).upper()
        art = (m_bwb_art.group(2) or "").strip()
        if art:
            _, bare_art = resolve_code_to_bwb(bwb_id, art)
            return ParsedCitation(
                raw=raw,
                kind="bwb_article",
                normalized=normalize_bwb_article_key(bwb_id, bare_art),
                bwb_id=bwb_id,
                code=BWB_TO_CODE.get(bwb_id, "BW" if bwb_id in BWB_TO_BW_BOOK else ""),
                article_number=bare_art,
                lid_number=_extract_lid(raw),
            )
        return ParsedCitation(raw=raw, kind="bwb", normalized=bwb_id, bwb_id=bwb_id)

    # 4. CELEX
    m = CELEX_RE.fullmatch(raw.upper())
    if m:
        celex = m.group(0)
        return ParsedCitation(raw=raw, kind="celex", normalized=celex, celex=celex)

    # 5. Prose Dutch / EU statutory citation: "art. 7:669 lid 3 BW", "Article 6(1)(f) GDPR"
    m = STATUTE_CITATION_RE.search(raw)
    if m:
        art = m.group("art")
        code = _canonical_code(m.group("code"))
        lid = _extract_lid(m.group("qual") or "")
        if code == "BW" and ":" in art:
            book, bare = art.split(":", 1)
            book = book.upper()
            bwb_id = BW_BOOK_TO_BWB.get(book, "")
            return ParsedCitation(
                raw=raw,
                kind="bwb_article" if bwb_id else "code_article",
                normalized=f"BW-{book}:{bare}",
                bwb_id=bwb_id,
                code="BW",
                article_number=bare,
                lid_number=lid,
            )
        bwb_id = CODE_TO_BWB.get(code, "")
        kind = "gdpr" if code == "AVG" else ("bwb_article" if bwb_id else "code_article")
        return ParsedCitation(
            raw=raw,
            kind=kind,
            normalized=f"{code}-{art}",
            bwb_id=bwb_id,
            code=code,
            article_number=art,
            lid_number=lid,
        )

    # 6. Standalone BW book:article: "art. 7:669 lid 3"
    m = BW_BOOK_ART_RE.search(raw)
    if m:
        book = m.group("book").upper()
        bare = m.group("art")
        lid = _extract_lid(m.group("qual") or "")
        bwb_id = BW_BOOK_TO_BWB.get(book, "")
        return ParsedCitation(
            raw=raw,
            kind="bwb_article" if bwb_id else "code_article",
            normalized=f"BW-{book}:{bare}",
            bwb_id=bwb_id,
            code="BW",
            article_number=bare,
            lid_number=lid,
        )

    # 7. Embedded BWB or CELEX anywhere in string
    m = BWB_ID_RE.search(raw.upper())
    if m:
        bwb_id = m.group(0)
        return ParsedCitation(raw=raw, kind="bwb", normalized=bwb_id, bwb_id=bwb_id)

    m = CELEX_RE.search(raw.upper())
    if m:
        celex = m.group(0)
        return ParsedCitation(raw=raw, kind="celex", normalized=celex, celex=celex)

    return ParsedCitation(raw=raw, kind="unknown", normalized=raw)


def normalize_citation(citation: str) -> str:
    """Return canonical normalized key for a single citation string."""
    return parse_citation(citation).normalized


def extract_citations(text: str, *, include_bwb_for_codes: bool = False) -> list[str]:
    """Extract sorted, deduplicated normalized legal citation keys from free text."""
    if not text:
        return []

    found: set[str] = set()

    for m in ECLI_RE.finditer(text):
        found.add(m.group(0))

    for m in JCI_RE.finditer(text):
        bwb_id = m.group(1).upper()
        art = (m.group(2) or "").strip()
        found.add(bwb_id)
        if art:
            found.add(normalize_bwb_article_key(bwb_id, art))

    for m in BWB_ID_RE.finditer(text):
        found.add(m.group(0).upper())

    for m in CELEX_RE.finditer(text):
        found.add(m.group(0).upper())

    matched_spans: list[tuple[int, int]] = []
    for m in STATUTE_CITATION_RE.finditer(text):
        matched_spans.append((m.start(), m.end()))
        art = m.group("art")
        code = _canonical_code(m.group("code"))
        if code == "BW" and ":" in art:
            book, bare = art.split(":", 1)
            book = book.upper()
            found.add(f"BW-{book}:{bare}")
            if include_bwb_for_codes and book in BW_BOOK_TO_BWB:
                found.add(BW_BOOK_TO_BWB[book])
        else:
            found.add(f"{code}-{art}")
            if include_bwb_for_codes and code in CODE_TO_BWB:
                found.add(CODE_TO_BWB[code])

    for m in BW_BOOK_ART_RE.finditer(text):
        if any(start <= m.start() < end for start, end in matched_spans):
            continue
        # Only treat colon-separated article without code as BW if not followed by another code (e.g. Awb).
        after = text[m.end() : m.end() + 20].lstrip()
        if re.match(r"^(?:van\s+(?:de|het)\s+)?(?:Awb|Algemene\s+wet|Wvw|Rv|Sr|Sv|Fw|WOR)\b", after, re.IGNORECASE):
            continue
        book = m.group("book").upper()
        bare = m.group("art")
        found.add(f"BW-{book}:{bare}")
        if include_bwb_for_codes and book in BW_BOOK_TO_BWB:
            found.add(BW_BOOK_TO_BWB[book])

    return sorted(found)
