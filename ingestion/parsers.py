"""Format-specific parsers producing a list of structural blocks.

Markdown/text: our internal policies. PDF: regulator circulars, parsed with pdfplumber,
with tables extracted separately (and their area removed from the running text) so a
table is kept as one atomic block instead of being smeared across paragraphs.
"""

import json
import re
from datetime import date
from pathlib import Path

import pdfplumber

from ingestion.cleaning import normalize_text, remove_repeated_margins, strip_devanagari
from ingestion.models import Block, DocType, ParsedDocument

_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
_LIST_ITEM = re.compile(r"^(?:[-*•]\s+|\(?[a-z]{1,3}\)\s+|\(?[ivxlc]{1,6}\)\s+)", re.IGNORECASE)
_PDF_HEADING = re.compile(
    r"^(?:(?:chapter|part|annex(?:ure)?|appendix|schedule)\s*[-–:]?\s*[ivxlc\d]+\b.*"
    r"|\d{1,2}\.\s+[A-Z][A-Za-z ,/&()'\-]{2,80})$",
    re.IGNORECASE,
)


class ParseError(Exception):
    pass


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    m = _FRONT_MATTER.match(raw)
    if not m:
        return {}, raw
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, raw[m.end() :]


def _blocks_from_lines(lines: list[str], page: int | None, markdown: bool) -> list[Block]:
    """Group lines into blocks. Blank lines separate paragraphs; consecutive list items
    form one list block; consecutive '|' rows form one table block."""
    blocks: list[Block] = []
    buf: list[str] = []
    buf_kind: str | None = None

    def flush() -> None:
        nonlocal buf, buf_kind
        if buf:
            blocks.append(Block(kind=buf_kind or "text", text="\n".join(buf), page=page))  # type: ignore[arg-type]
        buf, buf_kind = [], None

    for line in lines:
        if not line:
            flush()
            continue
        heading = _MD_HEADING.match(line) if markdown else None
        if heading:
            flush()
            blocks.append(Block(kind="heading", text=heading.group(2).strip(), page=page, level=len(heading.group(1))))
            continue
        if not markdown and _PDF_HEADING.match(line):
            flush()
            blocks.append(Block(kind="heading", text=line, page=page, level=2))
            continue
        kind = "table" if line.startswith("|") else "list" if _LIST_ITEM.match(line) else "text"
        if buf_kind == "text" and kind == "list":
            flush()  # a list starts a new block, keeping intro paragraph separate
        elif buf_kind in ("list", "table") and kind != buf_kind and not (buf_kind == "list" and kind == "text"):
            flush()  # a wrapped list line continues the item; anything else ends the block
        if buf_kind is None:
            buf_kind = kind
        buf.append(line)
    flush()
    return blocks


def parse_markdown(path: Path, doc_type: DocType) -> ParsedDocument:
    raw = path.read_text(encoding="utf-8")
    meta, body = _parse_front_matter(raw)
    blocks = _blocks_from_lines(normalize_text(body).splitlines(), page=None, markdown=True)
    if not any(b.kind != "heading" for b in blocks):
        raise ParseError(f"{path.name}: no content")
    title = meta.get("title") or next((b.text for b in blocks if b.kind == "heading"), path.stem)
    eff = meta.get("effective_date")
    return ParsedDocument(
        doc_id=meta.get("doc_id") or slugify(path.stem),
        doc_type=doc_type,
        title=title,
        source_path=str(path),
        blocks=blocks,
        effective_date=date.fromisoformat(eff) if eff else None,
        metadata={k: v for k, v in meta.items() if k not in {"doc_id", "title", "effective_date"}},
    )


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    clean = [[normalize_text(c or "").replace("\n", " ") for c in row] for row in rows if row]
    clean = [r for r in clean if any(r)]
    if not clean:
        return ""
    header, *body = clean
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def parse_pdf(path: Path, doc_type: DocType, manifest: dict[str, dict[str, str]] | None = None) -> ParsedDocument:
    info = (manifest or {}).get(path.name, {})
    page_lines: list[list[str]] = []
    page_tables: list[list[str]] = []
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                tables = page.find_tables()
                bboxes = [t.bbox for t in tables]

                def outside(obj: dict, bboxes: list = bboxes) -> bool:
                    x0, top, x1, bottom = obj["x0"], obj["top"], obj["x1"], obj["bottom"]
                    return not any(x0 >= b[0] and x1 <= b[2] and top >= b[1] and bottom <= b[3] for b in bboxes)

                text = page.filter(outside).extract_text() or ""
                lines = [strip_devanagari(ln) for ln in normalize_text(text).splitlines()]
                page_lines.append(lines)
                page_tables.append([md for t in tables if (md := _table_to_markdown(t.extract()))])
    except Exception as exc:  # pdfplumber raises many types on corrupt input
        raise ParseError(f"{path.name}: unreadable PDF ({type(exc).__name__})") from exc

    page_lines = remove_repeated_margins(page_lines)
    blocks: list[Block] = []
    for page_no, (lines, tables) in enumerate(zip(page_lines, page_tables, strict=True), start=1):
        blocks.extend(_blocks_from_lines(lines, page=page_no, markdown=False))
        blocks.extend(Block(kind="table", text=md, page=page_no) for md in tables)
    if sum(len(b.text) for b in blocks) < 50:
        raise ParseError(f"{path.name}: no extractable text (scanned PDF? OCR is not supported)")

    eff = info.get("effective_date")
    return ParsedDocument(
        doc_id=info.get("doc_id") or slugify(path.stem),
        doc_type=doc_type,
        title=info.get("title") or path.stem.replace("-", " ").replace("_", " "),
        source_path=str(path),
        blocks=blocks,
        effective_date=date.fromisoformat(eff) if eff else None,
        metadata={k: v for k, v in info.items() if k in {"regulator", "source_url"}},
    )


def load_manifest(folder: Path) -> dict[str, dict[str, str]]:
    path = folder / "manifest.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}


def parse_file(path: Path, doc_type: DocType, manifest: dict[str, dict[str, str]] | None = None) -> ParsedDocument:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path, doc_type, manifest)
    if suffix in {".md", ".txt"}:
        return parse_markdown(path, doc_type)
    raise ParseError(f"{path.name}: unsupported file type {suffix}")
