"""Structure-aware chunking: section -> clause -> paragraph/sentence.

Rules:
* A chunk never crosses a section boundary (citations stay attributable to one section).
* Within a section, whole clause/paragraph/list/table blocks are packed up to the token
  ceiling. Only a single block larger than the ceiling is split: text by sentences,
  lists by items, tables by rows with the header row repeated.
* Consecutive chunks of the same section overlap by up to `overlap_ratio` of the ceiling,
  taken from the tail of the previous chunk.
* Chunk text is a contiguous slice of the document's cleaned full text (except split
  tables, which get their header prepended), so char offsets are exact and citation
  spans can be verified by substring match.
"""

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass

import structlog

from ingestion.models import Chunk, ParsedDocument

TokenCounter = Callable[[str], int]

_CLAUSE = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,3}){1,3})\b|^\s*(\d{1,3})\.\s+(?=\S)")
_SENTENCE_END = re.compile(r"(?<=[.;:!?])\s+(?=[\"'(A-Z0-9])")
_WS = re.compile(r"\s+")

log = structlog.get_logger("chunker")


@dataclass
class _Unit:
    start: int
    end: int
    tokens: int
    section: str | None
    clause: str | None
    page: int | None
    header: str = ""  # repeated table header for row-split tables


def content_hash(text: str) -> str:
    return hashlib.sha256(_WS.sub(" ", text).strip().lower().encode()).hexdigest()


def build_full_text(doc: ParsedDocument) -> tuple[str, list[tuple[int, int]]]:
    """Join blocks with blank lines; return the text and each block's (start, end)."""
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    for block in doc.blocks:
        if parts:
            parts.append("\n\n")
            pos += 2
        spans.append((pos, pos + len(block.text)))
        parts.append(block.text)
        pos += len(block.text)
    return "".join(parts), spans


def _pieces(text: str, kind: str) -> list[tuple[int, int]]:
    """Split oversized block text into (start, end) pieces relative to the block."""
    if kind in ("list", "table"):
        out, pos = [], 0
        for line in text.split("\n"):
            out.append((pos, pos + len(line)))
            pos += len(line) + 1
        return out
    out, pos = [], 0
    for m in _SENTENCE_END.finditer(text):
        out.append((pos, m.start()))
        pos = m.end()
    out.append((pos, len(text)))
    return [(s, e) for s, e in out if e > s]


def _units(
    doc: ParsedDocument, full_text: str, spans: list[tuple[int, int]], count: TokenCounter, max_tokens: int
) -> list[_Unit]:
    units: list[_Unit] = []
    section: str | None = None
    clause: str | None = None
    for block, (start, end) in zip(doc.blocks, spans, strict=True):
        if block.kind == "heading":
            if block.level >= 2 or section is None:
                section = block.text
                clause = None
            continue
        m = _CLAUSE.match(block.text)
        if m:
            clause = m.group(1) or m.group(2)
        tokens = count(block.text)
        if tokens <= max_tokens:
            units.append(_Unit(start, end, tokens, section, clause, block.page))
            continue
        # Oversized single block: split into sentence / item / row groups.
        header = ""
        pieces = _pieces(block.text, block.kind)
        if block.kind == "table" and len(pieces) > 2:
            header = full_text[start + pieces[0][0] : start + pieces[1][1]]  # header + separator row
            pieces = pieces[2:]
        log.info("block_split", doc_id=doc.doc_id, kind=block.kind, tokens=tokens, pieces=len(pieces))
        for s, e in pieces:
            piece_tokens = count(full_text[start + s : start + e]) + (count(header) if header else 0)
            units.append(_Unit(start + s, start + e, piece_tokens, section, clause, block.page, header))
    return units


def chunk_document(
    doc: ParsedDocument, count: TokenCounter, max_tokens: int, overlap_ratio: float
) -> tuple[str, list[Chunk]]:
    """Return the document's cleaned full text and its chunks."""
    full_text, spans = build_full_text(doc)
    units = _units(doc, full_text, spans, count, max_tokens)
    overlap_budget = int(max_tokens * overlap_ratio)

    groups: list[list[_Unit]] = []
    current: list[_Unit] = []
    for unit in units:
        same_section = not current or current[0].section == unit.section
        same_table_split = not current or current[-1].header == unit.header
        fits = sum(u.tokens for u in current) + unit.tokens <= max_tokens
        if current and (not same_section or not fits or not same_table_split):
            groups.append(current)
            carry: list[_Unit] = []
            if same_section and same_table_split:  # overlap only within a section
                for prev in reversed(current):
                    if sum(u.tokens for u in carry) + prev.tokens > overlap_budget:
                        break
                    carry.insert(0, prev)
            if sum(u.tokens for u in carry) + unit.tokens > max_tokens:
                carry = []
            current = carry
        current.append(unit)
    if current:
        groups.append(current)

    chunks: list[Chunk] = []
    seen_hashes: set[str] = set()
    for group in groups:
        first, last = group[0], group[-1]
        body = full_text[first.start : last.end]
        text = f"{first.header}\n{body}" if first.header else body
        h = content_hash(text)
        if h in seen_hashes:  # chunk-level dedup within a document (e.g. repeated annex pages)
            log.info("duplicate_chunk_skipped", doc_id=doc.doc_id, start=first.start)
            continue
        seen_hashes.add(h)
        clauses = list(dict.fromkeys(u.clause for u in group if u.clause))
        section = first.section
        seq = len(chunks)
        prefix = f"{doc.title}\nSection: {section}\n\n" if section else f"{doc.title}\n\n"
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}:{seq:04d}:{h[:10]}",
                doc_id=doc.doc_id,
                doc_type=doc.doc_type,
                seq=seq,
                text=text,
                embedded_text=prefix + text,
                section=section,
                clause=",".join(clauses) or None,
                page=first.page,
                char_start=first.start,
                char_end=last.end,
                content_hash=h,
                token_count=count(prefix + text),
            )
        )
    return full_text, chunks
