from dataclasses import dataclass, field
from datetime import date
from typing import Literal

BlockKind = Literal["heading", "text", "list", "table"]
DocType = Literal["bulletin", "policy"]


@dataclass
class Block:
    """One structural unit of a document. Tables and lists are never split mid-way
    unless a single one exceeds the chunk budget (then rows/items are split, header kept)."""

    kind: BlockKind
    text: str
    page: int | None = None
    level: int = 0  # heading depth; 0 for non-headings


@dataclass
class ParsedDocument:
    doc_id: str
    doc_type: DocType
    title: str
    source_path: str
    blocks: list[Block]
    effective_date: date | None = None
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_type: DocType
    seq: int
    text: str
    embedded_text: str
    section: str | None
    clause: str | None
    page: int | None
    char_start: int
    char_end: int
    content_hash: str
    token_count: int
