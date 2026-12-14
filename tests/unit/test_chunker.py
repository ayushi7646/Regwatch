import itertools
from pathlib import Path

import pytest

from ingestion.chunker import chunk_document, content_hash
from ingestion.models import Block, ParsedDocument
from ingestion.parsers import parse_markdown
from tests.fakes import word_count

POLICIES = Path(__file__).resolve().parents[2] / "data" / "policies"


def _doc(blocks: list[Block]) -> ParsedDocument:
    return ParsedDocument(doc_id="d1", doc_type="policy", title="Test Policy", source_path="x", blocks=blocks)


@pytest.mark.parametrize("path", sorted(POLICIES.glob("*.md")), ids=lambda p: p.stem)
def test_chunk_text_is_exact_slice_of_full_text(path: Path) -> None:
    doc = parse_markdown(path, "policy")
    full, chunks = chunk_document(doc, word_count, max_tokens=450, overlap_ratio=0.12)
    assert chunks
    for c in chunks:
        assert full[c.char_start : c.char_end] == c.text
        assert c.embedded_text.startswith(doc.title)
        assert c.content_hash == content_hash(c.text)


def test_chunks_never_cross_sections() -> None:
    doc = parse_markdown(POLICIES / "nw-kyc-policy.md", "policy")
    _, chunks = chunk_document(doc, word_count, max_tokens=450, overlap_ratio=0.12)
    for c in chunks:
        clauses = c.clause.split(",") if c.clause else []
        assert len({cl.split(".")[0] for cl in clauses}) <= 1, c.clause


def test_section_title_and_clause_metadata() -> None:
    doc = parse_markdown(POLICIES / "nw-kyc-policy.md", "policy")
    _, chunks = chunk_document(doc, word_count, max_tokens=450, overlap_ratio=0.12)
    periodic = next(c for c in chunks if c.section == "6. Periodic Updation of KYC")
    assert periodic.clause == "6.1,6.2,6.3"
    assert "Section: 6. Periodic Updation of KYC" in periodic.embedded_text


def test_respects_token_ceiling_and_overlaps_within_section() -> None:
    def para(tag: str) -> str:
        return " ".join(f"Sentence {tag} number {i} has eight words." for i in range(60))  # 480 words

    blocks = [
        Block("heading", "1. Big Section", level=2),
        Block("text", "1.1 " + para("one")),
        Block("text", "1.2 " + para("two")),
    ]
    _, chunks = chunk_document(_doc(blocks), word_count, max_tokens=100, overlap_ratio=0.15)
    assert len(chunks) > 8
    assert all(word_count(c.text) <= 100 for c in chunks)
    # consecutive chunks overlap: the next chunk starts before the previous one ends
    overlapping = sum(1 for a, b in itertools.pairwise(chunks) if b.char_start < a.char_end)
    assert overlapping >= len(chunks) - 2


def test_no_overlap_across_sections() -> None:
    blocks = [
        Block("heading", "1. A", level=2),
        Block("text", "1.1 " + "alpha " * 80),
        Block("heading", "2. B", level=2),
        Block("text", "2.1 " + "beta " * 80),
    ]
    _, chunks = chunk_document(_doc(blocks), word_count, max_tokens=100, overlap_ratio=0.2)
    assert [c.section for c in chunks] == ["1. A", "2. B"]
    assert "alpha" not in chunks[1].text


def test_small_table_kept_whole() -> None:
    table = "| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"
    blocks = [Block("heading", "1. T", level=2), Block("text", "1.1 intro"), Block("table", table)]
    _, chunks = chunk_document(_doc(blocks), word_count, max_tokens=100, overlap_ratio=0.1)
    assert len(chunks) == 1
    assert table in chunks[0].text


def test_oversized_table_split_by_rows_with_header_repeated() -> None:
    rows = "\n".join(f"| record type {i} with many words here | {i} years |" for i in range(40))
    table = "| Record | Period |\n|---|---|\n" + rows
    blocks = [Block("heading", "2. Retention", level=2), Block("table", table)]
    _, chunks = chunk_document(_doc(blocks), word_count, max_tokens=60, overlap_ratio=0.1)
    assert len(chunks) > 3
    for c in chunks:
        assert c.text.startswith("| Record | Period |\n|---|---|")
        assert all(line.startswith("|") for line in c.text.splitlines())  # never cut mid-row


def test_duplicate_chunks_within_document_are_dropped() -> None:
    blocks = [
        Block("heading", "1. A", level=2),
        Block("text", "1.1 same text"),
        Block("heading", "1. A", level=2),
        Block("text", "1.1 same text"),
    ]
    _, chunks = chunk_document(_doc(blocks), word_count, max_tokens=100, overlap_ratio=0.1)
    assert len(chunks) == 1


def test_content_hash_ignores_whitespace_and_case() -> None:
    assert content_hash("The  Company\nshall") == content_hash("the company shall")
