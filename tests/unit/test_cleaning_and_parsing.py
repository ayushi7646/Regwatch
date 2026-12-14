from pathlib import Path

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from ingestion.cleaning import is_page_number, normalize_text, remove_repeated_margins, strip_devanagari
from ingestion.parsers import ParseError, parse_file, parse_markdown

POLICIES = Path(__file__).resolve().parents[2] / "data" / "policies"


def test_normalize_fixes_ligatures_quotes_hyphenation_and_spaces() -> None:
    raw = "ﬁnancial “data”  is regu-\nlated​ here\t\tnow"
    assert normalize_text(raw) == 'financial "data" is regulated here now'


def test_strip_devanagari_keeps_english() -> None:
    assert strip_devanagari("परिपत्र / CIRCULAR") == "/ CIRCULAR"


@pytest.mark.parametrize("line", ["12", "Page 3", "page 3 of 10", "- 4 -", "7/20"])
def test_page_number_lines(line: str) -> None:
    assert is_page_number(line)


@pytest.mark.parametrize("line", ["1.2 The Company shall", "2023 circular", "Rs 100 crore"])
def test_non_page_number_lines(line: str) -> None:
    assert not is_page_number(line)


def test_repeated_headers_and_footers_removed_but_body_kept() -> None:
    words = ["alpha", "bravo", "charlie", "delta"]
    bodies = [[f"{w} paragraph line {k} about {words[(i + k) % 4]}" for k, w in enumerate(words * 2)] for i in range(4)]
    pages = [["RESERVE BANK OF INDIA", "RBI/2024-25/120", *body, f"Page {i + 1} of 4"] for i, body in enumerate(bodies)]
    cleaned = remove_repeated_margins(pages)
    assert cleaned == bodies


def test_markdown_policy_front_matter_and_table_block() -> None:
    doc = parse_markdown(POLICIES / "nw-data-retention-policy.md", "policy")
    assert doc.doc_id == "nw-data-retention-policy"
    assert doc.title == "Records and Data Retention Policy"
    assert doc.effective_date is not None
    assert doc.effective_date.isoformat() == "2023-10-01"
    tables = [b for b in doc.blocks if b.kind == "table"]
    assert len(tables) == 1
    assert tables[0].text.count("\n") == 7  # header + separator + 6 rows, intact in one block


def _make_pdf(path: Path, pages: int = 3, with_table: bool = True) -> None:
    c = canvas.Canvas(str(path), pagesize=A4)
    for i in range(1, pages + 1):
        c.setFont("Helvetica", 10)
        c.drawString(72, 800, "RESERVE BANK OF INDIA")  # running header
        c.drawString(72, 785, "1. Applicability of Directions" if i == 1 else f"{i}. Further Provisions")
        c.drawString(72, 765, f"{i}.1 Regulated entities shall report incidents within six hours on page {i}.")
        if with_table and i == 1:
            x0, y0, w, h = 72, 600, 300, 20
            rows = [("Category", "Period"), ("KYC records", "5 years"), ("Logs", "180 days")]
            for r, (a, b) in enumerate(rows):
                y = y0 - r * h
                c.rect(x0, y - h, w, h)
                c.line(x0 + w / 2, y, x0 + w / 2, y - h)
                c.drawString(x0 + 5, y - 14, a)
                c.drawString(x0 + w / 2 + 5, y - 14, b)
        c.drawString(290, 40, f"Page {i} of {pages}")  # footer
        c.showPage()
    c.save()


def test_pdf_tables_extracted_as_atomic_blocks_and_margins_removed(tmp_path: Path) -> None:
    pdf = tmp_path / "circular.pdf"
    _make_pdf(pdf)
    doc = parse_file(
        pdf,
        "bulletin",
        manifest={"circular.pdf": {"doc_id": "rbi-x", "title": "RBI X", "effective_date": "2024-07-15"}},
    )
    assert doc.doc_id == "rbi-x"
    text = "\n".join(b.text for b in doc.blocks)
    assert "RESERVE BANK OF INDIA" not in text
    assert "Page 1 of 3" not in text
    tables = [b for b in doc.blocks if b.kind == "table"]
    assert len(tables) == 1
    assert "| KYC records | 5 years |" in tables[0].text
    assert "KYC records" not in "\n".join(b.text for b in doc.blocks if b.kind != "table")  # not duplicated
    headings = [b.text for b in doc.blocks if b.kind == "heading"]
    assert "1. Applicability of Directions" in headings


def test_corrupt_pdf_raises_parse_error(tmp_path: Path) -> None:
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"%PDF-1.4 this is not really a pdf \x00\x01")
    with pytest.raises(ParseError):
        parse_file(bad, "bulletin")


def test_unsupported_type_rejected(tmp_path: Path) -> None:
    f = tmp_path / "x.docx"
    f.write_bytes(b"PK")
    with pytest.raises(ParseError):
        parse_file(f, "policy")
