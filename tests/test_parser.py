import fitz
import pytest

from app.ingestion.parser import ParsedPage, parse_pdf


def create_pdf_bytes(pages_text: list[str]) -> bytes:
    """Helper to generate in-memory PDF bytes with given page texts."""
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page(width=595, height=842)
        if text:
            rect = fitz.Rect(50, 50, 545, 792)
            page.insert_textbox(rect, text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_parse_valid_searchable_pdf() -> None:
    pdf_bytes = create_pdf_bytes(["Account Security & Password Reset Policy"])
    pages = parse_pdf(pdf_bytes)

    assert len(pages) == 1
    assert isinstance(pages[0], ParsedPage)
    assert pages[0].page_number == 1
    assert pages[0].text == "Account Security & Password Reset Policy"


def test_parse_empty_pdf_or_no_text() -> None:
    # PDF with blank page (no text)
    blank_pdf = create_pdf_bytes([""])
    with pytest.raises(ValueError, match="No searchable text was found"):
        parse_pdf(blank_pdf)

    # Completely empty bytes
    with pytest.raises(ValueError, match="PDF content bytes are empty"):
        parse_pdf(b"")


def test_parse_multiple_pages() -> None:
    pdf_bytes = create_pdf_bytes([
        "Page One: Technical Overview",
        "Page Two: System Requirements",
        "Page Three: Troubleshooting Steps",
    ])
    pages = parse_pdf(pdf_bytes)

    assert len(pages) == 3
    assert [p.page_number for p in pages] == [1, 2, 3]
    assert pages[0].text == "Page One: Technical Overview"
    assert pages[1].text == "Page Two: System Requirements"
    assert pages[2].text == "Page Three: Troubleshooting Steps"


def test_parse_page_number_preservation() -> None:
    # Page 1 is blank, Page 2 has text, Page 3 has text
    pdf_bytes = create_pdf_bytes(["", "Content on page two", "Content on page three"])
    pages = parse_pdf(pdf_bytes)

    assert len(pages) == 2
    assert pages[0].page_number == 2
    assert pages[0].text == "Content on page two"
    assert pages[1].page_number == 3
    assert pages[1].text == "Content on page three"


def test_parse_invalid_pdf_bytes() -> None:
    invalid_bytes = b"THIS IS NOT A VALID PDF CONTENT"
    with pytest.raises(ValueError, match="Failed to open PDF document"):
        parse_pdf(invalid_bytes)
