import pytest

from app.ingestion.chunker import TextChunk, chunk_pages, chunk_text
from app.ingestion.parser import ParsedPage


def test_short_text_producing_one_chunk() -> None:
    text = "Short customer support policy statement."
    chunks = chunk_text(text, page_number=1, chunk_size=700, overlap=100)

    assert len(chunks) == 1
    assert isinstance(chunks[0], TextChunk)
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].content == "Short customer support policy statement."


def test_long_text_producing_multiple_chunks() -> None:
    # 30 sentences (~1500 chars)
    long_text = " ".join([f"Sentence {i} contains important information for users." for i in range(1, 31)])
    chunks = chunk_text(long_text, page_number=1, chunk_size=300, overlap=50)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.content) <= 300


def test_correct_overlap() -> None:
    sentence1 = "Alpha beta gamma delta epsilon. " * 10
    sentence2 = "Zeta eta theta iota kappa. " * 10
    text = sentence1 + sentence2

    chunks = chunk_text(text, page_number=1, chunk_size=250, overlap=60)
    assert len(chunks) >= 2

    # Check that words from end of chunk 0 appear in start of chunk 1
    chunk0_words = set(chunks[0].content.split()[-5:])
    chunk1_words = set(chunks[1].content.split()[:10])
    overlap_intersection = chunk0_words.intersection(chunk1_words)
    assert len(overlap_intersection) > 0


def test_page_number_preservation() -> None:
    pages = [
        ParsedPage(page_number=5, text="Page 5 content regarding warranty returns."),
        ParsedPage(page_number=12, text="Page 12 content regarding shipping SLA."),
    ]
    chunks = chunk_pages(pages, chunk_size=700, overlap=100)

    assert len(chunks) == 2
    assert chunks[0].page_number == 5
    assert chunks[1].page_number == 12


def test_sequential_chunk_indices_across_multiple_pages() -> None:
    page1_text = " ".join([f"P1 sentence {i} details system settings." for i in range(1, 20)])
    page2_text = " ".join([f"P2 sentence {i} details network settings." for i in range(1, 20)])

    pages = [
        ParsedPage(page_number=1, text=page1_text),
        ParsedPage(page_number=2, text=page2_text),
    ]

    chunks = chunk_pages(pages, chunk_size=300, overlap=50)

    assert len(chunks) >= 4
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks)))  # Strictly 0, 1, 2, 3...


def test_empty_page_behavior() -> None:
    pages = [
        ParsedPage(page_number=1, text="Valid page content."),
        ParsedPage(page_number=2, text="   "),  # Empty whitespace page
        ParsedPage(page_number=3, text="Another valid page content."),
    ]

    chunks = chunk_pages(pages, chunk_size=700, overlap=100)

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0
    assert chunks[1].page_number == 3
    assert chunks[1].chunk_index == 1  # Index is 1, skipping empty page cleanly


def test_invalid_chunk_settings() -> None:
    # Invalid chunk_size <= 0
    with pytest.raises(ValueError, match="chunk_size must be greater than zero"):
        chunk_text("Some text", chunk_size=0)

    with pytest.raises(ValueError, match="chunk_size must be greater than zero"):
        chunk_text("Some text", chunk_size=-100)

    # Invalid overlap < 0
    with pytest.raises(ValueError, match="overlap must be non-negative"):
        chunk_text("Some text", chunk_size=700, overlap=-10)

    # Invalid overlap >= chunk_size
    with pytest.raises(ValueError, match="overlap must be non-negative and smaller than chunk_size"):
        chunk_text("Some text", chunk_size=700, overlap=700)

    with pytest.raises(ValueError, match="overlap must be non-negative and smaller than chunk_size"):
        chunk_text("Some text", chunk_size=700, overlap=800)
