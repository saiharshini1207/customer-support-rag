"""Text chunking module for splitting parsed document pages into overlapping chunks."""

import re
from dataclasses import dataclass
from typing import Sequence

from app.ingestion.parser import ParsedPage


@dataclass
class TextChunk:
    """Represents a single chunk of text with metadata."""

    page_number: int
    chunk_index: int
    content: str


def _find_split_point(text: str, start: int, max_end: int) -> int:
    """Finds the best split boundary (sentence or word boundary) near max_end."""
    if max_end >= len(text):
        return len(text)

    search_window_start = max(start + 1, max_end - 150)
    window = text[search_window_start:max_end]

    # Look for sentence boundary endings (. , ? , ! ) in window
    sentence_matches = [m.end() for m in re.finditer(r"[.!?]\s+", window)]
    if sentence_matches:
        best_offset = sentence_matches[-1]
        return search_window_start + best_offset

    # Fallback to word boundary space
    space_idx = text.rfind(" ", start, max_end)
    if space_idx > start:
        return space_idx

    return max_end


def chunk_text(
    text: str,
    page_number: int = 1,
    chunk_size: int = 700,
    overlap: int = 100,
    start_chunk_index: int = 0,
) -> list[TextChunk]:
    """Splits a single text string into overlapping chunks.

    Args:
        text: Input text string.
        page_number: The 1-based page number.
        chunk_size: Maximum character count per chunk (default: 700).
        overlap: Character overlap between consecutive chunks (default: 100).
        start_chunk_index: Starting sequential index for chunks.

    Returns:
        List of TextChunk objects.

    Raises:
        ValueError: If chunk_size <= 0 or overlap is invalid.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    cleaned_text = " ".join(text.split())
    if not cleaned_text:
        return []

    text_len = len(cleaned_text)
    if text_len <= chunk_size:
        return [
            TextChunk(
                page_number=page_number,
                chunk_index=start_chunk_index,
                content=cleaned_text,
            )
        ]

    chunks: list[TextChunk] = []
    start = 0
    chunk_index = start_chunk_index

    while start < text_len:
        end = start + chunk_size

        if end >= text_len:
            end = text_len
        else:
            end = _find_split_point(cleaned_text, start, end)

        content = cleaned_text[start:end].strip()
        if content:
            chunks.append(
                TextChunk(
                    page_number=page_number,
                    chunk_index=chunk_index,
                    content=content,
                )
            )
            chunk_index += 1

        if end >= text_len:
            break

        next_start = max(start + 1, end - overlap)
        if next_start < end:
            space_idx = cleaned_text.find(" ", next_start, end)
            if space_idx != -1 and space_idx < end:
                next_start = space_idx + 1

        start = next_start

    return chunks


def chunk_pages(
    pages: Sequence[ParsedPage],
    chunk_size: int = 700,
    overlap: int = 100,
) -> list[TextChunk]:
    """Splits a sequence of ParsedPage objects into sequential TextChunk objects.

    Each page is chunked independently while maintaining a document-wide sequential chunk_index.

    Args:
        pages: Sequence of ParsedPage objects from the PDF parser.
        chunk_size: Target maximum characters per chunk (default: 700).
        overlap: Character overlap between chunks (default: 100).

    Returns:
        List of TextChunk objects with sequential chunk_index across pages.

    Raises:
        ValueError: If chunk_size <= 0 or overlap is invalid.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    all_chunks: list[TextChunk] = []
    current_chunk_index = 0

    for page in pages:
        page_chunks = chunk_text(
            text=page.text,
            page_number=page.page_number,
            chunk_size=chunk_size,
            overlap=overlap,
            start_chunk_index=current_chunk_index,
        )
        all_chunks.extend(page_chunks)
        current_chunk_index += len(page_chunks)

    return all_chunks