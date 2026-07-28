"""PDF parsing module for extracting page-by-page searchable text using PyMuPDF."""

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import fitz


@dataclass
class ParsedPage:
    """Represents a single parsed page with one-based page number and extracted text."""

    page_number: int
    text: str


def parse_pdf(pdf_source: Union[bytes, Path, str]) -> list[ParsedPage]:
    """Parses PDF content from bytes, Path, or file path string using PyMuPDF.

    Extracts text page by page, preserves 1-based page numbers, normalizes whitespace,
    ignores empty pages, and raises a ValueError if invalid or if no searchable text exists.

    Args:
        pdf_source: Raw PDF bytes or Path/str path to a PDF file.

    Returns:
        List of ParsedPage objects containing 1-based page numbers and cleaned text.

    Raises:
        ValueError: If PDF source is invalid bytes/file or contains no searchable text.
    """
    pages: list[ParsedPage] = []

    try:
        if isinstance(pdf_source, bytes):
            if not pdf_source:
                raise ValueError("PDF content bytes are empty.")
            document = fitz.open(stream=pdf_source, filetype="pdf")
        else:
            document = fitz.open(Path(pdf_source))
    except Exception as error:
        if isinstance(error, ValueError):
            raise error
        raise ValueError(f"Failed to open PDF document: {error}") from error

    try:
        with document:
            for page_index, page in enumerate(document):
                raw_text = page.get_text("text")
                normalized_text = " ".join(raw_text.split())

                if normalized_text:
                    pages.append(
                        ParsedPage(
                            page_number=page_index + 1,
                            text=normalized_text,
                        )
                    )
    except Exception as error:
        if isinstance(error, ValueError):
            raise error
        raise ValueError(f"Failed to parse PDF document pages: {error}") from error

    if not pages:
        raise ValueError(
            "No searchable text was found. The PDF may be empty or require OCR."
        )

    return pages