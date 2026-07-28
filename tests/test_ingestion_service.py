from unittest.mock import MagicMock, patch
import fitz
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import SessionLocal, init_database
from app.models import Document, DocumentChunk
from app.services.ingestion_service import IngestionServiceError, ingest_document


def create_sample_pdf_bytes(pages_text: list[str]) -> bytes:
    """Helper to generate sample PDF bytes for testing."""
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page(width=595, height=842)
        if text:
            rect = fitz.Rect(50, 50, 545, 792)
            page.insert_textbox(rect, text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


from sqlalchemy import text


@pytest.fixture(autouse=True)
def setup_db():
    """Ensure clean database tables for each test."""
    init_database()
    with SessionLocal() as db:
        db.execute(text("DELETE FROM document_chunks;"))
        db.execute(text("DELETE FROM documents;"))
        db.commit()



def test_successful_ingestion() -> None:
    pdf_bytes = create_sample_pdf_bytes(["Page 1 support text.", "Page 2 warranty details."])

    with SessionLocal() as db:
        result = ingest_document(db, pdf_bytes, "support_manual.pdf")

        assert result["status"] == "ingested"
        assert result["filename"] == "support_manual.pdf"
        assert result["page_count"] == 2
        assert result["chunk_count"] == 2

        # Verify DB records
        doc = db.scalars(select(Document).where(Document.filename == "support_manual.pdf")).first()
        assert doc is not None
        assert doc.page_count == 2
        assert len(doc.chunks) == 2


def test_duplicate_upload() -> None:
    pdf_bytes = create_sample_pdf_bytes(["Unique policy text for hash testing."])

    with SessionLocal() as db1:
        res1 = ingest_document(db1, pdf_bytes, "policy.pdf")
        assert res1["status"] == "ingested"

    with SessionLocal() as db2:
        res2 = ingest_document(db2, pdf_bytes, "policy.pdf")
        assert res2["status"] == "duplicate"
        assert res2["document_id"] == res1["document_id"]

        total_docs = db2.scalars(select(Document)).all()
        assert len(total_docs) == 1



def test_parser_failure() -> None:
    invalid_bytes = b"NOT_A_VALID_PDF"

    with SessionLocal() as db:
        with pytest.raises(IngestionServiceError, match="PDF parsing error"):
            ingest_document(db, invalid_bytes, "corrupt.pdf")


@patch("app.services.ingestion_service.create_embeddings")
def test_embedding_failure(mock_create_embeddings: MagicMock) -> None:
    pdf_bytes = create_sample_pdf_bytes(["Sample text for embedding failure."])
    mock_create_embeddings.side_effect = Exception("Embedding service unreachable")

    with SessionLocal() as db:
        with pytest.raises(IngestionServiceError, match="Embedding service error"):
            ingest_document(db, pdf_bytes, "sample.pdf")

        # Verify no orphaned document was committed
        total_docs = db.scalars(select(Document)).all()
        assert len(total_docs) == 0


def test_database_failure_with_rollback() -> None:
    pdf_bytes = create_sample_pdf_bytes(["Valid text for db error rollback."])

    mock_db = MagicMock(spec=Session)
    mock_db.scalars.return_value.first.return_value = None
    mock_db.commit.side_effect = Exception("Database constraint or lock failure")

    with pytest.raises(IngestionServiceError, match="Database insertion failed"):
        ingest_document(mock_db, pdf_bytes, "fail.pdf")

    mock_db.rollback.assert_called_once()


def test_correct_document_and_chunk_counts() -> None:
    pdf_bytes = create_sample_pdf_bytes([
        "Page 1 paragraph text content.",
        "Page 2 paragraph text content.",
        "Page 3 paragraph text content.",
    ])

    with SessionLocal() as db:
        result = ingest_document(db, pdf_bytes, "multi_page.pdf")

        assert result["page_count"] == 3
        assert result["chunk_count"] == 3

        chunks = db.scalars(select(DocumentChunk).where(DocumentChunk.filename == "multi_page.pdf")).all()
        assert len(chunks) == 3
        assert [c.page_number for c in chunks] == [1, 2, 3]
        assert [c.chunk_index for c in chunks] == [0, 1, 2]
