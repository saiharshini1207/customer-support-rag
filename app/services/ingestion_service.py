"""Document ingestion service connecting PDF parsing, chunking, batched embeddings, and database persistence."""

import hashlib
import logging
from pathlib import Path
from typing import Union
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.ingestion.chunker import chunk_pages
from app.ingestion.parser import parse_pdf
from app.models import Document, DocumentChunk
from app.repositories.knowledge_repository import _serialize_embedding
from app.retrieval.embeddings import create_embeddings

logger = logging.getLogger(__name__)


class IngestionServiceError(Exception):
    """Custom exception raised when document ingestion fails."""

    pass


def compute_file_hash(file_bytes: bytes) -> str:
    """Computes the SHA-256 hash of raw file bytes."""
    return hashlib.sha256(file_bytes).hexdigest()


def ingest_document(
    db: Session,
    file_bytes_or_path: Union[bytes, Path],
    filename: str,
) -> dict:
    """Ingests a PDF document from raw bytes or file Path into the knowledge base.

    Workflow:
    1. Receive filename and PDF bytes.
    2. Compute SHA-256 file hash.
    3. Check whether exact file hash already exists in database.
    4. If exists, return duplicate status with existing document ID.
    5. Parse PDF page by page (parse_pdf).
    6. Chunk parsed pages (chunk_pages).
    7. Generate embeddings in batches (create_embeddings).
    8. Insert one Document record.
    9. Insert all DocumentChunk records.
    10. Commit only after every insert succeeds.
    11. Roll back transaction if any step fails.

    Args:
        db: Active SQLAlchemy database session.
        file_bytes_or_path: Raw PDF bytes or Path object.
        filename: Name of the uploaded PDF file.

    Returns:
        Dict containing document_id, filename, page_count, chunk_count, and status.

    Raises:
        IngestionServiceError: If parsing, chunking, embedding, or database operations fail.
    """
    if isinstance(file_bytes_or_path, Path):
        try:
            file_bytes = file_bytes_or_path.read_bytes()
        except Exception as err:
            raise IngestionServiceError(f"Failed to read file from path: {err}") from err
    else:
        file_bytes = file_bytes_or_path

    if not file_bytes:
        raise IngestionServiceError("Cannot ingest empty file bytes.")

    filename = filename or "document.pdf"
    file_hash = compute_file_hash(file_bytes)

    logger.info("Starting ingestion for %s (SHA-256: %s...)", filename, file_hash[:8])

    # Check for duplicate document by SHA-256 file_hash
    try:
        existing_doc = db.scalars(
            select(Document).where(Document.file_hash == file_hash)
        ).first()
    except Exception as err:
        db.rollback()
        logger.error("Database query failed while checking duplicate hash: %s", err)
        raise IngestionServiceError(f"Database query error: {err}") from err

    if existing_doc:
        logger.info("Duplicate document detected for %s (ID: %s)", filename, existing_doc.id)
        return {
            "document_id": str(existing_doc.id),
            "filename": existing_doc.filename,
            "page_count": existing_doc.page_count,
            "chunk_count": existing_doc.chunk_count,
            "status": "duplicate",
        }

    # Step 1: Parse PDF
    try:
        pages = parse_pdf(file_bytes)
    except Exception as err:
        logger.error("PDF parsing failed for %s: %s", filename, err)
        raise IngestionServiceError(f"PDF parsing error: {err}") from err

    page_count = len(pages)

    # Step 2: Chunk pages
    try:
        chunks = chunk_pages(
            pages=pages,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )
    except Exception as err:
        logger.error("Document chunking failed for %s: %s", filename, err)
        raise IngestionServiceError(f"Document chunking error: {err}") from err

    if not chunks:
        raise IngestionServiceError("No searchable chunks produced from document.")

    chunk_count = len(chunks)

    # Step 3: Generate embeddings in batches
    chunk_texts = [c.content for c in chunks]
    try:
        embeddings = create_embeddings(chunk_texts)
    except Exception as err:
        logger.error("Embedding generation failed for %s: %s", filename, err)
        raise IngestionServiceError(f"Embedding service error: {err}") from err

    # Step 4: Validate embedding dimensions
    expected_dim = settings.embedding_dimensions
    for idx, emb in enumerate(embeddings):
        if len(emb) != expected_dim:
            err_msg = f"Vector dimension mismatch at chunk index {idx}: expected {expected_dim}, got {len(emb)}"
            logger.error(err_msg)
            raise IngestionServiceError(err_msg)

    # Step 5: Save atomically to database
    try:
        document_id = uuid4()
        document = Document(
            id=document_id,
            filename=filename,
            file_hash=file_hash,
            page_count=page_count,
            chunk_count=chunk_count,
        )
        db.add(document)

        for chunk, embedding in zip(chunks, embeddings, strict=True):
            db.add(
                DocumentChunk(
                    id=uuid4(),
                    document_id=document_id,
                    filename=filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    embedding=_serialize_embedding(embedding),
                )
            )

        db.commit()
        logger.info(
            "Successfully ingested document %s (%d pages, %d chunks)",
            filename,
            page_count,
            chunk_count,
        )

        return {
            "document_id": str(document_id),
            "filename": filename,
            "page_count": page_count,
            "chunk_count": chunk_count,
            "status": "ingested",
        }

    except Exception as err:
        db.rollback()
        logger.error("Database insertion failed for %s: %s", filename, err)
        raise IngestionServiceError(f"Database insertion failed: {err}") from err
