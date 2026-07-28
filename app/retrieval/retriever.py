"""Semantic retrieval service module querying document chunks using vector embeddings and similarity search."""

import logging
import time
from typing import Optional

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import settings
from app.repositories.knowledge_repository import KnowledgeRepository
from app.retrieval.embeddings import create_embedding
from app.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class RetrievalError(Exception):
    """Exception raised when semantic retrieval fails due to database or system error."""

    pass


def _deduplicate_chunks(chunks: list[dict]) -> list[dict]:
    """Filters out duplicate or near-identical chunk texts while preserving order."""
    unique: list[dict] = []
    seen_contents: set[str] = set()

    for chunk in chunks:
        content_key = " ".join(chunk["content"].strip().lower().split())
        if content_key in seen_contents:
            continue
        seen_contents.add(content_key)
        unique.append(chunk)

    return unique


def _trim_chunks_to_max_chars(chunks: list[dict], max_chars: int) -> list[dict]:
    """Trims retrieved chunks to fit within total maximum context character budget."""
    selected: list[dict] = []
    total_chars = 0

    for chunk in chunks:
        length = len(chunk["content"])
        if total_chars + length > max_chars:
            break
        selected.append(chunk)
        total_chars += length

    return selected


def retrieve_similar_chunks(
    db: Session,
    question: str,
    top_k: Optional[int] = None,
    similarity_threshold: Optional[float] = None,
) -> list[dict]:
    """Retrieves relevant document chunks for a question using vector similarity.

    Workflow:
    1. Validate non-empty question string.
    2. Generate embedding vector for the question text.
    3. Query database using pgvector cosine distance / SQLite fallback.
    4. Apply configurable similarity threshold filter.
    5. Deduplicate identical or near-identical text content.
    6. Limit context length budget.
    7. Log retrieval timing and count (omitting private text).

    Args:
        db: Active SQLAlchemy database session.
        question: User query string.
        top_k: Optional max chunk count (defaults to settings.top_k).
        similarity_threshold: Optional similarity cutoff (defaults to settings.similarity_threshold).

    Returns:
        List of dicts containing id, document_id, filename, page_number, chunk_index, content, similarity.

    Raises:
        ValueError: If question is empty or whitespace-only.
        RetrievalError: If database or embedding query fails.
    """
    if not question or not question.strip():
        raise ValueError("Question text cannot be empty.")

    target_top_k = top_k if top_k is not None else settings.top_k
    target_threshold = (
        similarity_threshold
        if similarity_threshold is not None
        else settings.similarity_threshold
    )

    started_at = time.perf_counter()

    try:
        query_embedding = create_embedding(question)
    except Exception as err:
        logger.error("Failed to generate embedding for query: %s", err)
        raise RetrievalError(f"Embedding generation error: {err}") from err

    try:
        repository = KnowledgeRepository(db)
        candidates = repository.search_similar_chunks(
            query_embedding=query_embedding,
            top_k=target_top_k,
        )
    except SQLAlchemyError as err:
        db.rollback()
        logger.error("Database query error during chunk retrieval: %s", err)
        raise RetrievalError(f"Database error during chunk retrieval: {err}") from err
    except Exception as err:
        logger.error("Unexpected error during chunk retrieval: %s", err)
        raise RetrievalError(f"Retrieval error: {err}") from err

    # Apply similarity threshold
    above_threshold = [
        c for c in candidates if c.get("similarity", 0.0) >= target_threshold
    ]

    # Deduplicate and trim to max context budget
    deduped = _deduplicate_chunks(above_threshold)
    final_chunks = _trim_chunks_to_max_chars(deduped, settings.max_context_chars)

    elapsed_ms = int((time.perf_counter() - started_at) * 1000)
    logger.info(
        "Retrieved %d relevant chunk(s) (from %d candidates) in %d ms (threshold=%.2f).",
        len(final_chunks),
        len(candidates),
        elapsed_ms,
        target_threshold,
    )

    return final_chunks


class Retriever:
    """Class wrapper for vector store and database retrieval operations."""

    def __init__(self, vector_store: Optional[VectorStore] = None) -> None:
        self.vector_store = vector_store or VectorStore()

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[dict]:
        if not query or not query.strip():
            raise ValueError("Question text cannot be empty.")

        embedding = create_embedding(query)
        return self.vector_store.search(
            embedding,
            top_k=top_k or settings.top_k,
        )
