"""Question answering service orchestrating semantic chunk retrieval, LLM response generation, and audit logging."""

import logging
import time

from sqlalchemy.orm import Session

from app.config import settings
from app.generation.answer_service import generate_answer
from app.repositories.knowledge_repository import KnowledgeRepository
from app.retrieval.retriever import retrieve_similar_chunks
from app.schemas import QuestionResponse, SourceResult

logger = logging.getLogger(__name__)

UNSUPPORTED_ANSWER = (
    "I could not find the answer in the support documents. "
    "Please rephrase your question or contact support for further help."
)


def ask_question(
    db: Session,
    question: str,
) -> QuestionResponse:
    """Answers a customer support question grounded in indexed document chunks.

    Args:
        db: Active SQLAlchemy session.
        question: Non-empty question string.

    Returns:
        QuestionResponse with generated answer, latency in ms, and list of citation sources.

    Raises:
        ValueError: If question is empty or whitespace-only.
        RetrievalError: If database or vector search operations fail.
    """
    if not question or not question.strip():
        raise ValueError("Question text cannot be empty.")

    started_at = time.perf_counter()
    repository = KnowledgeRepository(db)

    # Use low similarity threshold if using mock key in development/test
    effective_threshold = (
        0.10
        if not settings.openai_api_key or settings.openai_api_key.strip() in ("replace_me", "your_key_here")
        else settings.similarity_threshold
    )

    relevant_chunks = retrieve_similar_chunks(
        db=db,
        question=question,
        top_k=settings.top_k,
        similarity_threshold=effective_threshold,
    )

    if not relevant_chunks:
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        repository.log_query(
            question=question,
            answer=UNSUPPORTED_ANSWER,
            retrieved_chunk_ids=[],
            latency_ms=latency_ms,
        )
        logger.info("Unsupported question handled in %d ms: %s", latency_ms, question)
        return QuestionResponse(
            answer=UNSUPPORTED_ANSWER,
            latency_ms=latency_ms,
            sources=[],
        )

    generation_result = generate_answer(
        question=question,
        retrieved_chunks=relevant_chunks,
    )

    latency_ms = int((time.perf_counter() - started_at) * 1000)
    repository.log_query(
        question=question,
        answer=generation_result["answer"],
        retrieved_chunk_ids=[chunk["id"] for chunk in relevant_chunks],
        latency_ms=latency_ms,
    )

    logger.info("Answered question in %d ms with %d sources", latency_ms, len(relevant_chunks))

    return QuestionResponse(
        answer=generation_result["answer"],
        latency_ms=latency_ms,
        sources=[
            SourceResult(
                filename=source["filename"],
                page_number=source["page_number"],
                similarity=source["similarity"],
            )
            for source in generation_result["sources"]
        ],
    )
