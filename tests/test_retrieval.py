from unittest.mock import MagicMock, patch
import pytest
from sqlalchemy.exc import SQLAlchemyError

from app.retrieval.retriever import RetrievalError, retrieve_similar_chunks


@patch("app.retrieval.retriever.create_embedding")
@patch("app.retrieval.retriever.KnowledgeRepository")
def test_retrieve_relevant_query(
    mock_repo_cls: MagicMock,
    mock_create_embedding: MagicMock,
) -> None:
    mock_create_embedding.return_value = [0.1] * 1536
    mock_repo = MagicMock()
    mock_repo.search_similar_chunks.return_value = [
        {
            "id": "chunk-101",
            "document_id": "doc-1",
            "filename": "warranty.pdf",
            "page_number": 2,
            "chunk_index": 0,
            "content": "Warranty covers hardware defects for 1 year.",
            "similarity": 0.88,
        },
        {
            "id": "chunk-102",
            "document_id": "doc-1",
            "filename": "warranty.pdf",
            "page_number": 3,
            "chunk_index": 1,
            "content": "Excludes accidental damage or spills.",
            "similarity": 0.75,
        },
    ]
    mock_repo_cls.return_value = mock_repo

    db_session = MagicMock()
    results = retrieve_similar_chunks(
        db=db_session,
        question="What is covered under warranty?",
        top_k=5,
        similarity_threshold=0.5,
    )

    assert len(results) == 2
    assert results[0]["filename"] == "warranty.pdf"
    assert results[0]["page_number"] == 2
    assert results[0]["similarity"] == 0.88
    assert results[1]["page_number"] == 3


@patch("app.retrieval.retriever.create_embedding")
@patch("app.retrieval.retriever.KnowledgeRepository")
def test_retrieve_no_relevant_results(
    mock_repo_cls: MagicMock,
    mock_create_embedding: MagicMock,
) -> None:
    mock_create_embedding.return_value = [0.1] * 1536
    mock_repo = MagicMock()
    # Chunks with similarity below threshold
    mock_repo.search_similar_chunks.return_value = [
        {
            "id": "chunk-201",
            "document_id": "doc-2",
            "filename": "faq.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "content": "Unrelated topic content.",
            "similarity": 0.15,
        }
    ]
    mock_repo_cls.return_value = mock_repo

    db_session = MagicMock()
    results = retrieve_similar_chunks(
        db=db_session,
        question="What is the refund timeline?",
        similarity_threshold=0.5,
    )

    assert len(results) == 0


@patch("app.retrieval.retriever.create_embedding")
@patch("app.retrieval.retriever.KnowledgeRepository")
def test_retrieve_threshold_behavior(
    mock_repo_cls: MagicMock,
    mock_create_embedding: MagicMock,
) -> None:
    mock_create_embedding.return_value = [0.1] * 1536
    mock_repo = MagicMock()
    mock_repo.search_similar_chunks.return_value = [
        {
            "id": "chunk-1",
            "document_id": "doc-1",
            "filename": "doc.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "content": "High relevance text",
            "similarity": 0.90,
        },
        {
            "id": "chunk-2",
            "document_id": "doc-1",
            "filename": "doc.pdf",
            "page_number": 1,
            "chunk_index": 1,
            "content": "Medium relevance text",
            "similarity": 0.40,
        },
    ]
    mock_repo_cls.return_value = mock_repo

    db_session = MagicMock()

    # Strict threshold 0.80 -> returns only chunk-1
    res_high = retrieve_similar_chunks(db=db_session, question="Test query", similarity_threshold=0.80)
    assert len(res_high) == 1
    assert res_high[0]["id"] == "chunk-1"

    # Lenient threshold 0.30 -> returns both chunks
    res_low = retrieve_similar_chunks(db=db_session, question="Test query", similarity_threshold=0.30)
    assert len(res_low) == 2


@patch("app.retrieval.retriever.create_embedding")
@patch("app.retrieval.retriever.KnowledgeRepository")
def test_retrieve_top_k_limit(
    mock_repo_cls: MagicMock,
    mock_create_embedding: MagicMock,
) -> None:
    mock_create_embedding.return_value = [0.1] * 1536
    mock_repo = MagicMock()
    mock_repo_cls.return_value = mock_repo

    db_session = MagicMock()
    retrieve_similar_chunks(db=db_session, question="Top K query test", top_k=2, similarity_threshold=0.1)

    mock_repo.search_similar_chunks.assert_called_once_with(
        query_embedding=[0.1] * 1536,
        top_k=2,
    )


@patch("app.retrieval.retriever.create_embedding")
@patch("app.retrieval.retriever.KnowledgeRepository")
def test_retrieve_citation_metadata(
    mock_repo_cls: MagicMock,
    mock_create_embedding: MagicMock,
) -> None:
    mock_create_embedding.return_value = [0.1] * 1536
    mock_repo = MagicMock()
    mock_repo.search_similar_chunks.return_value = [
        {
            "id": "chunk-xyz",
            "document_id": "doc-abc",
            "filename": "terms_and_conditions.pdf",
            "page_number": 12,
            "chunk_index": 3,
            "content": "Terms of service terms text.",
            "similarity": 0.85,
        }
    ]
    mock_repo_cls.return_value = mock_repo

    db_session = MagicMock()
    results = retrieve_similar_chunks(db=db_session, question="What are the terms?", similarity_threshold=0.5)

    assert len(results) == 1
    item = results[0]
    assert item["id"] == "chunk-xyz"
    assert item["document_id"] == "doc-abc"
    assert item["filename"] == "terms_and_conditions.pdf"
    assert item["page_number"] == 12
    assert item["chunk_index"] == 3
    assert item["similarity"] == 0.85


def test_retrieve_empty_question_rejection() -> None:
    db_session = MagicMock()

    with pytest.raises(ValueError, match="Question text cannot be empty"):
        retrieve_similar_chunks(db=db_session, question="")

    with pytest.raises(ValueError, match="Question text cannot be empty"):
        retrieve_similar_chunks(db=db_session, question="   ")


@patch("app.retrieval.retriever.create_embedding")
@patch("app.retrieval.retriever.KnowledgeRepository")
def test_retrieve_database_failure(
    mock_repo_cls: MagicMock,
    mock_create_embedding: MagicMock,
) -> None:
    mock_create_embedding.return_value = [0.1] * 1536
    mock_repo = MagicMock()
    mock_repo.search_similar_chunks.side_effect = SQLAlchemyError("Database connection lost")
    mock_repo_cls.return_value = mock_repo

    db_session = MagicMock()
    with pytest.raises(RetrievalError, match="Database error during chunk retrieval"):
        retrieve_similar_chunks(db=db_session, question="Failure query")
