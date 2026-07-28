from unittest.mock import MagicMock, patch

from app.schemas import QuestionResponse
from app.services.question_service import UNSUPPORTED_ANSWER, ask_question


@patch("app.services.question_service.generate_answer")
@patch("app.services.question_service.retrieve_similar_chunks")
def test_ask_question_returns_grounded_answer(
    mock_retrieve_chunks: MagicMock,
    mock_generate_answer: MagicMock,
) -> None:
    mock_retrieve_chunks.return_value = [
        {
            "id": "chunk-1",
            "document_id": "doc-1",
            "filename": "faq.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "content": "Reset your password from the login page.",
            "similarity": 0.92,
        }
    ]
    mock_generate_answer.return_value = {
        "answer": "Use the password reset link.",
        "latency_ms": 50,
        "sources": [
            {
                "filename": "faq.pdf",
                "page_number": 1,
                "similarity": 0.92,
            }
        ],
    }

    db = MagicMock()
    repository = MagicMock()

    with patch(
        "app.services.question_service.KnowledgeRepository",
        return_value=repository,
    ):
        response = ask_question(db=db, question="How do I reset my password?")

    assert isinstance(response, QuestionResponse)
    assert "password reset" in response.answer.lower()
    assert response.sources[0].filename == "faq.pdf"
    repository.log_query.assert_called_once()


@patch("app.services.question_service.retrieve_similar_chunks")
def test_ask_question_rejects_unsupported_queries(
    mock_retrieve_chunks: MagicMock,
) -> None:
    # No relevant chunks retrieved (empty list returned below threshold)
    mock_retrieve_chunks.return_value = []

    db = MagicMock()
    repository = MagicMock()

    with patch(
        "app.services.question_service.KnowledgeRepository",
        return_value=repository,
    ):
        response = ask_question(db=db, question="What is the stock price?")

    assert response.answer == UNSUPPORTED_ANSWER
    assert response.sources == []
