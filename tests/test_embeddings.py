from unittest.mock import MagicMock
import pytest
from openai import AuthenticationError, RateLimitError

from app.config import settings
from app.retrieval.embeddings import EmbeddingServiceError, create_embeddings


def test_successful_batch_embedding() -> None:
    mock_client = MagicMock()
    # Batch 1 response (2 items)
    mock_item1 = MagicMock(index=0, embedding=[0.1] * settings.embedding_dimensions)
    mock_item2 = MagicMock(index=1, embedding=[0.2] * settings.embedding_dimensions)
    mock_response = MagicMock(data=[mock_item1, mock_item2])
    mock_client.embeddings.create.return_value = mock_response

    texts = ["First chunk content", "Second chunk content"]
    embeddings = create_embeddings(texts, batch_size=2, client=mock_client)

    assert len(embeddings) == 2
    assert embeddings[0] == [0.1] * settings.embedding_dimensions
    assert embeddings[1] == [0.2] * settings.embedding_dimensions
    mock_client.embeddings.create.assert_called_once()


def test_correct_ordering() -> None:
    mock_client = MagicMock()
    # Return out-of-order data items (index 1 then index 0)
    mock_item0 = MagicMock(index=0, embedding=[0.0] * settings.embedding_dimensions)
    mock_item1 = MagicMock(index=1, embedding=[1.0] * settings.embedding_dimensions)
    mock_response = MagicMock(data=[mock_item1, mock_item0])
    mock_client.embeddings.create.return_value = mock_response

    texts = ["Item A", "Item B"]
    embeddings = create_embeddings(texts, client=mock_client)

    # Must be sorted by index 0 then 1
    assert embeddings[0] == [0.0] * settings.embedding_dimensions
    assert embeddings[1] == [1.0] * settings.embedding_dimensions


def test_empty_input_rejection() -> None:
    # Empty list
    with pytest.raises(ValueError, match="Cannot generate embeddings for an empty text list"):
        create_embeddings([])

    # List containing empty / whitespace string
    with pytest.raises(ValueError, match="Cannot generate embeddings for empty text strings"):
        create_embeddings(["Valid text", "   "])


def test_temporary_failure_followed_by_successful_retry() -> None:
    mock_client = MagicMock()
    mock_item = MagicMock(index=0, embedding=[0.5] * settings.embedding_dimensions)
    success_response = MagicMock(data=[mock_item])

    # First call raises RateLimitError, second succeeds
    dummy_response = MagicMock(status_code=429, headers={}, body={})
    mock_client.embeddings.create.side_effect = [
        RateLimitError("Rate limit exceeded", response=dummy_response, body=None),
        success_response,
    ]

    embeddings = create_embeddings(["Retry test text"], client=mock_client)
    assert len(embeddings) == 1
    assert embeddings[0] == [0.5] * settings.embedding_dimensions
    assert mock_client.embeddings.create.call_count == 2


def test_permanent_failure() -> None:
    mock_client = MagicMock()
    dummy_response = MagicMock(status_code=401, headers={}, body={})
    mock_client.embeddings.create.side_effect = AuthenticationError(
        "Invalid API key", response=dummy_response, body=None
    )

    with pytest.raises(EmbeddingServiceError, match="Embedding request failed"):
        create_embeddings(["Authentication test text"], client=mock_client)


def test_unexpected_vector_dimension() -> None:
    mock_client = MagicMock()
    # Return vector of length 10 instead of 1536
    mock_item = MagicMock(index=0, embedding=[0.1] * 10)
    mock_response = MagicMock(data=[mock_item])
    mock_client.embeddings.create.return_value = mock_response

    with pytest.raises(EmbeddingServiceError, match="Vector dimension mismatch"):
        create_embeddings(["Dimension test text"], client=mock_client)
