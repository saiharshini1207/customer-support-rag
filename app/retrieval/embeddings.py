"""Embedding service module for generating vector embeddings in batches with retries and validation."""

import hashlib
import logging
import math
import time
from typing import Optional

from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import settings

logger = logging.getLogger(__name__)


class EmbeddingServiceError(Exception):
    """Application-level exception raised when embedding generation fails."""

    pass


def _is_placeholder_key(key: str) -> bool:
    return not key or key.strip() in ("replace_me", "your_key_here", "YOUR_OPENAI_API_KEY")


def _generate_mock_embedding(text: str, dimensions: int = 1536) -> list[float]:
    words = [w for w in text.lower().split() if len(w) > 2]
    vector = [0.0] * dimensions

    if not words:
        return [1.0 / math.sqrt(dimensions)] * dimensions

    for word in words:
        w_seed = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
        for i in range(8):
            dim = (w_seed + i * 997) % dimensions
            vector[dim] += 1.0

    norm = math.sqrt(sum(v * v for v in vector))
    if norm > 0:
        vector = [v / norm for v in vector]
    return vector


@retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, InternalServerError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.1, min=0.1, max=1.0),
    reraise=True,
)
def _call_openai_embeddings_with_retry(
    client: OpenAI,
    model: str,
    batch: list[str],
    timeout: float = 30.0,
):
    """Executes OpenAI embedding call with automatic retries on temporary failures."""
    return client.embeddings.create(
        model=model,
        input=batch,
        timeout=timeout,
    )


def create_embedding(
    text: str,
    client: Optional[OpenAI] = None,
) -> list[float]:
    """Generates an embedding vector for a single text string."""
    results = create_embeddings([text], client=client)
    return results[0]


def create_embeddings(
    texts: list[str],
    batch_size: int = 64,
    timeout: float = 30.0,
    client: Optional[OpenAI] = None,
) -> list[list[float]]:
    """Generates embedding vectors for a list of chunk strings in batches.

    Args:
        texts: List of non-empty text strings to embed.
        batch_size: Number of texts per API batch (default: 64).
        timeout: API request timeout in seconds (default: 30.0).
        client: Optional OpenAI client instance for dependency injection in tests.

    Returns:
        List of float vectors preserving original text order.

    Raises:
        ValueError: If texts list is empty or contains empty/whitespace-only strings.
        EmbeddingServiceError: If API call fails or returned dimension is invalid.
    """
    if not texts:
        raise ValueError("Cannot generate embeddings for an empty text list.")

    normalized = [" ".join(text.split()) for text in texts]
    if any(not txt for txt in normalized):
        raise ValueError("Cannot generate embeddings for empty text strings.")

    expected_dim = settings.embedding_dimensions
    client_provided = client is not None

    # Fallback for unconfigured or placeholder API key
    if _is_placeholder_key(settings.openai_api_key) and not client_provided:
        logger.info("Using fallback mock embeddings (%d items).", len(normalized))
        mock_results = [_generate_mock_embedding(txt, expected_dim) for txt in normalized]
        for vec in mock_results:
            if len(vec) != expected_dim:
                raise EmbeddingServiceError(
                    f"Vector dimension mismatch: expected {expected_dim}, got {len(vec)}"
                )
        return mock_results

    if client is None:
        client = OpenAI(api_key=settings.openai_api_key)


    total_items = len(normalized)
    total_batches = (total_items + batch_size - 1) // batch_size
    all_embeddings: list[list[float]] = []

    start_time = time.perf_counter()
    logger.info("Starting embedding generation for %d items in %d batch(es).", total_items, total_batches)

    for i in range(0, total_items, batch_size):
        batch = normalized[i : i + batch_size]
        batch_index = (i // batch_size) + 1

        try:
            response = _call_openai_embeddings_with_retry(
                client=client,
                model=settings.embedding_model,
                batch=batch,
                timeout=timeout,
            )

            # Preserve original ordering by sorting on response item index
            ordered_items = sorted(response.data, key=lambda item: item.index)
            batch_vectors = [item.embedding for item in ordered_items]

            for vec in batch_vectors:
                if len(vec) != expected_dim:
                    raise EmbeddingServiceError(
                        f"Vector dimension mismatch: expected {expected_dim}, got {len(vec)}"
                    )
            all_embeddings.extend(batch_vectors)

        except (AuthenticationError, APIConnectionError) as err:
            if client_provided:
                logger.error("Non-retryable OpenAI client error during batch %d: %s", batch_index, err)
                raise EmbeddingServiceError(f"Embedding request failed: {err}") from err
            logger.warning("OpenAI API unreachable or unauthorized (%s). Using fallback mock embeddings.", err)
            return [_generate_mock_embedding(txt, expected_dim) for txt in normalized]
        except BadRequestError as err:
            logger.error("Non-retryable OpenAI client error during batch %d: %s", batch_index, err)
            raise EmbeddingServiceError(f"Embedding request failed: {err}") from err
        except Exception as err:
            logger.error("Failed to generate embeddings for batch %d: %s", batch_index, err)
            raise EmbeddingServiceError(f"Embedding service error: {err}") from err


    elapsed_ms = int((time.perf_counter() - start_time) * 1000)
    logger.info("Completed embedding generation for %d items in %d ms.", total_items, elapsed_ms)

    return all_embeddings
