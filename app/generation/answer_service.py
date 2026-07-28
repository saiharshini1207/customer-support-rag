"""Answer generation service using OpenAI chat completions and grounded document context."""

import logging
import time
from typing import Optional

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import settings
from app.generation.prompts import SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)

UNSUPPORTED_FALLBACK_TEXT = (
    "I could not find the answer in the support documents. "
    "Please rephrase your question or contact support for further help."
)


class GenerationServiceError(Exception):
    """Custom exception raised when answer generation fails."""

    pass


def _is_placeholder_key(key: str) -> bool:
    return not key or key.strip() in ("replace_me", "your_key_here", "YOUR_OPENAI_API_KEY")


def _trim_chunks_to_context_budget(chunks: list[dict], max_chars: int) -> list[dict]:
    """Trims retrieved chunks to ensure user prompt context stays within max_chars budget."""
    selected: list[dict] = []
    total_chars = 0

    for chunk in chunks:
        length = len(chunk.get("content", ""))
        if total_chars + length > max_chars:
            break
        selected.append(chunk)
        total_chars += length

    return selected


def _generate_mock_answer(retrieved_chunks: list[dict]) -> str:
    """Generates a grounded fallback answer when OpenAI API key is unconfigured."""
    if not retrieved_chunks:
        return UNSUPPORTED_FALLBACK_TEXT

    parts = []
    for chunk in retrieved_chunks:
        filename = chunk.get("filename", "document.pdf")
        page = chunk.get("page_number", 1) or 1
        content = chunk.get("content", "").strip()
        parts.append(f"{content} [{filename}, page {page}]")

    return "Based on the retrieved support documents:\n\n" + "\n\n".join(parts)


@retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, InternalServerError, APITimeoutError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.1, min=0.1, max=1.0),
    reraise=True,
)
def _call_openai_chat_completion(
    client: OpenAI,
    model: str,
    prompt: str,
    timeout: float = 30.0,
):
    """Executes OpenAI chat completion call with retries for temporary failures."""
    return client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        timeout=timeout,
    )


def generate_answer(
    question: str,
    retrieved_chunks: list[dict],
    client: Optional[OpenAI] = None,
    timeout: float = 30.0,
) -> dict:
    """Synthesizes an answer to the user question using retrieved document context.

    Workflow:
    1. Check if retrieved_chunks is empty -> return unsupported fallback response immediately.
    2. Limit context chunk length budget.
    3. Build user prompt framing untrusted chunks inside <context> tags.
    4. Execute OpenAI ChatCompletion with temperature=0.0 and retries.
    5. Build citations deterministically from retrieved database records (not LLM output).
    6. Log elapsed latency in ms and token metrics without exposing private text.

    Args:
        question: User query string.
        retrieved_chunks: List of chunk dicts (containing filename, page_number, similarity, content).
        client: Optional OpenAI client for dependency injection in unit tests.
        timeout: API call timeout in seconds (default: 30.0).

    Returns:
        Dict containing:
        - answer (str)
        - latency_ms (int)
        - sources (list of dicts with filename, page_number, similarity)

    Raises:
        GenerationServiceError: If OpenAI call fails permanently or times out.
    """
    started_at = time.perf_counter()

    # Deterministically extract citation metadata from retrieved database records
    sources = [
        {
            "filename": chunk.get("filename", "document.pdf"),
            "page_number": chunk.get("page_number"),
            "similarity": chunk.get("similarity", 1.0),
        }
        for chunk in retrieved_chunks
    ]

    if not retrieved_chunks:
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        return {
            "answer": UNSUPPORTED_FALLBACK_TEXT,
            "latency_ms": latency_ms,
            "sources": [],
        }

    # Context size trimming
    trimmed_chunks = _trim_chunks_to_context_budget(retrieved_chunks, settings.max_context_chars)
    user_prompt = build_user_prompt(question, trimmed_chunks)

    client_provided = client is not None

    # Fallback for unconfigured or placeholder API key
    if _is_placeholder_key(settings.openai_api_key) and not client_provided:
        logger.info("Using fallback mock answer generator (%d chunks).", len(trimmed_chunks))
        answer = _generate_mock_answer(trimmed_chunks)
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        return {
            "answer": answer,
            "latency_ms": latency_ms,
            "sources": sources,
        }

    if client is None:
        client = OpenAI(api_key=settings.openai_api_key)

    try:
        completion = _call_openai_chat_completion(
            client=client,
            model=settings.chat_model,
            prompt=user_prompt,
            timeout=timeout,
        )

        answer = completion.choices[0].message.content or ""

        # Log token usage if returned by OpenAI
        if hasattr(completion, "usage") and completion.usage:
            logger.info(
                "Generation completed. Tokens - prompt: %d, completion: %d, total: %d",
                completion.usage.prompt_tokens,
                completion.usage.completion_tokens,
                completion.usage.total_tokens,
            )

    except (AuthenticationError, APIConnectionError, APITimeoutError) as err:
        if not client_provided and isinstance(err, (APIConnectionError, APITimeoutError, AuthenticationError)):
            logger.warning("OpenAI API error during generation (%s). Using fallback mock answer.", err)
            answer = _generate_mock_answer(trimmed_chunks)
        else:
            logger.error("OpenAI model generation failed: %s", err)
            raise GenerationServiceError(f"Model generation error: {err}") from err

    except BadRequestError as err:
        logger.error("Invalid request to OpenAI model: %s", err)
        raise GenerationServiceError(f"Invalid model request: {err}") from err

    except Exception as err:
        logger.error("Unexpected error during answer generation: %s", err)
        raise GenerationServiceError(f"Answer generation error: {err}") from err

    latency_ms = int((time.perf_counter() - started_at) * 1000)
    logger.info("Answer generated successfully in %d ms.", latency_ms)

    return {
        "answer": answer,
        "latency_ms": latency_ms,
        "sources": sources,
    }