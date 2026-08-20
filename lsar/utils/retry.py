"""Retry decorator for API calls with exponential backoff.

Wraps tenacity for consistent retry behavior across all
external API calls (LLM, search, download).
"""

import logging
from typing import Optional

from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger("lsar.retry")


class TruncatedResponseError(RuntimeError):
    """An LLM returned an empty or token-capped (partial) response.

    J1: this used to be swallowed by ``content or ""``. Because the
    review template puts Strengths before Weaknesses, a truncated
    review loses its critical half and the downstream scorer — which
    reads only the strengths/weaknesses lists — grades the paper on its
    strengths alone. It is defined here so the default retry set can
    include it without llm_client importing anything new.
    """


def _log_before_retry(retry_state: RetryCallState) -> None:
    """Log retry attempts at WARNING level."""
    fn_name = getattr(retry_state.fn, "__name__", "unknown")
    attempt = retry_state.attempt_number
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    logger.warning(
        "Retrying %s (attempt %d) after error: %s",
        fn_name,
        attempt,
        str(exc) if exc else "unknown",
    )


def retry_api_call(
    max_attempts: int = 3,
    base_delay: float = 2.0,
    max_delay: float = 8.0,
    retryable_exceptions: Optional[tuple] = None,
):
    """Decorator factory for retrying API calls with exponential backoff.

    Args:
        max_attempts: Maximum number of attempts before giving up.
        base_delay: Base delay in seconds for exponential backoff.
        max_delay: Maximum delay between retries.
        retryable_exceptions: Tuple of exception types to retry on.
            If None, retries on common HTTP and API errors.

    Returns:
        A tenacity retry decorator.

    Usage:
        @retry_api_call()
        def call_api():
            ...

        @retry_api_call(max_attempts=5, retryable_exceptions=(TimeoutError,))
        def call_slow_api():
            ...
    """
    if retryable_exceptions is None:
        # Build default retryable exceptions from available packages
        exc_types: list[type] = [
            TimeoutError,
            ConnectionError,
            OSError,
            TruncatedResponseError,
        ]

        try:
            import httpx

            exc_types.extend([httpx.HTTPStatusError, httpx.TimeoutException])
        except ImportError:
            pass

        try:
            import anthropic

            exc_types.append(anthropic.APIError)
        except ImportError:
            pass

        try:
            import openai

            exc_types.append(openai.APIError)
        except ImportError:
            pass

        retryable_exceptions = tuple(exc_types)

    return retry(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=1, min=base_delay, max=max_delay),
        retry=retry_if_exception_type(retryable_exceptions),
        before_sleep=_log_before_retry,
        reraise=True,
    )
