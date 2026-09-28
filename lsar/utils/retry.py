"""Retry decorator for API calls with exponential backoff.

Wraps tenacity for consistent retry behavior across all
external API calls (LLM, search, download).
"""

import logging
import re
from typing import Optional

from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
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

    #: False when the caller has already retried with more room, so
    #: @retry_api_call repeating the same request cannot help.
    retry_same_request: bool = True

    #: True when the provider sent no answer text at all (as opposed to
    #: an answer cut off part-way), so callers can count those apart.
    empty: bool = False


class ProviderRequestError(RuntimeError):
    """A provider refused a request in a way another attempt cannot change.

    A rejected key (401/403), an empty account (402), a model id the
    provider no longer serves (404, or DeepSeek's 400 "Model Not Exist"),
    or any other 4xx except timeouts, conflicts and rate limits. These
    used to be retried like outages -- three attempts with backoff per
    call, then swallowed by a stage fallback -- which hid the cause and
    wasted the time. They now fail on the first answer, with a message
    that says what to fix.

    ``code`` uses EDM-ARS's abort vocabulary (KEY_REJECTED, NO_CREDIT,
    MODEL_GONE, PROVIDER_ERROR) so a host can map it without parsing
    the message.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        provider: str = "",
        model: str = "",
        status: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.provider = provider
        self.model = model
        self.status = status


#: 4xx statuses that another attempt can change: request timeout,
#: conflict, too early, rate limited. Every other 4xx is final.
_RETRYABLE_4XX = frozenset({408, 409, 425, 429})

_MODEL_MISSING = re.compile(
    r"model[^.]{0,40}(not exist|does not exist|not found|no longer|deprecated)", re.I
)


def _status_of(exc: BaseException) -> Optional[int]:
    """The HTTP status an exception carries (openai, anthropic, httpx), if any."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def is_permanent_failure(exc: BaseException) -> bool:
    """True when retrying cannot help: a final 4xx, or an explained refusal."""
    if isinstance(exc, ProviderRequestError):
        return True
    status = _status_of(exc)
    return status is not None and 400 <= status < 500 and status not in _RETRYABLE_4XX


def explain_provider_error(
    exc: BaseException, provider: str, model: str, key_env: str = ""
) -> Optional[ProviderRequestError]:
    """A ProviderRequestError saying what to fix, or None if *exc* is transient."""
    if not is_permanent_failure(exc) or isinstance(exc, ProviderRequestError):
        return None
    status = _status_of(exc)
    detail = " ".join(str(exc).split())[:300]
    where = f"{provider} (model {model!r})"
    if status in (401, 403):
        # No provider detail here: it can echo part of the key.
        key = key_env or "the API key"
        return ProviderRequestError(
            "KEY_REJECTED",
            f"{where} rejected {key} (HTTP {status}). Check the key in .env; "
            "not retried, because the same key would be rejected again.",
            provider=provider, model=model, status=status,
        )
    if status == 402:
        return ProviderRequestError(
            "NO_CREDIT",
            f"{where} reports insufficient balance (HTTP 402). Top up the "
            "account; not retried.",
            provider=provider, model=model, status=status,
        )
    if status == 404 or (status == 400 and _MODEL_MISSING.search(detail)):
        return ProviderRequestError(
            "MODEL_GONE",
            f"{where} does not serve that model (HTTP {status}): {detail}. "
            "The id may be retired; check llm.model and llm.stage_models in "
            "config.yaml. Not retried.",
            provider=provider, model=model, status=status,
        )
    return ProviderRequestError(
        "PROVIDER_ERROR",
        f"{where} refused the request (HTTP {status}): {detail}. Not retried: "
        "the same request would be refused again.",
        provider=provider, model=model, status=status,
    )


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
            If None, retries on common HTTP and API errors. Whatever the
            types, a permanent failure (see :func:`is_permanent_failure`:
            a 4xx other than 408/409/425/429, or a ProviderRequestError)
            is raised on the first attempt.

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

    retryable = retryable_exceptions

    def _should_retry(exc: BaseException) -> bool:
        return (
            isinstance(exc, retryable)
            and not is_permanent_failure(exc)
            and getattr(exc, "retry_same_request", True)
        )

    return retry(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=1, min=base_delay, max=max_delay),
        retry=retry_if_exception(_should_retry),
        before_sleep=_log_before_retry,
        reraise=True,
    )
