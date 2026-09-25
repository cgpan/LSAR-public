"""A refusal that another attempt cannot change must fail on the first answer.

openai.APIError and httpx.HTTPStatusError were in the default retry set
whatever their status, so a rejected key (401), an empty account (402) or
a model id the provider no longer serves (404, or DeepSeek's 400 "Model
Not Exist") was retried three times with backoff on every call, then
swallowed by a stage fallback. The retired `deepseek-v4-flash` id went
unnoticed for weeks that way. Timeouts, conflicts, rate limits and 5xx
are still retried.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import openai
import pytest

from lsar.utils.llm_client import OpenAIClient
from lsar.utils.retry import (
    ProviderRequestError,
    is_permanent_failure,
    retry_api_call,
)

_REQUEST = httpx.Request("POST", "https://api.deepseek.com/chat/completions")


def _status_error(status: int, message: str = "error") -> openai.APIStatusError:
    response = httpx.Response(status, request=_REQUEST)
    cls = {
        400: openai.BadRequestError,
        401: openai.AuthenticationError,
        403: openai.PermissionDeniedError,
        404: openai.NotFoundError,
        429: openai.RateLimitError,
    }.get(status, openai.APIStatusError)
    return cls(message, response=response, body=None)


def _client(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> OpenAIClient:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fake-for-unit-testing-0123456789")
    client = OpenAIClient(
        model="deepseek-flash", base_url="https://api.deepseek.com",
        api_key_env="DEEPSEEK_API_KEY",
    )
    client.client = MagicMock()
    client.client.chat.completions.create.side_effect = exc
    return client


@pytest.mark.parametrize(
    ("status", "message", "code"),
    [
        (401, "Authentication Fails, Your api key: ****0123 is invalid", "KEY_REJECTED"),
        (403, "forbidden", "KEY_REJECTED"),
        (402, "Insufficient Balance", "NO_CREDIT"),
        (404, "The model `deepseek-v4-flash` does not exist", "MODEL_GONE"),
        (400, "Model Not Exist", "MODEL_GONE"),
        (400, "This model's maximum context length is 131072 tokens", "PROVIDER_ERROR"),
    ],
)
def test_final_refusals_are_explained_and_not_retried(
    monkeypatch: pytest.MonkeyPatch, status: int, message: str, code: str
) -> None:
    client = _client(monkeypatch, _status_error(status, message))
    with pytest.raises(ProviderRequestError) as excinfo:
        client.generate("prompt")
    assert client.client.chat.completions.create.call_count == 1
    err = excinfo.value
    assert err.code == code
    assert err.status == status
    assert err.model == "deepseek-flash"
    assert "DeepSeek" in str(err)
    assert "Not retried" in str(err) or "not retried" in str(err)


def test_a_rejected_key_names_the_variable_and_does_not_echo_the_provider_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Providers put part of the key in a 401 message."""
    client = _client(monkeypatch, _status_error(401, "Your api key: ****0123 is invalid"))
    with pytest.raises(ProviderRequestError) as excinfo:
        client.generate("prompt")
    assert "DEEPSEEK_API_KEY" in str(excinfo.value)
    assert "0123" not in str(excinfo.value)


def test_a_retired_model_says_where_to_fix_it(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(monkeypatch, _status_error(404, "model not found"))
    with pytest.raises(ProviderRequestError, match="llm.stage_models"):
        client.generate("prompt")


@pytest.mark.parametrize("status", [408, 409, 429, 500, 502, 503])
def test_transient_statuses_are_still_retryable(status: int) -> None:
    assert not is_permanent_failure(_status_error(status))


def test_connection_errors_are_still_retryable() -> None:
    assert not is_permanent_failure(openai.APIConnectionError(request=_REQUEST))
    assert not is_permanent_failure(TimeoutError())


def _http_error(status: int) -> httpx.HTTPStatusError:
    return httpx.HTTPStatusError(
        "status", request=_REQUEST, response=httpx.Response(status, request=_REQUEST)
    )


@pytest.mark.parametrize(("status", "calls"), [(403, 1), (404, 1), (429, 3), (503, 3)])
def test_search_status_errors_retry_only_when_it_can_help(status: int, calls: int) -> None:
    """The search clients use the same decorator: a bad S2 key (403) is
    now one request per query, not three."""
    count = 0

    @retry_api_call(max_attempts=3, base_delay=0.01, max_delay=0.02)
    def search() -> None:
        nonlocal count
        count += 1
        raise _http_error(status)

    with pytest.raises(httpx.HTTPStatusError):
        search()
    assert count == calls


def test_explicit_retryable_types_still_exclude_final_refusals() -> None:
    count = 0

    @retry_api_call(max_attempts=3, base_delay=0.01, max_delay=0.02,
                    retryable_exceptions=(openai.APIError,))
    def call() -> None:
        nonlocal count
        count += 1
        raise _status_error(401)

    with pytest.raises(openai.AuthenticationError):
        call()
    assert count == 1
