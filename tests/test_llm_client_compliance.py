"""Anthropic client compliance with the current Sonnet generation.

Sonnet 5.5 rejects a non-default sampling temperature, and API version
2026-10-21 rejects the field outright. Sending it is a hard error, so the
client must not send it at all -- a reviewer that crashes on every call is
worse than one that runs at the default.

Also pinned here: a refusal must not look like a review, and a server-side
fallback must not be attributed to the configured model.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from lsar.utils.llm_client import AnthropicClient, rejects_temperature


class _FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _client(model: str, response) -> AnthropicClient:
    client = AnthropicClient.__new__(AnthropicClient)
    client.model = model
    client.last_response_model = model
    client.client = SimpleNamespace(messages=_FakeMessages(response))
    return client


def _response(text: str = "a review", stop_reason: str = "end_turn", model: str | None = None):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        model=model or "claude-sonnet-5-5",
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


class TestTemperature:
    @pytest.mark.parametrize(
        "model",
        ["claude-sonnet-5-5", "claude-opus-5", "claude-fable-5-1", "claude-haiku-5-5"],
    )
    def test_current_generation_rejects_temperature(self, model: str) -> None:
        assert rejects_temperature(model) is True

    @pytest.mark.parametrize(
        "model", ["deepseek-v4-pro", "claude-sonnet-4-6", "MiniMax-M2.7"]
    )
    def test_older_models_accept_it(self, model: str) -> None:
        assert rejects_temperature(model) is False

    def test_the_field_is_not_sent_to_sonnet_5_5(self) -> None:
        client = _client("claude-sonnet-5-5", _response())
        client.generate("prompt", max_tokens=100, temperature=0.3)
        sent = client.client.messages.calls[0]
        assert "temperature" not in sent
        assert sent["model"] == "claude-sonnet-5-5"

    def test_the_field_is_still_sent_to_older_models(self) -> None:
        client = _client("claude-sonnet-4-6", _response(model="claude-sonnet-4-6"))
        client.generate("prompt", max_tokens=100, temperature=0.3)
        assert client.client.messages.calls[0]["temperature"] == 0.3


class TestRefusal:
    def test_a_refusal_returns_empty_text_not_a_review(self) -> None:
        client = _client("claude-sonnet-5-5", _response("", stop_reason="refusal"))
        assert client.generate("prompt", max_tokens=100) == ""

    def test_a_normal_answer_passes_through(self) -> None:
        client = _client("claude-sonnet-5-5", _response("a review"))
        assert client.generate("prompt", max_tokens=100) == "a review"


class TestTruncation:
    def test_max_tokens_still_raises(self) -> None:
        from lsar.utils.retry import TruncatedResponseError

        client = _client("claude-sonnet-5-5", _response("cut", stop_reason="max_tokens"))
        with pytest.raises(TruncatedResponseError):
            client.generate("prompt", max_tokens=100)

    def test_an_empty_answer_raises(self) -> None:
        from lsar.utils.retry import TruncatedResponseError

        client = _client("claude-sonnet-5-5", _response("", stop_reason="end_turn"))
        with pytest.raises(TruncatedResponseError):
            client.generate("prompt", max_tokens=100)


class TestServerSideFallback:
    def test_the_answering_model_is_recorded(self) -> None:
        client = _client(
            "claude-sonnet-5-5", _response(model="claude-sonnet-5-5-fallback")
        )
        client.generate("prompt", max_tokens=100)
        assert client.last_response_model == "claude-sonnet-5-5-fallback"

    def test_the_requested_model_is_recorded_when_they_agree(self) -> None:
        client = _client("claude-sonnet-5-5", _response())
        client.generate("prompt", max_tokens=100)
        assert client.last_response_model == "claude-sonnet-5-5"
