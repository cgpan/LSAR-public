"""Stages 1-3 must not spend their answer budget on DeepSeek's reasoning.

DeepSeek thinks by default, and the reasoning is paid for out of the
same max_tokens as the answer. LSAR never switched it off, so the
related-work summarizer (max_tokens=512) often got an empty answer with
finish_reason 'length', or one cut off a few hundred characters in: in
six gate reviews of an August EDM-ARS run, 18 of 30 summary slots
failed that way, and the Mac round-3 test saw it dozens of times.
EDM-ARS's own agents send ``thinking: disabled`` on every DeepSeek call.

The review and scoring stages are calibration-pinned: every anchor was
reviewed and scored with the provider default, which is thinking on.
Their requests must stay exactly as they were.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml

from lsar.utils.llm_client import INPUT_STAGES, create_llm_client

_FAKE_KEY = "sk-fake-for-unit-testing-0123456789"

_CFG = {
    "llm": {
        "provider": "deepseek",
        "model": "deepseek-v4-pro",
        "stage_models": {
            "ingestion": "deepseek-flash",
            "venue_classification": "deepseek-flash",
            "related_work": "deepseek-flash",
            "review": "deepseek-v4-pro",
            "scoring": "deepseek-v4-pro",
        },
    }
}


def _ok() -> SimpleNamespace:
    choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="{}"))
    return SimpleNamespace(choices=[choice], usage=None)


def _request_sent(config: dict, stage) -> dict:
    """The keyword arguments the client passes to chat.completions.create."""
    with patch.dict("os.environ", {"DEEPSEEK_API_KEY": _FAKE_KEY, "OPENAI_API_KEY": _FAKE_KEY}):
        client = create_llm_client(config, stage=stage)
    client.client = MagicMock()
    client.client.chat.completions.create.return_value = _ok()
    client.generate("prompt", system_prompt="system", max_tokens=512, temperature=0.3)
    return client.client.chat.completions.create.call_args.kwargs


@pytest.mark.parametrize("stage", INPUT_STAGES)
def test_input_stages_ask_deepseek_not_to_think(stage: str) -> None:
    request = _request_sent(_CFG, stage)
    assert request["extra_body"] == {"thinking": {"type": "disabled"}}
    assert request["model"] == "deepseek-flash"


@pytest.mark.parametrize("stage", ["review", "scoring", None])
def test_review_and_scoring_requests_are_unchanged(stage) -> None:
    """Exactly the four arguments the calibration anchors were made with."""
    request = _request_sent(_CFG, stage)
    assert request == {
        "model": "deepseek-v4-pro",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "prompt"},
        ],
        "max_tokens": 512,
        "temperature": 0.3,
    }


def test_the_deepseek_switch_is_not_sent_to_openai() -> None:
    config = {"llm": {"provider": "openai", "model": "gpt-4o"}}
    assert "extra_body" not in _request_sent(config, "related_work")


def test_an_input_stage_never_shares_the_pinned_client(tmp_path) -> None:
    """With one model for every stage, the stages used to share a single
    client; the input stages now get their own, and review and scoring
    keep the pipeline's default client."""
    cfg = {"llm": {"provider": "deepseek", "model": "deepseek-v4-pro"},
           "output": {"directory": str(tmp_path / "out")}}
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with patch.dict("os.environ", {"DEEPSEEK_API_KEY": _FAKE_KEY}):
        from lsar.pipeline import LSARPipeline

        pipe = LSARPipeline(config_path=cfg_file)
        ingestion = pipe._stage_client("ingestion")
        related = pipe._stage_client("related_work")
        review = pipe._stage_client("review")
        scoring = pipe._stage_client("scoring")

    assert ingestion is related
    assert review is scoring is pipe.llm_client
    assert ingestion is not review
    assert ingestion.thinking is False
    assert review.thinking is None


def _answer(text: str, finish: str) -> SimpleNamespace:
    choice = SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=text))
    return SimpleNamespace(choices=[choice], usage=None)


def _scripted(stage, *answers):
    with patch.dict("os.environ", {"DEEPSEEK_API_KEY": _FAKE_KEY}):
        client = create_llm_client(_CFG, stage=stage)
    client.client = MagicMock()
    client.client.chat.completions.create.side_effect = list(answers)
    return client


def _budgets(client) -> list[int]:
    return [c.kwargs["max_tokens"] for c in client.client.chat.completions.create.call_args_list]


class TestEmptyAnswerRetry:
    """An empty answer with finish_reason 'length' means the budget went
    before the answer began. @retry_api_call used to send the identical
    request twice more, which fails the same way: three paid calls for
    one "[Summary unavailable]"."""

    @pytest.fixture(autouse=True)
    def _no_backoff(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("time.sleep", lambda seconds: None)

    def test_an_input_stage_asks_once_more_with_twice_the_room(self) -> None:
        client = _scripted("related_work", _answer("", "length"), _answer("A summary.", "stop"))
        assert client.generate("p", max_tokens=1024) == "A summary."
        assert _budgets(client) == [1024, 2048]

    def test_an_input_stage_stops_after_that_one_retry(self) -> None:
        from lsar.utils.retry import TruncatedResponseError

        empty = _answer("", "length")
        client = _scripted("related_work", empty, empty, empty, empty, empty, empty)
        with pytest.raises(TruncatedResponseError, match="empty response"):
            client.generate("p", max_tokens=1024)
        assert _budgets(client) == [1024, 2048]

    def test_the_retry_budget_has_a_ceiling(self) -> None:
        client = _scripted("ingestion", _answer("", "length"), _answer("{}", "stop"))
        client.generate("p", max_tokens=6000)
        assert _budgets(client) == [6000, 8192]

    def test_an_empty_answer_that_was_not_capped_is_retried_as_before(self) -> None:
        """No sign the budget ran out, so more room is not the fix; the
        decorator's ordinary retry handles it."""
        client = _scripted("related_work", _answer("", "stop"), _answer("A summary.", "stop"))
        assert client.generate("p", max_tokens=1024) == "A summary."
        assert _budgets(client) == [1024, 1024]

    @pytest.mark.parametrize("stage", ["review", "scoring"])
    def test_the_pinned_stages_keep_three_identical_attempts(self, stage: str) -> None:
        from lsar.utils.retry import TruncatedResponseError

        empty = _answer("", "length")
        client = _scripted(stage, empty, empty, empty)
        with pytest.raises(TruncatedResponseError):
            client.generate("p", max_tokens=16384)
        assert _budgets(client) == [16384] * 3
