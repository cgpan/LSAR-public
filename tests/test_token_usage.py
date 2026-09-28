"""token_usage.json must let a host price every LLM call a review made.

EDM-ARS's review gate ran 6 LSAR reviews (42 LLM calls) in a Mac test
and none of that spend reached its cost report. To price those calls a
host needs one row per call with the time it was made (DeepSeek's rate
depends on the time of day), the model and the stage. The rows had no
time, and their stage was always "": clients are shared by every stage
that uses the same model, so a client cannot say which stage called it.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml

from lsar.models import (
    PaperMetadata,
    RelatedWork,
    ReviewOutput,
    ReviewScores,
    VenueClassification,
)
from lsar.utils.llm_client import (
    OpenAIClient,
    _meter,
    drain_usage_log,
    metering_stage,
    reset_usage_log,
)

_FAKE_KEY = "sk-fake-for-unit-testing-0123456789"


def _response(
    text: str = "an answer",
    finish: str = "stop",
    prompt: int = 100,
    completion: int = 20,
    cached: int = 60,
    reasoning: int = 5,
) -> SimpleNamespace:
    """The shape DeepSeek's OpenAI-compatible endpoint returns."""
    usage = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_cache_hit_tokens=cached,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning),
    )
    choice = SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=text))
    return SimpleNamespace(choices=[choice], usage=usage)


def _client(monkeypatch: pytest.MonkeyPatch, *responses, model: str = "deepseek-flash"):
    monkeypatch.setenv("DEEPSEEK_API_KEY", _FAKE_KEY)
    client = OpenAIClient(
        model=model, base_url="https://api.deepseek.com", api_key_env="DEEPSEEK_API_KEY"
    )
    client.client = MagicMock()
    client.client.chat.completions.create.side_effect = list(responses)
    return client


def _assert_recent_utc(stamp: str) -> None:
    when = datetime.fromisoformat(stamp)
    assert when.utcoffset() == timedelta(0), stamp
    assert abs(datetime.now(timezone.utc) - when) < timedelta(minutes=5)


class TestCallRows:
    def test_a_row_has_utc_time_model_stage_and_every_token_count(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _client(monkeypatch, _response())
        reset_usage_log()
        with metering_stage("related_work"):
            client.generate("prompt")
        (row,) = drain_usage_log()

        _assert_recent_utc(row["timestamp"])
        assert row["model"] == "deepseek-flash"
        assert row["stage"] == "related_work"
        assert row["prompt_tokens"] == 100
        assert row["completion_tokens"] == 20
        assert row["cached_prompt_tokens"] == 60
        assert row["reasoning_tokens"] == 5

    def test_the_stage_label_ends_with_its_block(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _client(monkeypatch, _response(), _response())
        reset_usage_log()
        with metering_stage("review"):
            client.generate("prompt")
        client.generate("prompt")
        stages = [r["stage"] for r in drain_usage_log()]
        assert stages == ["review", ""]

    def test_a_usage_object_without_numbers_records_zeros_not_garbage(self) -> None:
        """MagicMock attributes are not numbers; they must not be counted."""
        reset_usage_log()
        _meter(SimpleNamespace(usage=MagicMock()), "m", "p", stage="scoring")
        (row,) = drain_usage_log()
        assert row["prompt_tokens"] == row["cached_prompt_tokens"] == 0
        assert row["reasoning_tokens"] == 0


@pytest.fixture
def pipeline(tmp_path: Path):
    cfg = {"llm": {"provider": "deepseek", "model": "deepseek-v4-pro"},
           "search": {"semantic_scholar": {"enabled": False}, "arxiv": {"enabled": False},
                      "web_search": {"enabled": False}}}
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with patch.dict("os.environ", {"DEEPSEEK_API_KEY": _FAKE_KEY}):
        from lsar.pipeline import LSARPipeline

        yield LSARPipeline(config_path=cfg_file)


def _spends(result, model: str):
    """A stage stub that makes one metered LLM call, as the real ones do."""

    def run(*args, **kwargs):
        _meter(_response(), model, "openai-compatible")
        return result

    return run


def test_the_pipeline_writes_one_labelled_row_per_call(pipeline, tmp_path: Path) -> None:
    out = tmp_path / "out"
    metadata = PaperMetadata(title="T", abstract="A")
    venue = VenueClassification(venue="EDM", confidence=1.0, reasoning="given")
    review = ReviewOutput(strengths=["s"], weaknesses=["w"])
    pipeline._run_or_load_stage1 = _spends(("# paper", metadata), "deepseek-flash")
    pipeline._run_or_load_stage2 = _spends(venue, "deepseek-flash")
    pipeline._run_or_load_stage3 = _spends(RelatedWork(), "deepseek-flash")
    pipeline._run_or_load_stage4 = _spends((review, "# review"), "deepseek-v4-pro")
    pipeline._run_or_load_stage5 = _spends(ReviewScores(overall_score=6.0), "deepseek-v4-pro")
    pipeline._run_stage6 = lambda *args, **kwargs: ("# report", {})

    pipeline.run(tmp_path / "paper.pdf", venue="EDM", force=True, output_dir=out)

    usage = json.loads((out / "token_usage.json").read_text(encoding="utf-8"))
    assert [c["stage"] for c in usage["calls"]] == [
        "ingestion", "venue_classification", "related_work", "review", "scoring",
    ]
    for call in usage["calls"]:
        _assert_recent_utc(call["timestamp"])
    assert [c["model"] for c in usage["calls"]] == ["deepseek-flash"] * 3 + [
        "deepseek-v4-pro"
    ] * 2
    # The totals older hosts read are still there and still add up.
    assert usage["n_calls"] == 5
    assert usage["prompt_tokens"] == 500
    assert usage["completion_tokens"] == 100
    assert usage["cached_prompt_tokens"] == 300
    assert usage["by_model"]["deepseek-flash"]["n_calls"] == 3
    assert usage["by_stage"]["review"] == {
        "n_calls": 1, "prompt_tokens": 100, "completion_tokens": 20,
    }


class TestRefusedCallsAreCounted:
    """The J1 guard refuses an empty or token-capped answer and the retry
    asks again, but the provider billed the refused answer. Metering ran
    after the guard, so those calls were never counted: in one local
    review 3 of 5 related-work summaries came back empty or cut off,
    each retried up to 3 times, and none of it reached the totals."""

    def test_a_truncated_answer_that_was_retried_is_in_the_usage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("time.sleep", lambda seconds: None)
        client = _client(
            monkeypatch,
            _response("half a revi", finish="length", completion=512),
            _response("a whole review", completion=300),
            model="deepseek-v4-pro",
        )
        reset_usage_log()
        assert client.generate("prompt") == "a whole review"
        rows = drain_usage_log()
        assert [r["outcome"] for r in rows] == ["truncated", "ok"]
        assert [r["completion_tokens"] for r in rows] == [512, 300]

    def test_an_answer_refused_on_every_attempt_is_still_counted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lsar.utils.retry import TruncatedResponseError

        monkeypatch.setattr("time.sleep", lambda seconds: None)
        empty = _response("", finish="length", completion=512, reasoning=512)
        client = _client(monkeypatch, empty, empty, empty, model="deepseek-v4-pro")
        reset_usage_log()
        with pytest.raises(TruncatedResponseError):
            client.generate("prompt")
        rows = drain_usage_log()
        assert [r["outcome"] for r in rows] == ["empty"] * 3
        assert sum(r["completion_tokens"] for r in rows) == 1536


def test_usage_is_written_when_a_review_stops_on_an_unexpected_error(
    pipeline, tmp_path: Path
) -> None:
    """Only the Stage 4 and Stage 5 refusals wrote token_usage.json on the
    way out; any other exception (a refused key at Stage 2, an interrupt)
    left the calls already paid for unrecorded."""
    from lsar.utils.retry import ProviderRequestError

    out = tmp_path / "out"
    metadata = PaperMetadata(title="T", abstract="A")

    def refused(*args, **kwargs):
        _meter(_response(), "deepseek-flash", "openai-compatible")
        raise ProviderRequestError("NO_CREDIT", "insufficient balance")

    pipeline._run_or_load_stage1 = _spends(("# paper", metadata), "deepseek-flash")
    pipeline._run_or_load_stage2 = refused

    with pytest.raises(ProviderRequestError):
        pipeline.run(tmp_path / "paper.pdf", venue="EDM", force=True, output_dir=out)

    usage = json.loads((out / "token_usage.json").read_text(encoding="utf-8"))
    assert [c["stage"] for c in usage["calls"]] == ["ingestion", "venue_classification"]
    assert usage["n_calls"] == 2
    assert usage["by_outcome"] == {"ok": 2}
