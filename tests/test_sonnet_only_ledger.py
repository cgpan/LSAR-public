"""Phase 1j WP7: LSAR runs on claude-sonnet-5-5 only, and its ledger proves it.

The ledger is token_usage.json, the per-review record of every billed model
call that EDM-ARS prices LSAR from. These tests fail if any ledger call made
under the shipped configuration was answered by a model or provider other
than the calibration pin, and they pin the two metering gaps fixed with it:

* a truncated, empty or refused answer is billed, so it is metered before the
  guard rejects it (before 1j the guard ran first and such calls vanished);
* a review that dies part-way still writes its ledger.

No test here touches the network: anthropic.Anthropic is replaced by a fake
that records each request and answers with the model it was asked for (or a
different one, to stand in for a server-side fallback).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from lsar.utils.llm_client import (
    CALIBRATION_PINNED_MODEL,
    CALIBRATION_PINNED_PROVIDER,
    PINNED_PIPELINE,
    PIPELINE_STAGES,
    AnthropicClient,
    create_llm_client,
    drain_usage_log,
    ledger_off_pin_calls,
    off_pin_stages,
    reset_usage_log,
)
from lsar.utils.retry import TruncatedResponseError

ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIG = ROOT / "config.yaml"


class _FakeMessages:
    def __init__(self, owner: "_FakeAnthropic") -> None:
        self.owner = owner

    def create(self, **kwargs):
        self.owner.requests.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.owner.text)],
            stop_reason=self.owner.stop_reason,
            model=self.owner.answer_model or kwargs["model"],
            usage=SimpleNamespace(
                input_tokens=120, output_tokens=30, cache_read_input_tokens=0
            ),
        )


class _FakeAnthropic:
    """Stands in for anthropic.Anthropic. Records requests; never networks."""

    instances: list["_FakeAnthropic"] = []

    def __init__(self, api_key=None, **kwargs) -> None:
        self.requests: list[dict] = []
        self.answer_model: str | None = None
        self.stop_reason = "end_turn"
        self.text = '{"ok": true}'
        self.messages = _FakeMessages(self)
        _FakeAnthropic.instances.append(self)


@pytest.fixture
def fake_sdk(monkeypatch):
    import anthropic

    _FakeAnthropic.instances = []
    monkeypatch.setattr(anthropic, "Anthropic", _FakeAnthropic)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    # A test must never load the real .env.
    monkeypatch.setattr("lsar.utils.file_io._load_credentials", lambda path: None)
    reset_usage_log()
    yield _FakeAnthropic
    reset_usage_log()


def _shipped_pipeline():
    from lsar.pipeline import LSARPipeline

    return LSARPipeline(config_path=SHIPPED_CONFIG)


def _all_requests() -> list[dict]:
    return [request for fake in _FakeAnthropic.instances for request in fake.requests]


class TestTheShippedConfiguration:
    def test_every_stage_and_the_default_resolve_to_the_pin(self) -> None:
        config = yaml.safe_load(SHIPPED_CONFIG.read_text(encoding="utf-8"))
        assert CALIBRATION_PINNED_MODEL == "claude-sonnet-5-5"
        assert CALIBRATION_PINNED_PROVIDER == "anthropic"
        assert off_pin_stages(config) == {}

    def test_a_tiered_config_is_reported_stage_by_stage(self) -> None:
        tiered = {
            "llm": {
                "provider": "deepseek",
                "model": "deepseek-v4-pro",
                "stage_models": {"related_work": "deepseek-v4-flash",
                                 "review": "claude-sonnet-5-5",
                                 "scoring": "claude-sonnet-5-5"},
                "stage_providers": {"review": "anthropic", "scoring": "anthropic"},
            }
        }
        off = off_pin_stages(tiered)
        assert set(off) == {"default", "ingestion", "venue_classification", "related_work"}
        assert off["related_work"] == {"provider": "deepseek", "model": "deepseek-v4-flash"}

    def test_the_code_defaults_are_the_pin(self, fake_sdk) -> None:
        """No config at all must not fall back to an old model."""
        assert create_llm_client({}).model == CALIBRATION_PINNED_MODEL
        assert create_llm_client({"llm": {"provider": "anthropic"}}, stage="review").model == (
            CALIBRATION_PINNED_MODEL
        )
        assert AnthropicClient().model == CALIBRATION_PINNED_MODEL


class TestTheLedgerOfTheShippedPipeline:
    def test_every_ledger_call_is_on_the_pin(self, fake_sdk) -> None:
        """THE WP7 test: one call per stage, every ledger row on the pin."""
        pipeline = _shipped_pipeline()
        assert pipeline.llm_client.model == CALIBRATION_PINNED_MODEL
        for stage in PIPELINE_STAGES:
            pipeline._stage_client(stage).generate_json(
                prompt="p", system_prompt="s", max_tokens=64
            )
        calls = drain_usage_log()

        assert [call["stage"] for call in calls] == list(PIPELINE_STAGES)
        assert ledger_off_pin_calls(calls) == [], (
            "ledger calls off the pin: "
            + json.dumps(ledger_off_pin_calls(calls))
        )
        for call in calls:
            assert call["model"] == CALIBRATION_PINNED_MODEL
            assert call["provider"] == CALIBRATION_PINNED_PROVIDER
        requests = _all_requests()
        assert len(requests) == len(PIPELINE_STAGES)
        assert {request["model"] for request in requests} == {CALIBRATION_PINNED_MODEL}
        # Sonnet 5.5 rejects a sampling temperature outright.
        assert not any("temperature" in request for request in requests)

    def test_a_call_answered_by_another_model_is_caught(self, fake_sdk) -> None:
        """A server-side fallback is recorded as what answered, and flagged."""
        pipeline = _shipped_pipeline()
        client = pipeline._stage_client("review")
        client.client.answer_model = "claude-haiku-5-5"
        client.generate("p")
        calls = drain_usage_log()
        assert [call["model"] for call in ledger_off_pin_calls(calls)] == ["claude-haiku-5-5"]

    def test_a_deepseek_row_is_caught(self) -> None:
        rows = [
            {"provider": "anthropic", "model": "claude-sonnet-5-5"},
            {"provider": "openai-compatible", "model": "deepseek-v4-flash"},
        ]
        assert ledger_off_pin_calls(rows) == [rows[1]]


class TestEveryBilledCallIsMetered:
    def test_a_truncated_answer_is_metered_before_it_is_rejected(self, fake_sdk) -> None:
        client = AnthropicClient(model=CALIBRATION_PINNED_MODEL)
        client.client.stop_reason = "max_tokens"
        once = AnthropicClient.generate.__wrapped__  # skip tenacity's retries
        with pytest.raises(TruncatedResponseError):
            once(client, "p", max_tokens=8)
        calls = drain_usage_log()
        assert len(calls) == 1
        assert calls[0]["stop_reason"] == "max_tokens"
        assert calls[0]["completion_tokens"] == 30

    def test_an_empty_answer_is_metered(self, fake_sdk) -> None:
        client = AnthropicClient(model=CALIBRATION_PINNED_MODEL)
        client.client.text = ""
        once = AnthropicClient.generate.__wrapped__
        with pytest.raises(TruncatedResponseError):
            once(client, "p")
        assert len(drain_usage_log()) == 1

    def test_a_refusal_is_metered(self, fake_sdk) -> None:
        client = AnthropicClient(model=CALIBRATION_PINNED_MODEL)
        client.client.stop_reason = "refusal"
        assert client.generate("p") == ""
        calls = drain_usage_log()
        assert [call["stop_reason"] for call in calls] == ["refusal"]


class TestThePipelineWritesItsLedger:
    def test_the_ledger_is_written_when_a_stage_fails(
        self, fake_sdk, tmp_path, monkeypatch
    ) -> None:
        pipeline = _shipped_pipeline()

        def stage1_then_fail(pdf_path, output_dir, force):
            pipeline._stage_client("ingestion").generate("p")
            raise RuntimeError("stage 1 broke after a billed call")

        monkeypatch.setattr(pipeline, "_run_or_load_stage1", stage1_then_fail)
        with pytest.raises(RuntimeError):
            pipeline.run(tmp_path / "paper.pdf", venue="AERA_OPEN", output_dir=tmp_path / "out")
        ledger = json.loads((tmp_path / "out" / "token_usage.json").read_text())
        assert ledger["completed"] is False
        assert ledger["n_calls"] == 1
        assert ledger["calls"][0]["stage"] == "ingestion"

    @pytest.mark.parametrize(
        ("calibration", "valid"),
        [({"calibrated": True, "p25": 5.0, "pipeline": PINNED_PIPELINE}, True),
         ({"calibrated": True, "p25": 5.0}, False)],
    )
    def test_a_completed_run_checks_its_own_ledger(
        self, fake_sdk, tmp_path, monkeypatch, calibration, valid
    ) -> None:
        import lsar.pipeline as pipeline_module
        from lsar.models import (
            PaperMetadata,
            RelatedWork,
            ReviewOutput,
            ReviewScores,
            VenueClassification,
        )

        pipeline = _shipped_pipeline()

        def call(stage: str) -> None:
            pipeline._stage_client(stage).generate("p")

        def stage1(pdf_path, output_dir, force):
            call("ingestion")
            return "md", PaperMetadata(title="t", abstract="a")

        def stage2(markdown, metadata, venue, output_dir, force):
            return VenueClassification(venue="AERA_OPEN", confidence=1.0, reasoning="given")

        def stage3(markdown, metadata, output_dir, force):
            call("related_work")
            return RelatedWork()

        def stage4(markdown, metadata, venue, related, output_dir, force):
            call("review")
            return ReviewOutput(strengths=["s"], weaknesses=["w"]), "review"

        def stage5(markdown, metadata, venue, review, output_dir, force):
            call("scoring")
            return ReviewScores(overall_score=6.0)

        monkeypatch.setattr(pipeline, "_run_or_load_stage1", stage1)
        monkeypatch.setattr(pipeline, "_run_or_load_stage2", stage2)
        monkeypatch.setattr(pipeline, "_run_or_load_stage3", stage3)
        monkeypatch.setattr(pipeline, "_run_or_load_stage4", stage4)
        monkeypatch.setattr(pipeline, "_run_or_load_stage5", stage5)
        monkeypatch.setattr(pipeline, "_run_stage6", lambda *a: ("report", {"scores": {}}))
        monkeypatch.setattr(
            pipeline_module, "venue_calibration_block", lambda config, venue: calibration
        )

        out = tmp_path / "out"
        pipeline.run(tmp_path / "paper.pdf", venue="AERA_OPEN", output_dir=out)

        ledger = json.loads((out / "token_usage.json").read_text())
        assert ledger["completed"] is True
        assert ledger_off_pin_calls(ledger["calls"]) == []
        assert set(ledger["by_stage"]) == {"ingestion", "related_work", "review", "scoring"}
        reviewer = json.loads((out / "LSAR_Review_Report.json").read_text())["reviewer"]
        assert reviewer["pipeline_on_pin"] is True
        assert reviewer["ledger_calls"] == 4
        assert reviewer["ledger_off_pin_calls"] == 0
        assert reviewer["venue"] == "AERA_OPEN"
        assert reviewer["thresholds_valid"] is valid
