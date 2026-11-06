"""Per-stage provider resolution (reviewer independence).

Per-stage MODEL overrides existed; per-stage PROVIDER did not, so switching the
review stage to Claude also switched ingestion and search. These tests pin the
resolution order and the client cache key.
"""
from __future__ import annotations

import pytest

from lsar.utils.llm_client import (
    check_calibration_pin,
    rejects_temperature,
    resolve_stage_model,
    resolve_stage_provider,
)


class TestProviderResolution:
    def test_global_provider_is_the_default(self) -> None:
        config = {"llm": {"provider": "deepseek"}}
        assert resolve_stage_provider(config, "review") == "deepseek"
        assert resolve_stage_provider(config, None) == "deepseek"

    def test_a_stage_override_wins(self) -> None:
        config = {
            "llm": {
                "provider": "deepseek",
                "stage_providers": {"review": "anthropic", "scoring": "anthropic"},
            }
        }
        assert resolve_stage_provider(config, "review") == "anthropic"
        assert resolve_stage_provider(config, "scoring") == "anthropic"
        assert resolve_stage_provider(config, "ingestion") == "deepseek"

    def test_an_unrelated_stage_is_unaffected(self) -> None:
        config = {"llm": {"provider": "deepseek", "stage_providers": {"review": "anthropic"}}}
        for stage in ("ingestion", "venue_classification", "related_work"):
            assert resolve_stage_provider(config, stage) == "deepseek"

    def test_a_config_without_llm_section_has_a_default(self) -> None:
        assert resolve_stage_provider({}, "review") == "anthropic"

    def test_model_and_provider_resolve_independently(self) -> None:
        config = {
            "llm": {
                "provider": "deepseek",
                "model": "deepseek-v4-pro",
                "stage_providers": {"review": "anthropic"},
                "stage_models": {"review": "claude-sonnet-5-5"},
            }
        }
        assert resolve_stage_provider(config, "review") == "anthropic"
        assert resolve_stage_model(config, "review") == "claude-sonnet-5-5"
        # The pair is what a client is built from, and the temperature rule
        # follows the MODEL, not the provider.
        assert rejects_temperature(resolve_stage_model(config, "review")) is True


class TestCalibrationPin:
    """Phase 1j WP7: the pin is claude-sonnet-5-5 on anthropic, every stage."""

    def test_an_off_pin_review_model_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("WARNING", logger="lsar.llm_client"):
            check_calibration_pin("review", "deepseek-v4-pro")
        assert any("INVALID" in r.message for r in caplog.records)

    def test_the_pinned_model_does_not_warn(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("WARNING", logger="lsar.llm_client"):
            check_calibration_pin("review", "claude-sonnet-5-5", "anthropic")
        assert not any("INVALID" in r.message for r in caplog.records)

    def test_every_pipeline_stage_is_pinned(self, caplog: pytest.LogCaptureFixture) -> None:
        """Stages 1-3 used to be free to tier; they now build calibrated inputs."""
        for stage in ("ingestion", "venue_classification", "related_work"):
            caplog.clear()
            with caplog.at_level("WARNING", logger="lsar.llm_client"):
                check_calibration_pin(stage, "deepseek-v4-flash")
            assert any("INVALID" in r.message for r in caplog.records), stage

    def test_the_pinned_model_on_another_provider_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("WARNING", logger="lsar.llm_client"):
            check_calibration_pin("scoring", "claude-sonnet-5-5", "openai")
        assert any("INVALID" in r.message for r in caplog.records)

    def test_a_name_that_is_not_a_pipeline_stage_does_not_warn(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("WARNING", logger="lsar.llm_client"):
            check_calibration_pin(None, "deepseek-v4-flash")
            check_calibration_pin("report", "deepseek-v4-flash")
        assert not any("INVALID" in r.message for r in caplog.records)


class TestPipelineCache:
    def test_two_providers_with_one_model_name_get_two_clients(self) -> None:
        """The cache key is (provider, model), not model alone.

        Before this, a stage configured with the same model string on a
        different provider silently reused the first provider's client.
        """
        from lsar.pipeline import LSARPipeline

        pipeline = LSARPipeline.__new__(LSARPipeline)
        pipeline.config = {
            "llm": {
                "provider": "deepseek",
                "model": "shared-name",
                "stage_providers": {"review": "anthropic"},
            }
        }
        built: list[tuple[str, str]] = []

        def fake_create(config, stage=None):
            built.append(
                (resolve_stage_provider(config, stage), resolve_stage_model(config, stage))
            )
            return object()

        import lsar.pipeline as pipeline_module

        original = pipeline_module.create_llm_client
        pipeline_module.create_llm_client = fake_create  # type: ignore[assignment]
        try:
            pipeline._stage_clients = {
                ("deepseek", "shared-name"): object()
            }
            pipeline._stage_client("review")
            pipeline._stage_client("ingestion")
            pipeline._stage_client("review")  # cached
        finally:
            pipeline_module.create_llm_client = original  # type: ignore[assignment]

        assert built == [("anthropic", "shared-name")]
