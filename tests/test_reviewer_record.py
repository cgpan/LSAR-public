"""The reviewer model is recorded in every scores file (brief section 5).

A threshold computed from one pipeline's reviews is not valid for another's,
and before this nothing in the report said which model produced the scores.
reviewer_record is the pure function the pipeline calls.

Phase 1j WP7 moved the pin from deepseek-v4-pro (the 2026-07 calibrations) to
claude-sonnet-5-5 on every stage, and made validity depend on three things:
the configuration, the review's own ledger, and the pipeline the venue's
threshold was computed on.
"""
from __future__ import annotations

import json

from lsar.pipeline import reviewer_record
from lsar.utils.llm_client import PINNED_PIPELINE, PIPELINE_STAGES

SONNET = {"llm": {"provider": "anthropic", "model": "claude-sonnet-5-5"}}
PINNED_CALIBRATION = {"calibrated": True, "p25": 5.0, "pipeline": PINNED_PIPELINE}


def _calls(*models: str, provider: str = "anthropic") -> list[dict]:
    return [
        {"provider": provider, "model": model, "stage": stage,
         "prompt_tokens": 10, "completion_tokens": 5, "cached_prompt_tokens": 0}
        for model, stage in zip(models, PIPELINE_STAGES * 4)
    ]


class TestReviewerRecord:
    def test_the_pinned_config_is_valid(self) -> None:
        record = reviewer_record(
            SONNET,
            ledger_calls=_calls("claude-sonnet-5-5", "claude-sonnet-5-5"),
            venue="AERA_OPEN",
            venue_calibration=PINNED_CALIBRATION,
        )
        assert record["thresholds_valid"] is True
        assert record["pipeline_on_pin"] is True
        assert record["ledger_off_pin_calls"] == 0
        assert "advisory" not in record

    def test_an_off_pin_model_invalidates_and_marks_advisory(self) -> None:
        record = reviewer_record(
            {
                "llm": {
                    "provider": "deepseek",
                    "stage_providers": {"review": "anthropic"},
                    "stage_models": {
                        "review": "claude-sonnet-5-5",
                        "scoring": "claude-sonnet-5-5",
                    },
                }
            },
            ledger_calls=_calls("claude-sonnet-5-5"),
            venue="AERA_OPEN",
            venue_calibration=PINNED_CALIBRATION,
        )
        assert record["thresholds_valid"] is False
        assert record["advisory"] is True
        assert record["review_model"] == "claude-sonnet-5-5"
        assert record["review_provider"] == "anthropic"
        assert "ADVISORY" in record["note"]
        assert record["pipeline_on_pin"] is False

    def test_the_old_deepseek_pin_is_now_off_pin(self) -> None:
        """The 2026-07 pin is what marked every Phase 1i score advisory."""
        record = reviewer_record(
            {
                "llm": {
                    "provider": "deepseek",
                    "stage_models": {
                        "review": "deepseek-v4-pro",
                        "scoring": "deepseek-v4-pro",
                    },
                }
            },
            ledger_calls=_calls("deepseek-v4-pro", provider="openai-compatible"),
            venue="AERA_OPEN",
            venue_calibration=PINNED_CALIBRATION,
        )
        assert record["thresholds_valid"] is False
        assert record["calibration_pin"] == "claude-sonnet-5-5"

    def test_both_model_ids_are_recorded(self) -> None:
        record = reviewer_record(
            {
                "llm": {
                    "provider": "deepseek",
                    "stage_models": {
                        "review": "deepseek-v4-pro",
                        "scoring": "deepseek-v4-flash",
                    },
                }
            }
        )
        assert record["review_model"] == "deepseek-v4-pro"
        assert record["scoring_model"] == "deepseek-v4-flash"
        assert record["thresholds_valid"] is False

    def test_every_stage_model_is_recorded(self) -> None:
        record = reviewer_record(SONNET)
        assert set(record["stage_models"]) == set(PIPELINE_STAGES)
        for entry in record["stage_models"].values():
            assert entry == {"provider": "anthropic", "model": "claude-sonnet-5-5"}

    def test_the_record_serialises(self) -> None:
        json.dumps(reviewer_record({"llm": {"provider": "deepseek"}}))
        json.dumps(
            reviewer_record(SONNET, _calls("claude-sonnet-5-5"), "AERA_OPEN", PINNED_CALIBRATION)
        )

    def test_a_config_without_stage_models_falls_back_to_the_global_model(self) -> None:
        record = reviewer_record(
            SONNET,
            ledger_calls=_calls("claude-sonnet-5-5"),
            venue="AERA_OPEN",
            venue_calibration=PINNED_CALIBRATION,
        )
        assert record["review_model"] == "claude-sonnet-5-5"
        assert record["thresholds_valid"] is True
        deepseek = reviewer_record(
            {"llm": {"provider": "deepseek", "model": "deepseek-v4-pro"}},
            ledger_calls=_calls("claude-sonnet-5-5"),
            venue="AERA_OPEN",
            venue_calibration=PINNED_CALIBRATION,
        )
        assert deepseek["review_model"] == "deepseek-v4-pro"
        assert deepseek["thresholds_valid"] is False


class TestTheLedgerDecides:
    """Configured for the pin is not enough: the ledger must show it."""

    def test_one_off_pin_ledger_call_makes_the_review_advisory(self) -> None:
        # e.g. a server-side fallback answered the review with another model
        record = reviewer_record(
            SONNET,
            ledger_calls=_calls("claude-sonnet-5-5", "claude-haiku-5-5", "claude-sonnet-5-5"),
            venue="AERA_OPEN",
            venue_calibration=PINNED_CALIBRATION,
        )
        assert record["thresholds_valid"] is False
        assert record["ledger_off_pin_calls"] == 1
        assert any("claude-haiku-5-5" in reason for reason in record["advisory_reasons"])

    def test_the_right_model_on_the_wrong_provider_is_off_pin(self) -> None:
        record = reviewer_record(
            SONNET,
            ledger_calls=_calls("claude-sonnet-5-5", provider="openai-compatible"),
            venue="AERA_OPEN",
            venue_calibration=PINNED_CALIBRATION,
        )
        assert record["thresholds_valid"] is False

    def test_an_empty_ledger_proves_nothing(self) -> None:
        record = reviewer_record(
            SONNET, ledger_calls=[], venue="AERA_OPEN", venue_calibration=PINNED_CALIBRATION
        )
        assert record["thresholds_valid"] is False
        assert record["ledger_calls"] == 0

    def test_no_ledger_at_all_is_advisory(self) -> None:
        record = reviewer_record(SONNET, venue="AERA_OPEN", venue_calibration=PINNED_CALIBRATION)
        assert record["thresholds_valid"] is False
        assert "no ledger was checked" in record["advisory_reasons"]


class TestTheVenueThresholdMustShareThePipeline:
    def test_a_threshold_from_the_mixed_pipeline_does_not_apply(self) -> None:
        record = reviewer_record(
            SONNET,
            ledger_calls=_calls("claude-sonnet-5-5"),
            venue="JEDM",
            venue_calibration={"calibrated": True, "p25": 5.425,
                               "reviewer": "claude-sonnet-5-5"},
        )
        assert record["thresholds_valid"] is False
        assert record["threshold_pipeline"] is None

    def test_a_threshold_naming_another_pipeline_does_not_apply(self) -> None:
        record = reviewer_record(
            SONNET,
            ledger_calls=_calls("claude-sonnet-5-5"),
            venue="AERA_OPEN",
            venue_calibration={"pipeline": "review+scoring:anthropic/claude-sonnet-5-5"},
        )
        assert record["thresholds_valid"] is False

    def test_an_uncalibrated_venue_is_advisory(self) -> None:
        record = reviewer_record(
            SONNET, ledger_calls=_calls("claude-sonnet-5-5"), venue="MBR", venue_calibration={}
        )
        assert record["thresholds_valid"] is False
