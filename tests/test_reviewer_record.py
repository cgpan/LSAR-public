"""The reviewer model is recorded in every scores file (brief section 5).

A threshold computed from one model's reviews is not valid for another model's,
and before this nothing in the report said which model produced the scores.
reviewer_record is the pure function the pipeline calls.
"""
from __future__ import annotations

import json

from lsar.pipeline import reviewer_record


class TestReviewerRecord:
    def test_the_pinned_config_is_valid(self) -> None:
        record = reviewer_record(
            {
                "llm": {
                    "provider": "deepseek",
                    "stage_models": {
                        "review": "deepseek-v4-pro",
                        "scoring": "deepseek-v4-pro",
                    },
                }
            }
        )
        assert record["thresholds_valid"] is True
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
            }
        )
        assert record["thresholds_valid"] is False
        assert record["advisory"] is True
        assert record["review_model"] == "claude-sonnet-5-5"
        assert record["review_provider"] == "anthropic"
        assert "ADVISORY" in record["note"]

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

    def test_the_record_serialises(self) -> None:
        json.dumps(reviewer_record({"llm": {"provider": "deepseek"}}))

    def test_a_config_without_stage_models_falls_back_to_the_global_model(self) -> None:
        record = reviewer_record(
            {"llm": {"provider": "deepseek", "model": "deepseek-v4-pro"}}
        )
        assert record["review_model"] == "deepseek-v4-pro"
        assert record["thresholds_valid"] is True
