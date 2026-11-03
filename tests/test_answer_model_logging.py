"""Phase 1f LSAR logging-only change: record answer_model, touch nothing else.

The owner approved a separate, logging-only LSAR commit before the freeze, with
a test showing that LSAR's prompts and scoring code are unchanged. The pinned
sha256 values below were computed BEFORE the change; if any prompt, template or
scoring module changes, this test fails.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from lsar.utils.model_record import record_answer_model

ROOT = Path(__file__).resolve().parents[1]

#: sha256 of every prompt/scoring source at the commit before the logging change.
PINNED = {
    "lsar/stage4_review_generation/prompt_builder.py": "921e8f14fa15bafb2f5c46002f727501b1ef63a27da2e07263ff105559ee89e3",
    "lsar/stage4_review_generation/reviewer.py": "1bfda81af4bf458325a7b399c65fc5e9cc7231bcb29d297a30fa35d1b3e3ef85",
    "lsar/stage5_scoring/dimensional_scorer.py": "1d36718c0818df426f332da36a58447c24a23668c0ea50098a8fecbaffc33d04",
    "lsar/stage5_scoring/score_calibrator.py": "0f4f4e94c2f505396ea5442248ee5561ca532b96aad5808bfc510691ff333d54",
    "lsar/stage4_review_generation/templates/aera_open_template.md": "47293c8729883f10ef7840e7aab30de384a7a763895b70220a4e50ad79ba08bb",
    "lsar/stage4_review_generation/templates/edm_template.md": "c8bcb1a4cb0ecf219224e441b6e3fbf8a043bdcbca79aff793748cd7d70c4d23",
    "lsar/stage4_review_generation/templates/jedm_template.md": "cbdd177d7f7f4736ac3267e5f529731b3819555dcfc4319ad89ab3de1c3b497d",
    "lsar/stage4_review_generation/templates/jla_template.md": "6c87cc70003dd4566ecbd65f0ca015953421a90ddd645cfcaa1a18d7a21147bd",
}


def test_prompts_and_scoring_code_are_unchanged() -> None:
    for relative, expected in PINNED.items():
        digest = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert digest == expected, "prompt/scoring source changed: " + relative


def test_answer_model_is_added_and_nothing_else_changes() -> None:
    payload = {"overall_score": 5.4, "dimensions": [{"name": "Novelty", "score": 5}], "recommendation": "Borderline"}
    original = {"overall_score": 5.4, "dimensions": [{"name": "Novelty", "score": 5}], "recommendation": "Borderline"}

    class _Client:
        last_response_model = "claude-sonnet-5-5"

    recorded = record_answer_model(payload, _Client())
    assert recorded["answer_model"] == "claude-sonnet-5-5"
    assert recorded["answer_model_source"] == "llm_client.last_response_model"
    for key, value in original.items():
        assert recorded[key] == value


def test_payload_is_untouched_when_the_client_records_no_model() -> None:
    payload = {"overall_score": 3.8}

    class _Client:
        pass

    recorded = record_answer_model(payload, _Client())
    assert "answer_model" not in recorded
    assert recorded == {"overall_score": 3.8}
