"""Record the answer model on LSAR review/scoring artifacts (logging only).

Phase 1f section 1: the Phase 1e score files record answer_model: null, so the
model that actually wrote each review is unknown. LSAR's Anthropic client
already exposes last_response_model (set on every generate()), but the review
and score artifacts did not carry it. This module adds the field to the written
payload and nothing else: prompts, templates and scoring code are untouched and
tests/test_answer_model_logging.py pins their hashes to prove it.
"""
from __future__ import annotations

from typing import Any


def answered_by(llm_client: Any) -> str | None:
    """The model that answered the last call, when the client exposes it."""
    model = getattr(llm_client, "last_response_model", None)
    if model is None:
        return None
    text = str(model).strip()
    return text or None


def record_answer_model(payload: dict[str, Any], llm_client: Any) -> dict[str, Any]:
    """Add answer_model to a JSON-ready artifact payload; change nothing else."""
    if not isinstance(payload, dict):
        return payload
    model = answered_by(llm_client)
    if model:
        payload["answer_model"] = model
        payload["answer_model_source"] = "llm_client.last_response_model"
    return payload
