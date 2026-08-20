"""J1 — an empty or truncated review must never become a score.

Measured on the full LSAR output history (57 runs, 2026-08-07): 21% of
all reviews had no weaknesses parsed, and those scored +0.83 HIGHER than
complete ones. Cause chain:

  1. Every client returned ``content or ""`` and never inspected
     finish_reason, so empty AND token-capped responses passed as
     reviews.
  2. llm.max_tokens was 4096 — below what the review templates ask for,
     and reasoning models spend part of it before emitting anything.
  3. OUTPUT_FORMAT orders Strengths (section 3) before Weaknesses
     (section 4), so a capped generation keeps the praise and loses the
     criticism.
  4. DimensionalScorer builds its prompt from strengths[:5] +
     weaknesses[:5] ONLY, so it then graded the paper on what survived.

Contamination reached 5 of 10 JLA anchors, 1 JEDM anchor, 1 AERA_OPEN
anchor, and cycle_102 of the audited routed run — the exact sample whose
7.5 the gate used as its median.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lsar.models import ReviewOutput
from lsar.stage4_review_generation.reviewer import IncompleteReviewError, Reviewer
from lsar.utils.llm_client import _guard_response
from lsar.utils.retry import TruncatedResponseError, retry_api_call


class TestGuardResponse:
    def test_empty_text_raises(self) -> None:
        with pytest.raises(TruncatedResponseError, match="empty response"):
            _guard_response("", "stop", "m", 4096, "test")

    def test_whitespace_only_raises(self) -> None:
        with pytest.raises(TruncatedResponseError, match="empty response"):
            _guard_response("   \n\t ", "stop", "m", 4096, "test")

    def test_openai_length_finish_reason_raises(self) -> None:
        with pytest.raises(TruncatedResponseError, match="token cap"):
            _guard_response("partial review text", "length", "m", 4096, "test")

    def test_anthropic_max_tokens_stop_reason_raises(self) -> None:
        with pytest.raises(TruncatedResponseError, match="token cap"):
            _guard_response("partial review text", "max_tokens", "m", 4096, "test")

    def test_complete_response_passes(self) -> None:
        _guard_response("a full review", "stop", "m", 4096, "test")  # no raise

    def test_unknown_stop_reason_passes(self) -> None:
        """Never invent a failure from an unrecognized reason."""
        _guard_response("a full review", None, "m", 4096, "test")
        _guard_response("a full review", "end_turn", "m", 4096, "test")


class TestTruncationIsRetryable:
    def test_default_retry_set_includes_truncation(self) -> None:
        """Truncation is usually transient — the retry must fire before
        the hard failure, or a flaky provider becomes a hard stop."""
        calls = {"n": 0}

        @retry_api_call(max_attempts=3, base_delay=0.001, max_delay=0.002)
        def flaky() -> str:
            calls["n"] += 1
            if calls["n"] < 3:
                raise TruncatedResponseError("cut off")
            return "complete review"

        assert flaky() == "complete review"
        assert calls["n"] == 3


def _reviewer(markdown: str) -> Reviewer:
    client = MagicMock()
    client.generate.return_value = markdown
    return Reviewer(client, {"llm": {"max_tokens": 16384, "temperature": 0.3}})


_COMPLETE = """## 1. Paper Summary
It studies a thing.

## 2. Relevance Assessment
- **Venue fit**: Strong - on topic.

## 3. Strengths (3-5 bullet points)
- Clear identification strategy.
- Large analytic sample.

## 4. Weaknesses (3-5 bullet points)
- No sensitivity analysis for unmeasured confounding.
- Attrition is not characterized.

## 5. Detailed Dimensional Assessment
| Dimension | Score | Justification |
"""

# The real failure shape: generation stops at the Strengths/Weaknesses
# boundary, so the review looks well-formed but has lost its criticism.
_TRUNCATED_AT_WEAKNESSES = _COMPLETE.split("## 4. Weaknesses")[0]


class TestReviewerRejectsIncompleteReviews:
    def test_complete_review_is_accepted(self) -> None:
        review, raw = _reviewer(_COMPLETE).generate_review("p", "s")
        assert review.strengths and review.weaknesses
        assert raw == _COMPLETE

    def test_truncated_at_the_weaknesses_boundary_raises(self) -> None:
        with pytest.raises(IncompleteReviewError, match="no weaknesses parsed"):
            _reviewer(_TRUNCATED_AT_WEAKNESSES).generate_review("p", "s")

    def test_empty_review_raises(self) -> None:
        with pytest.raises(IncompleteReviewError, match="empty"):
            _reviewer("").generate_review("p", "s")

    def test_error_names_what_is_missing_and_how_much_was_generated(self) -> None:
        with pytest.raises(IncompleteReviewError) as exc:
            _reviewer(_TRUNCATED_AT_WEAKNESSES).generate_review("p", "s")
        msg = str(exc.value)
        assert "no weaknesses parsed" in msg
        assert "chars generated" in msg


class TestRegressionOnRealArtifacts:
    """Reproduce the shapes actually found on disk."""

    def test_the_0_byte_review_that_scored_7_4_accept(self) -> None:
        """outputs/aera_open_ej1494592_20260807_204333: review.md was
        0 bytes and scores.json said 7.4 'Accept'."""
        with pytest.raises(IncompleteReviewError):
            _reviewer("").generate_review("p", "s")

    def test_strengths_only_review_that_scored_8_3(self) -> None:
        """outputs/aera_open_ej1494590_20260807_203818: 3 strengths,
        0 weaknesses, scored 8.3 — the highest of its batch."""
        review = ReviewOutput(strengths=["a", "b", "c"], weaknesses=[])
        from lsar.stage5_scoring.dimensional_scorer import DimensionalScorer
        from lsar.models import PaperMetadata, VenueClassification

        scorer = DimensionalScorer(MagicMock(), {})
        with pytest.raises(ValueError, match="weaknesses"):
            scorer.score(
                "text",
                PaperMetadata(title="T", abstract="A"),
                VenueClassification(venue="AERA_OPEN", confidence=1.0, reasoning="r"),
                review,
            )
