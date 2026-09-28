"""Tests for Stage 5: Dimensional Scoring."""

from unittest.mock import MagicMock

from lsar.models import DimensionalScore, ReviewOutput
from lsar.stage5_scoring.dimensional_scorer import DimensionalScorer
from lsar.stage5_scoring.score_calibrator import ScoreCalibrator


class TestDimensionalScorer:
    def test_score_returns_8_dimensions(self):
        mock_llm = MagicMock()
        mock_llm.generate_json.return_value = {
            "dimensions": [
                {"name": "Relevance", "score": 8, "justification": "Good fit"},
                {"name": "Novelty", "score": 7, "justification": "Novel approach"},
                {"name": "Theoretical/Conceptual Grounding", "score": 6, "justification": "OK"},
                {"name": "Methodological Rigor", "score": 8, "justification": "Sound methods"},
                {
                    "name": "Empirical Support / Results",
                    "score": 7,
                    "justification": "Good results",
                },
                {"name": "Significance & Impact", "score": 6, "justification": "Moderate impact"},
                {"name": "Ethics, Fairness & Equity", "score": 5, "justification": "Not addressed"},
                {"name": "Clarity of Communication", "score": 8, "justification": "Well written"},
            ]
        }

        scorer = DimensionalScorer(mock_llm, {})
        from lsar.models import PaperMetadata, VenueClassification

        metadata = PaperMetadata(title="Test", abstract="Test abstract")
        venue = VenueClassification(venue="EDM", confidence=0.85, reasoning="test")
        review = ReviewOutput(strengths=["Good"], weaknesses=["Bad"])

        scores = scorer.score("text", metadata, venue, review)
        assert len(scores) == 8
        assert all(isinstance(s, DimensionalScore) for s in scores)
        assert all(1 <= s.score <= 10 for s in scores)

    def test_score_clamps_values(self):
        mock_llm = MagicMock()
        mock_llm.generate_json.return_value = {
            "dimensions": [
                {"name": "Relevance", "score": 15, "justification": "Too high"},
                {"name": "Novelty", "score": -1, "justification": "Too low"},
            ]
        }

        scorer = DimensionalScorer(mock_llm, {})
        from lsar.models import PaperMetadata, VenueClassification

        metadata = PaperMetadata(title="Test", abstract="Test")
        venue = VenueClassification(venue="EDM", confidence=0.85, reasoning="test")
        # J1: this used to pass a bare ReviewOutput() — i.e. it asserted
        # that scoring an EMPTY review works. That is the defect, not the
        # contract: the scoring prompt is built from the strengths and
        # weaknesses lists alone. Clamping is what this test is for, so
        # give it a complete review.
        review = ReviewOutput(strengths=["Good"], weaknesses=["Bad"])

        scores = scorer.score("text", metadata, venue, review)
        for s in scores:
            assert 1 <= s.score <= 10

    def test_refuses_to_score_a_review_missing_weaknesses(self):
        """J1: a truncated review keeps the praise and loses the
        criticism, so scoring it produced a systematically inflated
        result (+0.83 across 21% of all historical runs)."""
        import pytest

        from lsar.models import PaperMetadata, VenueClassification

        scorer = DimensionalScorer(MagicMock(), {})
        metadata = PaperMetadata(title="Test", abstract="Test")
        venue = VenueClassification(venue="EDM", confidence=0.85, reasoning="test")

        with pytest.raises(ValueError, match="weaknesses"):
            scorer.score(
                "text", metadata, venue,
                ReviewOutput(strengths=["Good"], weaknesses=[]),
            )
        with pytest.raises(ValueError, match="strengths"):
            scorer.score(
                "text", metadata, venue,
                ReviewOutput(strengths=[], weaknesses=["Bad"]),
            )
        with pytest.raises(ValueError):
            scorer.score("text", metadata, venue, ReviewOutput())

    # This used to be test_default_scores_on_failure, which pinned the
    # defect: a failed call returned a 5 on every dimension, an overall
    # 5.0 indistinguishable from a real review. A failure now raises.

    def _score_with(self, mock_llm):
        from lsar.models import PaperMetadata, VenueClassification

        scorer = DimensionalScorer(mock_llm, {})
        return scorer.score(
            "text",
            PaperMetadata(title="Test", abstract="Test"),
            VenueClassification(venue="EDM", confidence=0.85, reasoning="test"),
            ReviewOutput(strengths=["Good"], weaknesses=["Bad"]),
        )

    def test_a_failed_call_raises_instead_of_scoring_five(self):
        import pytest

        from lsar.stage5_scoring import ScoringFailedError

        mock_llm = MagicMock()
        mock_llm.generate_json.side_effect = Exception("API error")
        with pytest.raises(ScoringFailedError, match="API error"):
            self._score_with(mock_llm)
        assert not hasattr(DimensionalScorer, "_default_scores")

    def test_an_answer_with_no_dimensions_raises(self):
        """Otherwise every dimension would be filled in with a 5."""
        import pytest

        from lsar.stage5_scoring import ScoringFailedError

        mock_llm = MagicMock()
        mock_llm.generate_json.return_value = {"scores": "wrong key"}
        with pytest.raises(ScoringFailedError, match="no dimension scores"):
            self._score_with(mock_llm)

    def test_a_provider_reason_is_carried(self):
        import pytest

        from lsar.stage5_scoring import ScoringFailedError
        from lsar.utils.retry import ProviderRequestError

        mock_llm = MagicMock()
        mock_llm.generate_json.side_effect = ProviderRequestError("NO_CREDIT", "no balance")
        with pytest.raises(ScoringFailedError) as excinfo:
            self._score_with(mock_llm)
        assert excinfo.value.code == "NO_CREDIT"


class TestScoreCalibrator:
    def setup_method(self):
        self.calibrator = ScoreCalibrator({})

    def test_equal_weights_average(self):
        """Test overall score is average with equal weights."""
        scores = [
            DimensionalScore(name="Relevance", score=8, justification=""),
            DimensionalScore(name="Novelty", score=6, justification=""),
            DimensionalScore(name="Theoretical/Conceptual Grounding", score=7, justification=""),
            DimensionalScore(name="Methodological Rigor", score=8, justification=""),
            DimensionalScore(name="Empirical Support / Results", score=7, justification=""),
            DimensionalScore(name="Significance & Impact", score=6, justification=""),
            DimensionalScore(name="Ethics, Fairness & Equity", score=5, justification=""),
            DimensionalScore(name="Clarity of Communication", score=8, justification=""),
        ]

        # For a venue with no special weights (like using unknown venue)
        result = self.calibrator.calibrate(scores, "UNKNOWN")
        # Equal weights → simple average: (8+6+7+8+7+6+5+8)/8 = 6.875
        assert abs(result.overall_score - 6.9) < 0.1

    def test_venue_weights_edm(self):
        """Test EDM weights emphasize methods and results."""
        scores = [
            DimensionalScore(name="Relevance", score=7, justification=""),
            DimensionalScore(name="Novelty", score=7, justification=""),
            DimensionalScore(name="Theoretical/Conceptual Grounding", score=7, justification=""),
            DimensionalScore(name="Methodological Rigor", score=9, justification=""),
            DimensionalScore(name="Empirical Support / Results", score=9, justification=""),
            DimensionalScore(name="Significance & Impact", score=7, justification=""),
            DimensionalScore(name="Ethics, Fairness & Equity", score=7, justification=""),
            DimensionalScore(name="Clarity of Communication", score=7, justification=""),
        ]

        result = self.calibrator.calibrate(scores, "EDM")
        # All scores on 1-10 scale now. With methods (1.3x) and results (1.2x) weighted higher,
        # the weighted average should be ~7.5-7.7 (above the equal-weight average of 7.5).
        assert 7.0 <= result.overall_score <= 8.5

    def test_all_venues_use_10_scale(self):
        """All venues should display scores on 1-10 scale (no Likert mapping)."""
        scores = [DimensionalScore(name=f"Dim{i}", score=7) for i in range(8)]
        for venue in ("AIED", "EDM", "LAK", "L@S"):
            result = self.calibrator.calibrate(scores, venue)
            assert 6.5 <= result.overall_score <= 7.5, f"{venue} score out of range"

    def test_recommendation_mapping(self):
        """Test score to recommendation label mapping with recalibrated thresholds."""
        assert self.calibrator._score_to_recommendation(9.0) == "Strong Accept"
        assert self.calibrator._score_to_recommendation(7.5) == "Accept"
        assert self.calibrator._score_to_recommendation(6.5) == "Weak Accept"
        assert self.calibrator._score_to_recommendation(5.5) == "Borderline"
        assert self.calibrator._score_to_recommendation(4.5) == "Weak Reject"
        assert self.calibrator._score_to_recommendation(3.0) == "Reject"
        assert self.calibrator._score_to_recommendation(1.0) == "Strong Reject"

    def test_edm_weighted_average_realistic(self):
        """Test EDM-weighted average with realistic scores from the edm_1 review.

        Dimensions [7, 5, 6, 5, 6, 6, 5, 5] with EDM weights should produce
        a Borderline recommendation, not Weak Reject or Reject.
        """
        scores = [
            DimensionalScore(name="Relevance", score=7, justification=""),
            DimensionalScore(name="Novelty", score=5, justification=""),
            DimensionalScore(name="Theoretical/Conceptual Grounding", score=6, justification=""),
            DimensionalScore(name="Methodological Rigor", score=5, justification=""),
            DimensionalScore(name="Empirical Support / Results", score=6, justification=""),
            DimensionalScore(name="Significance & Impact", score=6, justification=""),
            DimensionalScore(name="Ethics, Fairness & Equity", score=5, justification=""),
            DimensionalScore(name="Clarity of Communication", score=5, justification=""),
        ]

        result = self.calibrator.calibrate(scores, "EDM")
        # EDM maps to Likert, but the 1-10 weighted avg should be ~5.63
        # Under new thresholds: 5.0-6.0 = "Borderline"
        assert result.recommendation == "Borderline"

    def test_confidence_interval_bounds(self):
        """Test CI is within valid range."""
        scores = [
            DimensionalScore(name=f"Dim{i}", score=s)
            for i, s in enumerate([3, 5, 7, 9, 4, 6, 8, 2])
        ]
        result = self.calibrator.calibrate(scores, "LAK")
        ci = result.confidence_interval
        assert ci[0] >= 1.0
        assert ci[1] <= 10.0
        assert ci[0] <= ci[1]
