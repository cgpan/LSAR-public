"""Score calibration and overall score computation.

Combines dimensional scores into an overall score using venue-specific
weights, with calibration to venue-native scales.
"""

from __future__ import annotations

import math

from lsar.models import DimensionalScore, ReviewScores
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage5.score_calibrator")

# Venue-specific weight adjustments (multipliers applied to base weight of 1.0)
# Ethics weight reduced: most technical papers don't foreground ethics, and the
# dimension consistently receives 4-5 for papers that simply don't discuss it.
# Papers that DO focus on ethics will naturally score higher on this dimension.
VENUE_WEIGHTS: dict[str, dict[str, float]] = {
    "LAK": {
        "Relevance": 1.3,
        "Theoretical/Conceptual Grounding": 1.2,
        "Significance & Impact": 1.2,
        "Ethics, Fairness & Equity": 0.8,
    },
    "AIED": {
        "Novelty": 1.2,
        "Theoretical/Conceptual Grounding": 1.1,
        "Ethics, Fairness & Equity": 0.7,
    },
    "EDM": {
        "Novelty": 1.2,
        "Methodological Rigor": 1.3,
        "Empirical Support / Results": 1.2,
        "Ethics, Fairness & Equity": 0.6,
    },
    "L@S": {
        "Methodological Rigor": 1.2,
        "Empirical Support / Results": 1.2,
        "Significance & Impact": 1.3,
        "Ethics, Fairness & Equity": 0.7,
    },
    # Journal venues (2026-07-10, user decision): Ethics weighted LOW -
    # papers are not forced to foreground ethics; those that do still
    # earn it on the dimension itself. Family emphases per venue type.
    "JEDM": {  # applied EDM journal
        "Methodological Rigor": 1.3,
        "Empirical Support / Results": 1.2,
        "Novelty": 1.1,
        "Ethics, Fairness & Equity": 0.5,
    },
    "JLA": {   # applied learning analytics
        "Relevance": 1.2,
        "Significance & Impact": 1.2,
        "Methodological Rigor": 1.1,
        "Ethics, Fairness & Equity": 0.6,
    },
    "JEM": {   # measurement methods
        "Methodological Rigor": 1.4,
        "Empirical Support / Results": 1.2,
        "Novelty": 1.1,
        "Ethics, Fairness & Equity": 0.4,
    },
    "PSYCHOMETRIKA": {
        "Methodological Rigor": 1.5,
        "Novelty": 1.3,
        "Theoretical/Conceptual Grounding": 1.2,
        "Ethics, Fairness & Equity": 0.4,
    },
    "MBR": {
        "Methodological Rigor": 1.4,
        "Theoretical/Conceptual Grounding": 1.2,
        "Ethics, Fairness & Equity": 0.4,
    },
    "JEBS": {
        "Methodological Rigor": 1.4,
        "Empirical Support / Results": 1.2,
        "Ethics, Fairness & Equity": 0.5,
    },
    "JREE": {
        "Methodological Rigor": 1.3,
        "Empirical Support / Results": 1.3,
        "Significance & Impact": 1.2,
        "Ethics, Fairness & Equity": 0.5,
    },
    # AERA Open (2026-08, Option C dual-target decision): causal-applied
    # family, policy-facing OA journal. Identification rigor is the primary
    # axis; Ethics low per the standing journal-Ethics decision (0.4-0.6).
    "AERA_OPEN": {
        "Methodological Rigor": 1.4,
        "Empirical Support / Results": 1.2,
        "Significance & Impact": 1.2,
        "Ethics, Fairness & Equity": 0.5,
    },
}

# Recommendation thresholds (on 1-10 scale)
# Calibrated based on:
# - CycleReviewer (Weng et al., ICLR 2025): accepted papers average 5.69
# - Target venue acceptance rates: 25-35%
# - Prompt calibration anchors: "accept-worthy" papers score ~7 on dimensions
# - After weighted averaging with ethics downweighting, accept-worthy papers
#   should land in the 6.0-7.5 range
# Thresholds should be re-evaluated after collecting pairwise calibration data
RECOMMENDATION_THRESHOLDS = [
    (8.5, "Strong Accept"),
    (7.0, "Accept"),
    (6.0, "Weak Accept"),
    (5.0, "Borderline"),
    (4.0, "Weak Reject"),
    (2.5, "Reject"),
    (0.0, "Strong Reject"),
]


class ScoreCalibrator:
    """Calibrates dimensional scores into an overall recommendation."""

    def __init__(self, config: dict):
        self.config = config

    def calibrate(
        self,
        scores: list[DimensionalScore],
        venue: str,
    ) -> ReviewScores:
        """Combine dimensional scores into an overall score.

        Args:
            scores: List of 8 DimensionalScore objects.
            venue: Venue abbreviation for weight selection.

        Returns:
            ReviewScores with overall score, CI, and recommendation.
        """
        weights = self._get_weights(venue)

        # Weighted average
        weighted_sum = sum(s.score * weights.get(s.name, 1.0) for s in scores)
        total_weight = sum(weights.get(s.name, 1.0) for s in scores)
        overall = weighted_sum / total_weight if total_weight > 0 else 5.0

        # Always display on 1-10 scale for consistency.
        # The _map_to_likert() method is retained for future use if a
        # venue-specific 1-5 output is explicitly needed.
        overall_display = round(overall, 1)

        # Confidence interval
        ci = self._compute_confidence_interval(scores, overall)

        # Recommendation label (always based on 1-10 scale)
        recommendation = self._score_to_recommendation(overall)

        result = ReviewScores(
            dimensions=scores,
            overall_score=overall_display,
            confidence_interval=ci,
            recommendation=recommendation,
        )

        logger.info(
            "Calibrated scores: overall=%.1f, recommendation=%s, CI=(%.1f, %.1f)",
            overall_display,
            recommendation,
            ci[0],
            ci[1],
        )
        return result

    def _get_weights(self, venue: str) -> dict[str, float]:
        """Get venue-specific dimension weights.

        Args:
            venue: Venue abbreviation.

        Returns:
            Dict mapping dimension name to weight.
        """
        return VENUE_WEIGHTS.get(venue, {})

    def _map_to_likert(self, score_10: float) -> float:
        """Map 1-10 scale to 1-5 Likert scale.

        Note: This mapping is approximate. AIED/EDM internal review forms use
        varying scales. The 1-10 scale is our canonical internal representation.
        Only apply this mapping if a venue-specific 1-5 output is explicitly needed.

        Formula: (score - 1) / 9 * 4 + 1

        Args:
            score_10: Score on 1-10 scale.

        Returns:
            Score on 1-5 scale, rounded to 1 decimal.
        """
        mapped = (score_10 - 1) / 9 * 4 + 1
        return round(mapped, 1)

    def _score_to_recommendation(self, score: float) -> str:
        """Map overall score to recommendation label.

        Args:
            score: Overall score on 1-10 scale.

        Returns:
            Recommendation string.
        """
        for threshold, label in RECOMMENDATION_THRESHOLDS:
            if score >= threshold:
                return label
        return "Strong Reject"

    def _compute_confidence_interval(
        self,
        scores: list[DimensionalScore],
        mean: float,
    ) -> tuple[float, float]:
        """Compute a simple confidence interval from score variance.

        Uses standard error of the mean across dimensions.

        Args:
            scores: Dimensional scores.
            mean: Overall mean score.

        Returns:
            Tuple (lower, upper) bounds.
        """
        if len(scores) < 2:
            return (mean - 1.0, mean + 1.0)

        variance = sum((s.score - mean) ** 2 for s in scores) / len(scores)
        std_dev = math.sqrt(variance)
        margin = std_dev * 1.96 / math.sqrt(len(scores))  # 95% CI

        lower = max(1.0, round(mean - margin, 1))
        upper = min(10.0, round(mean + margin, 1))
        return (lower, upper)
