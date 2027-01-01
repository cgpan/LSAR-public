"""Stage 5: Dimensional Scoring.

Generates scores across 8 venue-adapted dimensions and calibrates
them into an overall score with venue-specific weighting.
"""

from __future__ import annotations

from pathlib import Path

from lsar.models import (
    PaperMetadata,
    ReviewOutput,
    ReviewScores,
    VenueClassification,
)
from lsar.stage5_scoring.dimensional_scorer import DimensionalScorer, ScoringFailedError
from lsar.stage5_scoring.score_calibrator import ScoreCalibrator
from lsar.utils.file_io import write_json
from lsar.utils.llm_client import LLMClient
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage5")

__all__ = ["ScoringFailedError", "run_stage5"]


def run_stage5(
    markdown_text: str,
    metadata: PaperMetadata,
    venue: VenueClassification,
    review: ReviewOutput,
    output_dir: Path,
    config: dict,
    llm_client: LLMClient,
) -> ReviewScores:
    """Run Stage 5: Dimensional Scoring.

    Args:
        markdown_text: Full paper in Markdown.
        metadata: Paper metadata from Stage 1.
        venue: Venue classification from Stage 2.
        review: Review output from Stage 4.
        output_dir: Directory to save intermediate outputs.
        config: Configuration dictionary.
        llm_client: LLM client.

    Returns:
        ReviewScores with dimensional and overall scores.

    Raises:
        ScoringFailedError: The model gave no complete set of scores. Nothing
            is written to scores.json.
    """
    logger.info("Stage 5: Scoring for venue %s", venue.venue)

    # Generate dimensional scores
    scorer = DimensionalScorer(llm_client, config)
    dimensions = scorer.score(markdown_text, metadata, venue, review)

    # Calibrate to overall score
    calibrator = ScoreCalibrator(config)
    scores = calibrator.calibrate(dimensions, venue.venue)

    # Save output. Phase 1f logging-only: carry the answering model so the
    # EDM-ARS score files no longer record answer_model: null.
    from lsar.utils.model_record import record_answer_model

    write_json(
        output_dir / "scores.json",
        record_answer_model(scores.to_dict(), llm_client),
    )

    logger.info(
        "Stage 5 complete: overall score %.1f (%s)", scores.overall_score, scores.recommendation
    )
    return scores
