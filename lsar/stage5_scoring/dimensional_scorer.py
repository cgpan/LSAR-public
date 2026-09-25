"""Dimensional scoring using LLM.

Generates scores across 8 venue-adapted dimensions on a 1-10 scale,
each with a brief justification.
"""

from __future__ import annotations

from lsar.models import (
    DimensionalScore,
    PaperMetadata,
    ReviewOutput,
    VenueClassification,
)
from lsar.utils.llm_client import LLMClient
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage5.dimensional_scorer")


class ScoringFailedError(RuntimeError):
    """No score could be produced for this review.

    This used to be answered with a score of 5 on every dimension
    ("Default score (scoring failed)"), which the calibrator turned into
    an overall 5.0, a recommendation and a report indistinguishable from
    a real review. A gate then treated it as a real sample -- it could
    join a median, trigger a paid revision cycle, or pass in an advisory
    venue -- and run_stage5 wrote it to scores.json, where the
    calibration scripts would have read it as an anchor score. A failed
    scoring now produces no score at all.

    ``code`` carries the provider's reason when there is one (e.g.
    NO_CREDIT, from :class:`lsar.utils.retry.ProviderRequestError`).
    """

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


DIMENSIONS = [
    (
        "Relevance",
        "Is the paper addressing an important problem for the target "
        "community? Does it fit the venue scope?",
    ),
    (
        "Novelty",
        "Is there a genuinely new contribution (method, finding, "
        "framework, system)? Not incremental?",
    ),
    (
        "Theoretical/Conceptual Grounding",
        "Is the work situated in appropriate theory? Is literature coverage sufficient?",
    ),
    (
        "Methodological Rigor",
        "Are methods sound, well-described, justified? "
        "Appropriate for the research questions? Reproducible?",
    ),
    (
        "Empirical Support / Results",
        "Do claims have adequate evidence? Are negative results "
        "handled appropriately? Statistical validity?",
    ),
    (
        "Significance & Impact",
        "Does this work matter? Will it influence practice, policy, "
        "or future research? Is it scalable?",
    ),
    (
        "Ethics, Fairness & Equity",
        "Are ethical implications considered? Demographic reporting? "
        "Bias analysis? Inclusive sampling?",
    ),
    (
        "Clarity of Communication",
        "Is the paper well-written for an interdisciplinary audience? "
        "Are figures, tables, structure effective?",
    ),
]


class DimensionalScorer:
    """Generates 8-dimension scores from an LLM."""

    def __init__(self, llm_client: LLMClient, config: dict):
        self.llm_client = llm_client
        self.config = config

    def score(
        self,
        markdown_text: str,
        metadata: PaperMetadata,
        venue: VenueClassification,
        review: ReviewOutput,
    ) -> list[DimensionalScore]:
        """Generate dimensional scores with justifications.

        Args:
            markdown_text: Full paper in Markdown.
            metadata: Paper metadata.
            venue: Venue classification.
            review: Review output from Stage 4.

        Returns:
            List of 8 DimensionalScore objects.
        """
        logger.info("Generating dimensional scores for venue %s", venue.venue)

        # J1 (2026-08-07): this prompt is built ONLY from the strengths
        # and weaknesses lists, so a review missing either half is
        # scored on what survived. Truncated reviews (21% of all runs,
        # cut off at the Strengths/Weaknesses boundary) therefore scored
        # +0.83 too high and reached live gates and published anchor
        # sets. Stage 4 now rejects incomplete reviews; this is the
        # backstop for any other caller.
        if not review.strengths or not review.weaknesses:
            raise ValueError(
                "cannot score a review missing its "
                f"{'strengths' if not review.strengths else 'weaknesses'} "
                "— the scoring prompt is built from those lists alone, so "
                "the result would be a score computed from half a review"
            )

        # Build scoring prompt with review context
        dimensions_desc = "\n".join(
            f"{i + 1}. **{name}**: {desc}" for i, (name, desc) in enumerate(DIMENSIONS)
        )

        strengths_text = "\n".join(f"- {s}" for s in review.strengths[:5])
        weaknesses_text = "\n".join(f"- {w}" for w in review.weaknesses[:5])

        prompt = f"""Score this paper on 8 dimensions (1-10 integer scale).

## Paper Information
**Title**: {metadata.title}
**Venue**: {venue.venue}
**Abstract**: {metadata.abstract[:500]}

## Review Strengths
{strengths_text}

## Review Weaknesses
{weaknesses_text}

## Dimensions to Score
{dimensions_desc}

## Instructions
- Score each dimension 1-10 (integer only)
- Provide a 1-2 sentence justification for each score
- Be calibrated: 5 = average, 7 = good, 9 = excellent
- Consider venue-specific expectations

Return a JSON object:
{{
  "dimensions": [
    {{"name": "Relevance", "score": 7, "justification": "..."}},
    ...
  ]
}}"""

        try:
            result = self.llm_client.generate_json(
                prompt=prompt,
                system_prompt=(
                    f"You are an expert reviewer for {venue.venue}. "
                    "Score the paper fairly and calibrate against typical submissions."
                ),
                max_tokens=2048,
                temperature=0.2,
            )

            scores = []
            for entry in result.get("dimensions", []):
                score_val = int(entry.get("score", 5))
                score_val = max(1, min(10, score_val))  # Clamp to 1-10
                scores.append(
                    DimensionalScore(
                        name=entry.get("name", "Unknown"),
                        score=score_val,
                        justification=entry.get("justification", ""),
                    )
                )

        except Exception as e:
            logger.error("Dimensional scoring failed: %s", e)
            code = getattr(e, "code", None)
            raise ScoringFailedError(
                f"the scoring model's answer could not be used: {e}",
                code=code if isinstance(code, str) else None,
            ) from e

        # An answer with no dimension scores at all would otherwise be
        # filled in below with a 5 for every dimension -- the same
        # fabricated result as a failed call.
        if not scores:
            raise ScoringFailedError("the scoring model returned no dimension scores")

        # Validate all 8 dimensions are present
        scores = self._ensure_all_dimensions(scores)
        logger.info("Dimensional scores: %s", {s.name: s.score for s in scores})
        return scores

    def _ensure_all_dimensions(self, scores: list[DimensionalScore]) -> list[DimensionalScore]:
        """Ensure all 8 dimensions are present, filling missing ones."""
        scored_names = {s.name for s in scores}
        for name, desc in DIMENSIONS:
            if name not in scored_names:
                logger.warning("Missing dimension score: %s, using default", name)
                scores.append(
                    DimensionalScore(name=name, score=5, justification="Score not generated")
                )
        return scores
