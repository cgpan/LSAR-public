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
    """The scoring model gave no complete set of scores, so this review has none.

    Until v2.1.1 a failed call was answered with a 5 on every dimension. The
    report then showed an overall 5.0 that no model had given, and nothing
    told it apart from a real review.
    """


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

        Raises:
            ScoringFailedError: The call failed, or the answer has no score
                for one or more of the 8 dimensions.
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
                if "score" not in entry:
                    continue  # reported as missing below
                score_val = int(entry["score"])
                score_val = max(1, min(10, score_val))  # Clamp to 1-10
                scores.append(
                    DimensionalScore(
                        name=entry.get("name", "Unknown"),
                        score=score_val,
                        justification=entry.get("justification", ""),
                    )
                )

        except Exception as e:
            raise ScoringFailedError(f"the scoring call failed: {e}") from e

        # A dimension the model did not score stays unscored. It used to be
        # filled in with a 5.
        scored_names = {s.name for s in scores}
        missing = [name for name, _ in DIMENSIONS if name not in scored_names]
        if missing:
            raise ScoringFailedError("the scoring model gave no score for " + ", ".join(missing))

        logger.info("Dimensional scores: %s", {s.name: s.score for s in scores})
        return scores
