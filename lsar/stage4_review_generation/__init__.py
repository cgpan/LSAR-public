"""Stage 4: Venue-Specific Review Generation.

Constructs venue-specific review prompts and generates structured
reviews using LLM, following the LSAR review template.
"""

from __future__ import annotations

from pathlib import Path

from lsar.models import (
    PaperMetadata,
    RelatedWork,
    ReviewOutput,
    VenueClassification,
)
from lsar.stage4_review_generation.prompt_builder import PromptBuilder
from lsar.stage4_review_generation.reviewer import Reviewer
from lsar.utils.file_io import write_json, write_markdown
from lsar.utils.llm_client import LLMClient
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage4")


def run_stage4(
    markdown_text: str,
    metadata: PaperMetadata,
    venue: VenueClassification,
    related_work: RelatedWork,
    output_dir: Path,
    config: dict,
    llm_client: LLMClient,
) -> tuple[ReviewOutput, str]:
    """Run Stage 4: Review Generation.

    Args:
        markdown_text: Full paper in Markdown.
        metadata: Paper metadata from Stage 1.
        venue: Venue classification from Stage 2.
        related_work: Related work from Stage 3.
        output_dir: Directory to save intermediate outputs.
        config: Configuration dictionary.
        llm_client: LLM client.

    Returns:
        Tuple of (ReviewOutput, raw_markdown).
    """
    logger.info("Stage 4: Generating review for venue %s", venue.venue)

    # Build the prompt
    builder = PromptBuilder(config)
    prompt = builder.build_review_prompt(markdown_text, metadata, venue, related_work)
    system_prompt = builder.build_system_prompt(venue.venue)

    # Generate the review
    reviewer = Reviewer(llm_client, config)
    review_output, review_markdown = reviewer.generate_review(prompt, system_prompt)

    # Save outputs
    write_markdown(output_dir / "review.md", review_markdown)
    from lsar.utils.model_record import record_answer_model

    # Phase 1f logging-only: record which model wrote the review (see
    # lsar/utils/model_record.py). Nothing else in this artifact changes.
    write_json(
        output_dir / "review.json",
        record_answer_model(review_output.to_dict(), llm_client),
    )

    logger.info("Stage 4 complete: review generated (%d chars)", len(review_markdown))
    return review_output, review_markdown
