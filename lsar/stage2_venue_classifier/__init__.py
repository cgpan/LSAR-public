"""Stage 2: Venue Classification.

Auto-detects the most appropriate venue (AIED, EDM, L@S, LAK)
for a submitted paper based on topic, methods, and formatting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from lsar.models import PaperMetadata, VenueClassification
from lsar.stage2_venue_classifier.classifier import VenueClassifier
from lsar.utils.file_io import write_json
from lsar.utils.llm_client import LLMClient
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage2")


def run_stage2(
    markdown_text: str,
    metadata: PaperMetadata,
    output_dir: Path,
    config: dict,
    llm_client: LLMClient,
    user_venue: Optional[str] = None,
) -> VenueClassification:
    """Run Stage 2: Venue Classification.

    If user_venue is specified (not 'auto'), skips classification
    and returns the specified venue with confidence 1.0.

    Args:
        markdown_text: Full paper in Markdown.
        metadata: Paper metadata from Stage 1.
        output_dir: Directory to save intermediate outputs.
        config: Configuration dictionary.
        llm_client: LLM client.
        user_venue: User-specified venue, or None for auto-detection.

    Returns:
        VenueClassification result.
    """
    if user_venue and user_venue.upper() != "AUTO":
        venue = user_venue.upper()
        if venue == "LAS":
            venue = "L@S"
        result = VenueClassification(
            venue=venue,
            confidence=1.0,
            reasoning=f"User specified venue: {venue}",
        )
        logger.info("Using user-specified venue: %s", venue)
    else:
        classifier = VenueClassifier(config, llm_client)
        result = classifier.classify(markdown_text, metadata)

    # Save output
    write_json(output_dir / "venue_classification.json", result.to_dict())
    return result
