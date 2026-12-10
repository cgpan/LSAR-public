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
from lsar.utils.llm_client import AnthropicClient, LLMClient
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage4")

_RELATED_WORK_MARKERS = (
    "\n\n### Related Work Context",
    "\n\n## Related Work Context",
)


def split_review_prompt(prompt: str) -> list[str]:
    """Split a Stage 4 review prompt into [shared_paper_prefix, related_work_tail].

    Picks whichever trailing Related Work Context marker occurs furthest right
    so an internal heading inside paper_text cannot split mid-paper (even on
    PromptBuilder._build_fallback_prompt). Preserves ``"".join(blocks) == prompt``
    unconditionally and never returns empty or whitespace-only blocks when split.
    """
    best_idx = -1
    for marker in _RELATED_WORK_MARKERS:
        idx = prompt.rfind(marker)
        if idx > best_idx:
            best_idx = idx
    if best_idx > 0:
        before = prompt[:best_idx]
        tail = prompt[best_idx:]
        if before.strip() and tail.strip():
            return [before, tail]
    return [prompt]


class _Stage4CachingClient:
    """Thin Stage 4 adapter that passes split prompt_blocks to AnthropicClient.

    Keeps prompt_builder.py and reviewer.py byte-identical while marking the
    repeated paper-text prefix block with Anthropic cache_control (Phase 1j T6).
    """

    def __init__(self, client: AnthropicClient) -> None:
        self._client = client

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ) -> str:
        return self._client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            prompt_blocks=split_review_prompt(prompt),
        )

    def generate_json(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ) -> dict:
        return self._client.generate_json(
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def __getattr__(self, name: str):
        return getattr(self._client, name)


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

    # Generate the review (Phase 1j T6: pass split prompt blocks on Anthropic
    # so the repeated paper-text prefix block carries cache_control).
    stage4_client: LLMClient = (
        _Stage4CachingClient(llm_client)  # type: ignore[assignment]
        if isinstance(llm_client, AnthropicClient)
        else llm_client
    )
    reviewer = Reviewer(stage4_client, config)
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
