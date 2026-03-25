"""LLM-based review generation.

Calls the LLM to generate a structured review and parses the
output into the ReviewOutput dataclass.
"""

from __future__ import annotations

import re

from lsar.models import ReviewOutput
from lsar.utils.llm_client import LLMClient
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage4.reviewer")


class Reviewer:
    """Generates structured reviews using an LLM."""

    def __init__(self, llm_client: LLMClient, config: dict):
        self.llm_client = llm_client
        self.max_tokens = config.get("llm", {}).get("max_tokens", 4096)
        self.temperature = config.get("llm", {}).get("temperature", 0.3)

    def generate_review(
        self,
        prompt: str,
        system_prompt: str,
    ) -> tuple[ReviewOutput, str]:
        """Generate a structured review.

        Args:
            prompt: Complete review prompt from PromptBuilder.
            system_prompt: System-level instructions.

        Returns:
            Tuple of (parsed ReviewOutput, raw markdown string).
        """
        logger.info(
            "Generating review (max_tokens=%d, temp=%.1f)", self.max_tokens, self.temperature
        )

        review_markdown = self.llm_client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )

        logger.info("Review generated: %d chars", len(review_markdown))

        # Parse into structured output
        review_output = self._parse_review(review_markdown)

        return review_output, review_markdown

    def _parse_review(self, markdown: str) -> ReviewOutput:
        """Parse structured markdown review into ReviewOutput.

        Args:
            markdown: Raw review in Markdown format.

        Returns:
            Populated ReviewOutput dataclass.
        """
        return ReviewOutput(
            paper_summary=self._extract_section(markdown, "Paper Summary", "1"),
            relevance_assessment=self._extract_relevance(markdown),
            strengths=self._extract_bullet_list(markdown, "Strengths", "3"),
            weaknesses=self._extract_bullet_list(markdown, "Weaknesses", "4"),
            related_work_comparison=self._extract_section(
                markdown, "Comparison with Related Work", "6"
            ),
            questions_for_authors=self._extract_bullet_list(markdown, "Questions for Authors", "7"),
            suggestions=self._extract_bullet_list(markdown, "Suggestions for Improvement", "8"),
            minor_issues=self._extract_bullet_list(markdown, "Minor Issues", "9"),
            raw_markdown=markdown,
        )

    def _extract_section(self, markdown: str, section_name: str, section_num: str) -> str:
        """Extract text content of a numbered section.

        Looks for '## N. Section Name' or '## Section Name' patterns.
        """
        # Try "## N. Section Name" pattern
        pattern = rf"##\s*{section_num}[\.\s]+{re.escape(section_name)}.*?\n([\s\S]*?)(?=\n##\s|\Z)"
        match = re.search(pattern, markdown, re.IGNORECASE)
        if match:
            return match.group(1).strip()

        # Try just "## Section Name"
        pattern = rf"##\s*{re.escape(section_name)}.*?\n([\s\S]*?)(?=\n##\s|\Z)"
        match = re.search(pattern, markdown, re.IGNORECASE)
        if match:
            return match.group(1).strip()

        return ""

    def _extract_bullet_list(self, markdown: str, section_name: str, section_num: str) -> list[str]:
        """Extract bullet points from a section."""
        section_text = self._extract_section(markdown, section_name, section_num)
        if not section_text:
            return []

        # Extract lines starting with -, *, or numbered bullets
        bullets = re.findall(
            r"^[\s]*[-*•]\s+(.+?)$|^[\s]*\d+[\.\)]\s+(.+?)$",
            section_text,
            re.MULTILINE,
        )

        items = []
        for groups in bullets:
            text = groups[0] or groups[1]
            if text.strip():
                items.append(text.strip())

        return items if items else [section_text.strip()]

    def _extract_relevance(self, markdown: str) -> dict:
        """Extract relevance assessment as a dict."""
        section_text = self._extract_section(markdown, "Relevance Assessment", "2")
        result = {}

        for line in section_text.split("\n"):
            if "venue fit" in line.lower():
                result["venue_fit"] = line.split(":", 1)[-1].strip() if ":" in line else line
            elif "track" in line.lower() or "topic" in line.lower():
                result["track_fit"] = line.split(":", 1)[-1].strip() if ":" in line else line
            elif "scope" in line.lower():
                result["scope_concerns"] = line.split(":", 1)[-1].strip() if ":" in line else line

        if not result and section_text:
            result["raw"] = section_text

        return result
