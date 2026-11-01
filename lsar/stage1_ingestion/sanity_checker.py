"""Sanity checker for validating academic papers.

Verifies that a document is a genuine academic paper (not a slide deck,
poster, or non-academic document) using lightweight heuristic checks.
"""

from __future__ import annotations

from lsar.models import PaperMetadata
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage1.sanity_checker")


class SanityChecker:
    """Validates that a document is an academic paper."""

    # Minimum thresholds
    MIN_WORD_COUNT = 2000
    MIN_SECTIONS = 3
    MIN_PAGES = 3
    # 80, not 60: the owner-supplied journal corpus contains published methods
    # papers of 64 and 72 pages (Psychometrika, MBR), which this check rejected
    # as possible theses. A thesis is 150+; a slide deck is under 10 sections.
    # The ceiling exists to reject non-papers, not long papers.
    MAX_PAGES = 80

    def check(self, markdown_text: str, metadata: PaperMetadata) -> tuple[bool, str]:
        """Run all sanity checks on the document.

        Returns immediately on the first failure with a descriptive reason.

        Args:
            markdown_text: Converted paper in Markdown format.
            metadata: Extracted paper metadata.

        Returns:
            Tuple of (is_valid, reason). If valid, reason is "OK".
        """
        checks = [
            self._check_minimum_length(markdown_text),
            self._check_has_abstract(metadata),
            self._check_has_references(markdown_text),
            self._check_has_sections(metadata),
            self._check_page_count(metadata),
        ]

        for is_valid, reason in checks:
            if not is_valid:
                logger.warning("Sanity check failed: %s", reason)
                return False, reason

        logger.info("All sanity checks passed")
        return True, "OK"

    def _check_minimum_length(self, markdown_text: str) -> tuple[bool, str]:
        """Check that the document has sufficient content."""
        word_count = len(markdown_text.split())
        if word_count < self.MIN_WORD_COUNT:
            return False, (
                f"Document too short ({word_count} words). "
                f"Expected at least {self.MIN_WORD_COUNT} words for an academic paper. "
                "This may be a slide deck, poster, or incomplete document."
            )
        return True, "OK"

    def _check_has_abstract(self, metadata: PaperMetadata) -> tuple[bool, str]:
        """Check that the paper has an abstract."""
        if not metadata.abstract or len(metadata.abstract) < 50:
            return False, (
                "No abstract found or abstract too short. "
                "Academic papers should have an abstract of at least 50 characters."
            )
        return True, "OK"

    def _check_has_references(self, markdown_text: str) -> tuple[bool, str]:
        """Check that the paper has a references section."""
        text_lower = markdown_text.lower()
        has_refs = any(
            marker in text_lower
            for marker in [
                "# references",
                "## references",
                "### references",
                "**references**",  # bold heading (classic/plain-text conversion)
                "bibliography",
            ]
        )
        if not has_refs:
            # Heading on its own line without markdown markup (raw fitz path)
            import re

            has_refs = bool(
                re.search(r"^\s*references\s*$", text_lower, re.MULTILINE)
            )
        if not has_refs:
            # Also check for numbered reference patterns like [1], [2], etc.
            import re

            ref_pattern = re.findall(r"\[\d+\]", markdown_text)
            if len(ref_pattern) < 5:
                return False, (
                    "No references section found. "
                    "Academic papers should include a references/bibliography section."
                )
        return True, "OK"

    def _check_has_sections(self, metadata: PaperMetadata) -> tuple[bool, str]:
        """Check that the paper has multiple sections."""
        if len(metadata.sections) < self.MIN_SECTIONS:
            return False, (
                f"Only {len(metadata.sections)} sections found. "
                f"Expected at least {self.MIN_SECTIONS} sections for an academic paper."
            )
        return True, "OK"

    def _check_page_count(self, metadata: PaperMetadata) -> tuple[bool, str]:
        """Check that the page count is reasonable for a paper."""
        if metadata.page_count == 0:
            # Can't check if page count wasn't extracted
            return True, "OK"

        if metadata.page_count < self.MIN_PAGES:
            return False, (
                f"Document has only {metadata.page_count} pages. "
                f"Expected at least {self.MIN_PAGES} pages for an academic paper."
            )

        if metadata.page_count > self.MAX_PAGES:
            return False, (
                f"Document has {metadata.page_count} pages (max {self.MAX_PAGES}). "
                "This may be a thesis, book chapter, or concatenated document."
            )

        return True, "OK"
