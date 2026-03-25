"""Metadata extraction from converted paper Markdown.

Extracts title, abstract, keywords, section structure, and page count
using a combination of regex patterns and LLM-based extraction.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from lsar.models import PaperMetadata
from lsar.utils.llm_client import LLMClient
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage1.metadata_extractor")


class MetadataExtractor:
    """Extracts structured metadata from paper Markdown."""

    def __init__(self, llm_client: LLMClient):
        """Initialize with an LLM client for semantic extraction.

        Args:
            llm_client: LLM client for title/abstract/keyword extraction.
        """
        self.llm_client = llm_client

    def extract(self, markdown_text: str, pdf_path: Path) -> PaperMetadata:
        """Extract metadata from converted paper Markdown.

        Uses a hybrid approach:
        1. Regex for section structure (fast, reliable)
        2. LLM for title/abstract/keywords (handles varied formats)
        3. PyMuPDF for page count (authoritative)

        Args:
            markdown_text: Converted paper in Markdown format.
            pdf_path: Path to the original PDF for page count.

        Returns:
            Populated PaperMetadata dataclass.
        """
        logger.info("Extracting metadata from %s", pdf_path.name)

        # Step 1: Regex-based section extraction
        sections = self._extract_sections(markdown_text)
        logger.debug("Found %d sections: %s", len(sections), sections[:5])

        # Step 2: Try regex extraction first, fall back to LLM
        title = self._extract_title_regex(markdown_text)
        abstract = self._extract_abstract_regex(markdown_text)
        keywords = self._extract_keywords_regex(markdown_text)

        # If regex fails for title, abstract, or sections, use LLM
        if not title or not abstract or not sections:
            logger.info("Regex extraction incomplete, using LLM for metadata")
            llm_metadata = self._extract_with_llm(markdown_text[:5000])
            if not title:
                title = llm_metadata.get("title", "Untitled")
            if not abstract:
                abstract = llm_metadata.get("abstract", "")
            if not keywords:
                keywords = llm_metadata.get("keywords", [])
            if not sections:
                sections = llm_metadata.get("sections", [])

        # Step 3: Page count from PyMuPDF
        page_count = self._get_page_count(pdf_path)

        metadata = PaperMetadata(
            title=title,
            abstract=abstract,
            keywords=keywords,
            sections=sections,
            page_count=page_count,
            raw_text_length=len(markdown_text),
        )

        logger.info(
            "Metadata extracted: title='%s', %d sections, %d pages",
            title[:60],
            len(sections),
            page_count,
        )
        return metadata

    def _extract_sections(self, markdown_text: str) -> list[str]:
        """Extract section headings from Markdown or plain text.

        Handles both markdown-formatted headings (# Heading) and plain-text
        patterns common in academic PDFs (numbered, all-caps, or title-case
        headings on their own line).

        Args:
            markdown_text: Paper in Markdown format.

        Returns:
            List of section heading strings.
        """
        # Markdown headings
        md_headings = re.findall(r"^#{1,3}\s+(.+)$", markdown_text, re.MULTILINE)
        if md_headings:
            return [h.strip() for h in md_headings]

        # Plain-text fallback: numbered sections (e.g. "1 Introduction", "2.1 Method")
        numbered = re.findall(
            r"^\s*(\d+(?:\.\d+)*[.\s]+[A-Z][A-Za-z ]{2,60})\s*$",
            markdown_text,
            re.MULTILINE,
        )
        if numbered:
            return [h.strip() for h in numbered]

        # Plain-text fallback: ALL-CAPS section headers on their own line
        allcaps = re.findall(
            r"^\s*([A-Z][A-Z\s]{3,50}[A-Z])\s*$",
            markdown_text,
            re.MULTILINE,
        )
        return [h.strip() for h in allcaps]

    def _extract_title_regex(self, markdown_text: str) -> Optional[str]:
        """Try to extract the title using regex patterns.

        Looks for the first H1 heading or the first bold/large text.
        """
        # Look for H1 heading
        h1_match = re.search(r"^#\s+(.+)$", markdown_text, re.MULTILINE)
        if h1_match:
            return h1_match.group(1).strip()

        # Look for the first bold text that looks like a title (before abstract)
        bold_match = re.search(r"^\*\*(.{10,200})\*\*", markdown_text, re.MULTILINE)
        if bold_match:
            return bold_match.group(1).strip()

        return None

    def _extract_abstract_regex(self, markdown_text: str) -> Optional[str]:
        """Try to extract the abstract using regex patterns."""
        # Look for "Abstract" heading followed by text
        abstract_match = re.search(
            r"(?:^#{1,3}\s*Abstract\s*$|^(?:\*\*)?Abstract(?:\*\*)?[:\.]?\s*$)\s*\n([\s\S]*?)(?=\n#{1,3}\s|\n\*\*\d|\nKeywords?[:\s]|\n1[\.\s])",
            markdown_text,
            re.MULTILINE | re.IGNORECASE,
        )
        if abstract_match:
            abstract = abstract_match.group(1).strip()
            # Clean up and limit length
            abstract = re.sub(r"\s+", " ", abstract)
            if len(abstract) > 100:  # reasonable abstract length
                return abstract

        return None

    def _extract_keywords_regex(self, markdown_text: str) -> list[str]:
        """Try to extract keywords using regex patterns."""
        kw_match = re.search(
            r"(?:\*\*)?(?:Keywords?|Key\s*words?|Index\s*Terms?)(?:\*\*)?[:\s]+(.+?)(?:\n\n|\n#{1,3})",
            markdown_text,
            re.IGNORECASE | re.DOTALL,
        )
        if kw_match:
            kw_text = kw_match.group(1).strip()
            # Split on common delimiters
            keywords = re.split(r"[;,·•]\s*", kw_text)
            return [kw.strip() for kw in keywords if kw.strip() and len(kw.strip()) < 100]
        return []

    def _extract_with_llm(self, text_prefix: str) -> dict:
        """Use LLM to extract title, abstract, and keywords.

        Args:
            text_prefix: First ~5000 characters of the paper.

        Returns:
            Dict with 'title', 'abstract', 'keywords' keys.
        """
        prompt = f"""Extract the following metadata from this academic paper text.
Return a JSON object with these keys:
- "title": the paper's title (string)
- "abstract": the paper's abstract (string, full text)
- "keywords": list of keywords (list of strings, empty list if none found)
- "sections": list of section headings found in the paper (list of strings, e.g. ["Introduction", "Related Work", "Methodology", "Results", "Conclusion"])

Paper text (first 5000 characters):
---
{text_prefix}
---

Return ONLY the JSON object."""

        try:
            result = self.llm_client.generate_json(
                prompt=prompt,
                system_prompt=(
                    "You are a metadata extraction assistant. Extract paper metadata accurately."
                ),
                max_tokens=1024,
                temperature=0.1,
            )
            return {
                "title": result.get("title", ""),
                "abstract": result.get("abstract", ""),
                "keywords": result.get("keywords", []),
                "sections": result.get("sections", []),
            }
        except Exception as e:
            logger.error("LLM metadata extraction failed: %s", e)
            return {"title": "", "abstract": "", "keywords": [], "sections": []}

    def _get_page_count(self, pdf_path: Path) -> int:
        """Get page count from the PDF file."""
        try:
            from lsar.stage1_ingestion.pdf_converter import get_page_count

            return get_page_count(pdf_path)
        except Exception as e:
            logger.warning("Could not get page count: %s", e)
            return 0


def ingestion_integrity_check(markdown_text: str, page_count: int) -> list[str]:
    """Check for truncated or suspiciously short sections in converted Markdown.

    Splits the document by section headings and flags sections that appear
    truncated (end mid-sentence) or are unusually short for a full paper.

    Args:
        markdown_text: Converted paper in Markdown format.
        page_count: Number of pages in the PDF.

    Returns:
        List of warning strings describing potential issues.
    """
    warnings: list[str] = []

    # Split by section headings (## or #)
    section_pattern = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
    matches = list(section_pattern.finditer(markdown_text))

    if not matches:
        return warnings

    # Valid sentence-ending characters
    valid_endings = {".", "!", "?", ":", ")", "]", "|"}

    for i, match in enumerate(matches):
        heading_level = len(match.group(1))
        section_name = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown_text)
        section_text = markdown_text[start:end].strip()

        # Skip H1 title section (contains abstract/keywords metadata)
        if heading_level == 1:
            continue
        # Skip References section and empty sections
        if re.match(r"(?:References|Bibliography|Acknowledgm?ents?)", section_name, re.IGNORECASE):
            continue
        if not section_text:
            continue

        # Check for mid-sentence truncation
        last_char = section_text.rstrip()[-1] if section_text.rstrip() else ""
        if last_char and last_char not in valid_endings:
            warnings.append(
                f"Section '{section_name}' appears truncated (ends mid-sentence)"
            )

        # Check for unusually short sections in longer papers
        word_count = len(section_text.split())
        if page_count >= 8 and word_count < 50:
            # Skip very short headings that are likely sub-section markers
            if not re.match(r"^(?:Paper Information|LSAR)", section_name):
                warnings.append(
                    f"Section '{section_name}' is unusually short ({word_count} words)"
                )

    if warnings:
        logger.info("Ingestion integrity check found %d warnings", len(warnings))
    return warnings
