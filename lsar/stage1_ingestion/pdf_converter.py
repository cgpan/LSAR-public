"""PDF to Markdown conversion.

Converts academic paper PDFs to structured Markdown, preserving
section headings, tables, figures (as placeholders), and references.
"""

from __future__ import annotations

import re
from pathlib import Path

from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage1.pdf_converter")


class PDFConverter:
    """Converts PDF files to Markdown using configurable backends."""

    def __init__(self, config: dict):
        """Initialize with ingestion configuration.

        Args:
            config: Full config dict with 'ingestion' section.
        """
        self.converter_type = config.get("ingestion", {}).get("converter", "pymupdf4llm")

    def convert(self, pdf_path: Path) -> str:
        """Convert a PDF file to Markdown.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            Markdown string of the converted document.

        Raises:
            ValueError: If the converter type is unsupported.
            FileNotFoundError: If the PDF file doesn't exist.
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info("Converting PDF to Markdown using %s: %s", self.converter_type, pdf_path.name)

        if self.converter_type == "pymupdf4llm":
            raw_md = self._convert_pymupdf4llm(pdf_path)
        elif self.converter_type == "marker":
            raw_md = self._convert_marker(pdf_path)
        else:
            raise ValueError(f"Unknown converter: {self.converter_type}")

        cleaned = self._clean_markdown(raw_md)
        anonymized = self._strip_for_blind_review(cleaned)
        logger.info("Conversion complete: %d chars", len(anonymized))
        return anonymized

    def _convert_pymupdf4llm(self, pdf_path: Path) -> str:
        """Convert using pymupdf4llm backend.

        Fallback ladder (F-LSAR-ONNX-LAYOUT-CRASH, 2026-07-04): the
        layout-model path (ONNX) crashes on some acmart PDFs with an
        int32/int64 tensor error. Before degrading to raw fitz text
        (which loses headings and breaks the abstract/section regexes),
        retry in pymupdf4llm's classic mode (use_layout(False)) — no
        layout model, headings inferred from font sizes.
        """
        try:
            import pymupdf4llm

            return pymupdf4llm.to_markdown(str(pdf_path))
        except Exception as e:
            logger.warning(
                "pymupdf4llm layout mode failed (%s); retrying classic mode", e
            )
        try:
            import pymupdf4llm

            if hasattr(pymupdf4llm, "use_layout"):
                pymupdf4llm.use_layout(False)
                try:
                    return pymupdf4llm.to_markdown(str(pdf_path))
                finally:
                    try:
                        pymupdf4llm.use_layout(True)
                    except Exception:
                        pass
        except Exception as e:
            logger.warning(
                "pymupdf4llm classic mode failed (%s); falling back to "
                "basic fitz extraction", e
            )
        return self._convert_fitz_fallback(pdf_path)

    def _convert_fitz_fallback(self, pdf_path: Path) -> str:
        """Fallback conversion using raw PyMuPDF (fitz)."""
        import fitz

        doc = fitz.open(str(pdf_path))
        pages: list[str] = []
        for page in doc:
            blocks = page.get_text("blocks", sort=True)
            for b in blocks:
                if b[6] == 0:  # text block (not image)
                    text = b[4].strip()
                    if text:
                        pages.append(text)
        doc.close()
        logger.info("fitz fallback extracted %d text blocks", len(pages))
        return "\n\n".join(pages)

    def _convert_marker(self, pdf_path: Path) -> str:
        """Convert using marker backend (future implementation)."""
        raise NotImplementedError(
            "marker backend not yet implemented. "
            "Install marker-pdf and implement this method, "
            "or use 'pymupdf4llm' in config.yaml."
        )

    def _clean_markdown(self, text: str) -> str:
        """Post-process converted Markdown to fix common artifacts.

        Handles:
        - Repeated page headers/footers
        - Excessive whitespace
        - Page number artifacts
        - Column merging issues in 2-column formats

        Args:
            text: Raw Markdown from converter.

        Returns:
            Cleaned Markdown string.
        """
        # Remove page break markers
        text = re.sub(r"-{3,}\s*\n\s*Page\s+\d+\s*\n\s*-{3,}", "\n", text)

        # Remove standalone page numbers (common artifact)
        text = re.sub(r"\n\s*\d{1,3}\s*\n", "\n", text)

        # Remove repeated horizontal rules (often from page breaks)
        text = re.sub(r"(\n---\n){2,}", "\n---\n", text)

        # Collapse excessive blank lines (more than 2)
        text = re.sub(r"\n{4,}", "\n\n\n", text)

        # Remove common header/footer patterns
        text = re.sub(
            r"\n.*(?:Proceedings of|Published in|Copyright ©|ACM ISBN|DOI:).*\n",
            "\n",
            text,
        )

        # Normalize whitespace around headings
        text = re.sub(r"\n{3,}(#{1,6}\s)", r"\n\n\1", text)

        return text.strip()

    def _strip_for_blind_review(self, text: str) -> str:
        """Remove author, affiliation, and copyright info for blind review.

        Strips:
        - Author block between title and abstract (names, affiliations, emails)
        - Email addresses and ORCID identifiers anywhere in the text
        - Copyright / license notices
        - Acknowledgements section (may reveal identity)

        Args:
            text: Cleaned Markdown after _clean_markdown().

        Returns:
            Anonymized Markdown string.
        """
        # --- Phase 1: Strip the author block between title and abstract ---
        text = self._strip_author_block(text)

        # --- Phase 2: Strip emails throughout ---
        text = re.sub(
            r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
            "[email removed]",
            text,
        )

        # --- Phase 3: Strip ORCID identifiers ---
        text = re.sub(
            r"(?:https?://)?orcid\.org/\d{4}-\d{4}-\d{4}-\d{3}[\dX]",
            "[ORCID removed]",
            text,
        )
        text = re.sub(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", "[ORCID removed]", text)

        # --- Phase 4: Strip copyright and license blocks ---
        # Single-line patterns (no DOTALL — each matches one line only)
        single_line_patterns = [
            r"\n[^\n]*Copyright\s*©?\s*\d{4}[^\n]*\n",
            r"\n[^\n]*Licensed under[^\n]*(?:Creative Commons|CC[- ]BY)[^\n]*\n",
            r"\n[^\n]*All rights reserved\.?\s*\n",
            r"\n[^\n]*ACM ISBN[^\n]*\n",
            r"\n[^\n]*This work is licensed under[^\n]*\n",
        ]
        for pat in single_line_patterns:
            text = re.sub(pat, "\n", text, flags=re.IGNORECASE)

        # Multi-line pattern for permission blocks (spans paragraphs)
        text = re.sub(
            r"\nPermission to make digital or hard copies[\s\S]*?(?=\n\n|\Z)",
            "\n",
            text,
            flags=re.IGNORECASE,
        )

        # ACM Reference Format block (contains author names)
        text = re.sub(
            r"\nACM Reference Format:[\s\S]*?(?=\n\n\d|\n\n[A-Z#]|\Z)",
            "\n",
            text,
            flags=re.IGNORECASE,
        )

        # --- Phase 5: Strip Acknowledgements section (may reveal identity) ---
        text = re.sub(
            r"\n#{1,3}\s*Acknowledgm?ents?\s*\n[\s\S]*?(?=\n#{1,3}\s|\n## |\Z)",
            "\n",
            text,
            flags=re.IGNORECASE,
        )

        # Collapse excessive blank lines introduced by stripping
        text = re.sub(r"\n{4,}", "\n\n\n", text)

        stripped_len = len(text)
        logger.info("Blind review anonymization applied (%d chars)", stripped_len)
        return text.strip()

    def _strip_author_block(self, text: str) -> str:
        """Remove the author/affiliation block between title and abstract.

        Locates the Abstract heading and removes everything between the
        first line (title) and the Abstract that looks like author metadata:
        names, affiliations, emails, institutions.
        """
        # Find "Abstract" heading — common patterns:
        # "Abstract", "## Abstract", "**Abstract**", "ABSTRACT"
        abstract_match = re.search(
            r"^(#{0,3}\s*\**Abstract\**\s*)$",
            text,
            re.IGNORECASE | re.MULTILINE,
        )
        if not abstract_match:
            # Try finding "Abstract" as a standalone word at the start of a paragraph
            abstract_match = re.search(
                r"\n(Abstract[\s.:—\-]*)\n",
                text,
                re.IGNORECASE,
            )

        if not abstract_match:
            # Can't locate abstract — fall back to stripping obvious patterns only
            return self._strip_author_lines_heuristic(text)

        abstract_pos = abstract_match.start()

        # Find the end of the title: typically the first non-empty line(s)
        lines = text[:abstract_pos].split("\n")
        title_end = 0
        found_title = False
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                if found_title:
                    title_end = i
                    break
                continue
            if not found_title:
                found_title = True
                title_end = i + 1

        # Everything between title_end and abstract is likely author block
        pre_lines = lines[:title_end]
        post_text = text[abstract_pos:]

        # Verify the removed block actually looks like author info
        removed_lines = lines[title_end:]
        author_indicators = 0
        for line in removed_lines:
            s = line.strip()
            if not s:
                continue
            # Check for author-like patterns
            if re.search(r"@[\w.]+\.\w+", s):  # email
                author_indicators += 1
            elif re.search(
                r"\b(?:University|Institute|Department|School of|College|Lab|"
                r"Faculty|Center|Centre)\b",
                s,
                re.IGNORECASE,
            ):
                author_indicators += 1
            elif re.search(r"\d{4}-\d{4}-\d{4}", s):  # ORCID
                author_indicators += 1
            elif re.search(r"^\*?\s*(?:Corresponding|Equal contribution)", s, re.IGNORECASE):
                author_indicators += 1
            elif re.search(r"^[\w\-]+\.(?:ai|com|org|edu|io|net)\b", s, re.IGNORECASE):
                author_indicators += 1  # URL/domain
            elif re.search(
                r"^[A-Z][\w\s,]+,\s*[A-Z]{2},?\s*(?:USA|UK|China|Canada|Australia|"
                r"Germany|France|Japan|Korea|India|Brazil|Netherlands|"
                r"Singapore|Switzerland|Sweden|Spain|Italy)\b",
                s,
            ):
                author_indicators += 1  # City, State, Country

        if author_indicators >= 1:
            n_removed = len([l for l in removed_lines if l.strip()])
            logger.info(
                "Stripped author block: %d lines (%d author indicators)",
                n_removed,
                author_indicators,
            )
            return "\n".join(pre_lines) + "\n\n" + post_text
        else:
            # Doesn't look like author info — keep it
            return text

    def _strip_author_lines_heuristic(self, text: str) -> str:
        """Fallback: strip individual lines that look like author metadata."""
        lines = text.split("\n")
        cleaned = []
        for line in lines:
            s = line.strip()
            # Skip lines that are purely emails
            if re.match(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$", s):
                continue
            # Skip lines that are purely affiliations (short lines with institution names)
            if len(s) < 120 and re.match(
                r"^[\d,*†‡§]*\s*(?:Department|School|Faculty|Institute|University|"
                r"College|Center|Centre|Lab)\b",
                s,
                re.IGNORECASE,
            ):
                continue
            cleaned.append(line)
        return "\n".join(cleaned)


def get_page_count(pdf_path: Path) -> int:
    """Get the number of pages in a PDF file.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Number of pages.
    """
    import fitz  # PyMuPDF

    doc = fitz.open(str(pdf_path))
    count = len(doc)
    doc.close()
    return count
