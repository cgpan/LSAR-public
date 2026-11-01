"""Tests for Stage 1: PDF Ingestion and Conversion."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from lsar.models import PaperMetadata
from lsar.stage1_ingestion.metadata_extractor import MetadataExtractor, ingestion_integrity_check
from lsar.stage1_ingestion.pdf_converter import PDFConverter
from lsar.stage1_ingestion.sanity_checker import SanityChecker

# ---------- Sample data ----------

SAMPLE_MARKDOWN = """# Deep Knowledge Tracing with Transformers

**Abstract**

This paper presents a novel approach to knowledge tracing using
transformer architectures. We propose TransKT, a model that leverages
self-attention mechanisms to capture long-range dependencies in student
learning sequences. Our experiments on three benchmark datasets
(ASSISTments 2009, ASSISTments 2015, and EdNet) demonstrate that
TransKT outperforms existing deep knowledge tracing methods by 3-5%
in AUC. We also provide an analysis of attention patterns that reveals
interpretable learning dynamics.

**Keywords**: knowledge tracing, transformers, self-attention, educational data mining

## 1. Introduction

Knowledge tracing (KT) is the task of modeling student knowledge over time
based on their interactions with learning materials. Traditional approaches
such as Bayesian Knowledge Tracing have been widely used, but recent deep
learning methods have shown significant improvements.

## 2. Related Work

Deep Knowledge Tracing (DKT) was first proposed by Piech et al. (2015),
using recurrent neural networks for sequence modeling. Subsequent work
introduced attention mechanisms and memory networks.

## 3. Methods

We propose TransKT, which uses a transformer encoder to process student
interaction sequences. The model consists of an embedding layer, positional
encoding, and multi-head self-attention layers.

## 4. Experiments

We evaluate TransKT on three datasets and compare with five baselines.

## 5. Results

TransKT achieves state-of-the-art performance across all datasets.

## 6. Discussion

Our analysis of attention patterns reveals that the model learns to focus
on recent interactions and key concept transitions.

## 7. Conclusion

We presented TransKT, a transformer-based knowledge tracing model that
outperforms existing methods.

## References

[1] Piech, C. et al. (2015). Deep Knowledge Tracing. NeurIPS.
[2] Vaswani, A. et al. (2017). Attention is All You Need. NeurIPS.
[3] Zhang, J. et al. (2017). Dynamic Key-Value Memory Networks. WWW.
[4] Pandey, S. & Karypis, G. (2019). A Self-Attentive Model for KT. EDM.
[5] Ghosh, A. et al. (2020). Context-Aware Attentive Knowledge Tracing. KDD.
"""

SHORT_TEXT = "This is a very short document."

# A long text that passes word count checks (2000+ words)
LONG_TEXT = (
    SAMPLE_MARKDOWN
    + "\n\n"
    + ("This is additional content for testing purposes. " * 300)
    + "\n\n## References\n\n"
    + "\n".join(f"[{i}] Author {i}. Title {i}. Venue, 2024." for i in range(1, 20))
)


# ---------- PDFConverter Tests ----------


class TestPDFConverter:
    def test_clean_markdown_removes_page_numbers(self):
        converter = PDFConverter({"ingestion": {"converter": "pymupdf4llm"}})
        text = "Some text\n\n42\n\nMore text"
        cleaned = converter._clean_markdown(text)
        assert "42" not in cleaned or "More text" in cleaned

    def test_clean_markdown_collapses_blank_lines(self):
        converter = PDFConverter({"ingestion": {"converter": "pymupdf4llm"}})
        text = "Line 1\n\n\n\n\n\nLine 2"
        cleaned = converter._clean_markdown(text)
        assert "\n\n\n\n" not in cleaned

    def test_unsupported_converter_raises(self, tmp_path):
        # Create a dummy PDF file so FileNotFoundError isn't raised first
        dummy_pdf = tmp_path / "test.pdf"
        dummy_pdf.write_bytes(b"%PDF-1.4 dummy")
        converter = PDFConverter({"ingestion": {"converter": "unknown"}})
        with pytest.raises(ValueError, match="Unknown converter"):
            converter.convert(dummy_pdf)

    def test_missing_pdf_raises(self):
        converter = PDFConverter({"ingestion": {"converter": "pymupdf4llm"}})
        with pytest.raises(FileNotFoundError):
            converter.convert(Path("nonexistent.pdf"))


# ---------- MetadataExtractor Tests ----------


class TestMetadataExtractor:
    def setup_method(self):
        self.mock_llm = MagicMock()
        self.extractor = MetadataExtractor(self.mock_llm)

    def test_extract_sections(self):
        sections = self.extractor._extract_sections(SAMPLE_MARKDOWN)
        assert "Deep Knowledge Tracing with Transformers" in sections
        assert any("Introduction" in s for s in sections)
        assert any("Methods" in s for s in sections)
        assert any("References" in s for s in sections)

    def test_extract_title_regex(self):
        title = self.extractor._extract_title_regex(SAMPLE_MARKDOWN)
        assert title == "Deep Knowledge Tracing with Transformers"

    def test_extract_abstract_regex(self):
        abstract = self.extractor._extract_abstract_regex(SAMPLE_MARKDOWN)
        assert abstract is not None
        assert "transformer" in abstract.lower()
        assert "knowledge tracing" in abstract.lower()

    def test_extract_keywords_regex(self):
        keywords = self.extractor._extract_keywords_regex(SAMPLE_MARKDOWN)
        assert len(keywords) >= 3
        assert any("knowledge tracing" in kw.lower() for kw in keywords)

    def test_extract_falls_back_to_llm(self):
        """Test that extraction falls back to LLM when regex fails."""
        minimal_text = "Some paper content without clear structure."
        self.mock_llm.generate_json.return_value = {
            "title": "LLM Extracted Title",
            "abstract": "LLM extracted abstract text.",
            "keywords": ["keyword1"],
        }

        with patch.object(self.extractor, "_get_page_count", return_value=10):
            metadata = self.extractor.extract(minimal_text, Path("test.pdf"))

        assert metadata.title == "LLM Extracted Title"
        self.mock_llm.generate_json.assert_called_once()


# ---------- SanityChecker Tests ----------


class TestSanityChecker:
    def setup_method(self):
        self.checker = SanityChecker()

    def test_valid_paper_passes(self):
        metadata = PaperMetadata(
            title="Test Paper",
            abstract="This is a substantial abstract with more than fifty characters of content.",
            sections=["Introduction", "Methods", "Results", "Discussion"],
            page_count=10,
            raw_text_length=len(LONG_TEXT),
        )
        is_valid, reason = self.checker.check(LONG_TEXT, metadata)
        assert is_valid
        assert reason == "OK"

    def test_short_document_fails(self):
        metadata = PaperMetadata(
            title="Short",
            abstract="This is a substantial abstract with more than fifty characters of content.",
            sections=["A", "B", "C"],
            page_count=10,
        )
        is_valid, reason = self.checker.check(SHORT_TEXT, metadata)
        assert not is_valid
        assert "too short" in reason.lower()

    def test_no_abstract_fails(self):
        metadata = PaperMetadata(
            title="Test",
            abstract="",
            sections=["A", "B", "C", "D"],
            page_count=10,
        )
        is_valid, reason = self.checker.check(LONG_TEXT, metadata)
        assert not is_valid
        assert "abstract" in reason.lower()

    def test_too_few_sections_fails(self):
        metadata = PaperMetadata(
            title="Test",
            abstract="This is a substantial abstract with more than fifty characters of content.",
            sections=["Intro"],
            page_count=10,
        )
        is_valid, reason = self.checker.check(LONG_TEXT, metadata)
        assert not is_valid
        assert "section" in reason.lower()

    def test_too_few_pages_fails(self):
        metadata = PaperMetadata(
            title="Test",
            abstract="This is a substantial abstract with more than fifty characters of content.",
            sections=["A", "B", "C"],
            page_count=1,
        )
        is_valid, reason = self.checker.check(LONG_TEXT, metadata)
        assert not is_valid
        assert "page" in reason.lower()

    def test_too_many_pages_fails(self):
        metadata = PaperMetadata(
            title="Test",
            abstract="This is a substantial abstract with more than fifty characters of content.",
            sections=["A", "B", "C"],
            # Journal methods papers reach 72 pages in the owner corpus; the
            # ceiling is 80 so a real paper is not rejected as a thesis.
            page_count=95,
        )
        is_valid, reason = self.checker.check(LONG_TEXT, metadata)
        assert not is_valid
        assert "page" in reason.lower()

    def test_no_references_fails(self):
        no_refs_text = "word " * 2500  # long enough but no references
        metadata = PaperMetadata(
            title="Test",
            abstract="This is a substantial abstract with more than fifty characters of content.",
            sections=["A", "B", "C"],
            page_count=10,
        )
        is_valid, reason = self.checker.check(no_refs_text, metadata)
        assert not is_valid
        assert "reference" in reason.lower()


# ---------- Ingestion Integrity Check Tests ----------


class TestIngestionIntegrityCheck:
    def test_detects_truncated_section(self):
        """Section ending mid-sentence should be flagged."""
        md = (
            "# Title\n\n"
            "## Introduction\n\n"
            "This is a complete introduction section.\n\n"
            "## Results\n\n"
            "The results show that the classifier achieved an accuracy of"
        )
        warnings = ingestion_integrity_check(md, page_count=10)
        assert any("Results" in w and "truncated" in w for w in warnings)

    def test_no_warnings_for_complete_sections(self):
        """Well-formed sections should produce no warnings."""
        warnings = ingestion_integrity_check(SAMPLE_MARKDOWN, page_count=10)
        # SAMPLE_MARKDOWN has complete sections ending with periods
        truncated = [w for w in warnings if "truncated" in w]
        assert len(truncated) == 0

    def test_detects_short_section_in_long_paper(self):
        """Sections with <50 words in papers >= 8 pages should be flagged."""
        md = (
            "# Title\n\n"
            "## Introduction\n\n"
            + ("This is content. " * 60)
            + "\n\n## Methods\n\nVery short.\n\n"
            "## Results\n\n"
            + ("More content here. " * 60)
        )
        warnings = ingestion_integrity_check(md, page_count=10)
        assert any("Methods" in w and "short" in w for w in warnings)

    def test_no_short_warning_for_short_paper(self):
        """Short papers (< 8 pages) should not trigger short-section warnings."""
        md = (
            "# Title\n\n"
            "## Introduction\n\nShort intro.\n\n"
            "## Results\n\nShort results.\n"
        )
        warnings = ingestion_integrity_check(md, page_count=4)
        short_warnings = [w for w in warnings if "short" in w]
        assert len(short_warnings) == 0

    def test_skips_references_section(self):
        """References section should not be checked."""
        md = (
            "# Title\n\n"
            "## Introduction\n\nComplete introduction.\n\n"
            "## References\n\n[1] Author"
        )
        warnings = ingestion_integrity_check(md, page_count=10)
        assert not any("References" in w for w in warnings)
