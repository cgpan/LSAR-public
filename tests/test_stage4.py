"""Tests for Stage 4: Review Generation."""

from unittest.mock import MagicMock

from lsar.models import (
    PaperMetadata,
    RelatedWork,
    VenueClassification,
)
from lsar.stage4_review_generation.prompt_builder import PromptBuilder
from lsar.stage4_review_generation.reviewer import Reviewer

SAMPLE_REVIEW_MD = """# LSAR Review Report

## Paper Information
- **Title**: TransKT
- **Target Venue**: EDM (confidence: 0.85)
- **Page Count**: 10 pages
- **Review Date**: 2026-03-20

## 1. Paper Summary
This paper presents TransKT, a transformer-based knowledge tracing model.

## 2. Relevance Assessment
- **Venue fit**: Strong — The paper fits EDM's focus on learner modeling.
- **Track/topic fit**: Knowledge tracing, deep learning methods
- **Scope concerns**: None

## 3. Strengths
- Novel architecture combining transformers with knowledge tracing
- Comprehensive evaluation on three benchmark datasets
- Clear and well-structured paper

## 4. Weaknesses
- Limited ablation study
- No analysis of computational costs
- Missing comparison with recent SAINT model

## 5. Detailed Dimensional Assessment

| Dimension | Score (1-10) | Justification |
|---|---|---|
| Relevance | 8 | Strong fit for EDM |
| Novelty | 7 | Incremental but meaningful |

## 6. Comparison with Related Work
The paper positions itself well against DKT and DKVMN.

## 7. Questions for Authors
1. Why was SAINT not included as a baseline?
2. What is the computational overhead vs DKT?

## 8. Suggestions for Improvement
1. Add ablation study for each transformer component
2. Include computational cost analysis
3. Compare with SAINT (Choi et al., 2020)

## 9. Minor Issues
- Typo in Section 3.2: "attnetion" should be "attention"
- Figure 2 caption is unclear

## 10. Overall Recommendation
[LSAR_SCORE_PLACEHOLDER — Do NOT fill this section. The overall score and recommendation will be computed programmatically from your dimensional scores above. Leave this section exactly as-is.]
"""


class TestPromptBuilder:
    def test_build_review_prompt_contains_paper_content(self):
        builder = PromptBuilder({"llm": {}})
        metadata = PaperMetadata(
            title="TransKT",
            abstract="A transformer KT model.",
            keywords=["knowledge tracing"],
            page_count=10,
        )
        venue = VenueClassification(venue="EDM", confidence=0.85, reasoning="test")
        related_work = RelatedWork()

        prompt = builder.build_review_prompt("# Paper text here", metadata, venue, related_work)

        assert "TransKT" in prompt
        assert "Paper text here" in prompt

    def test_build_system_prompt_includes_venue(self):
        builder = PromptBuilder({})
        system = builder.build_system_prompt("EDM")
        assert "EDM" in system
        assert "calibration" in system.lower()
        assert "anti-bias" in system.lower()

    def test_build_review_prompt_includes_scoring_instructions(self):
        builder = PromptBuilder({"llm": {}})
        metadata = PaperMetadata(
            title="TransKT",
            abstract="A transformer KT model.",
            keywords=["knowledge tracing"],
            page_count=10,
        )
        venue = VenueClassification(venue="EDM", confidence=0.85, reasoning="test")
        related_work = RelatedWork()

        prompt = builder.build_review_prompt("# Paper text here", metadata, venue, related_work)

        assert "CRITICAL INSTRUCTION" in prompt
        assert "SCORING ANCHORS FOR EDM" in prompt
        assert "REVIEW PROCEDURE" in prompt
        assert "LSAR_SCORE_PLACEHOLDER" in prompt

    def test_build_review_prompt_includes_ingestion_warnings(self):
        builder = PromptBuilder({"llm": {}})
        metadata = PaperMetadata(
            title="TransKT",
            abstract="A transformer KT model.",
            keywords=["knowledge tracing"],
            page_count=10,
            ingestion_warnings=["Section 'Results' appears truncated (ends mid-sentence)"],
        )
        venue = VenueClassification(venue="EDM", confidence=0.85, reasoning="test")
        related_work = RelatedWork()

        prompt = builder.build_review_prompt("# Paper text here", metadata, venue, related_work)

        assert "INGESTION QUALITY NOTICE" in prompt
        assert "Section 'Results' appears truncated" in prompt

    def test_truncate_paper_short_text(self):
        builder = PromptBuilder({})
        text = "Short paper text"
        result = builder._truncate_paper(text)
        assert result == text

    def test_truncate_paper_long_text(self):
        builder = PromptBuilder({})
        text = "A" * 100000  # Very long
        result = builder._truncate_paper(text, max_tokens=1000)
        assert len(result) < 100000
        assert "truncated" in result.lower()


class TestReviewer:
    def test_parse_review_extracts_sections(self):
        mock_llm = MagicMock()
        reviewer = Reviewer(mock_llm, {"llm": {"max_tokens": 4096, "temperature": 0.3}})

        output = reviewer._parse_review(SAMPLE_REVIEW_MD)

        assert "TransKT" in output.paper_summary
        assert len(output.strengths) >= 2
        assert len(output.weaknesses) >= 2
        assert len(output.questions_for_authors) >= 1
        assert len(output.suggestions) >= 1
        assert len(output.minor_issues) >= 1

    def test_extract_relevance_assessment(self):
        mock_llm = MagicMock()
        reviewer = Reviewer(mock_llm, {"llm": {"max_tokens": 4096, "temperature": 0.3}})

        relevance = reviewer._extract_relevance(SAMPLE_REVIEW_MD)
        assert isinstance(relevance, dict)
        assert len(relevance) > 0

    def test_generate_review_returns_tuple(self):
        mock_llm = MagicMock()
        mock_llm.generate.return_value = SAMPLE_REVIEW_MD

        reviewer = Reviewer(mock_llm, {"llm": {"max_tokens": 4096, "temperature": 0.3}})
        output, raw_md = reviewer.generate_review("prompt", "system")

        assert isinstance(raw_md, str)
        assert len(raw_md) > 0
        assert output.paper_summary != ""
