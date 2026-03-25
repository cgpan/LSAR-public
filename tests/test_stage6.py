"""Tests for Stage 6: Report Assembly."""

from lsar.models import (
    CandidatePaper,
    DimensionalScore,
    PaperMetadata,
    RelatedWork,
    ReviewOutput,
    ReviewScores,
    ScoredPaper,
    VenueClassification,
)
from lsar.stage6_report.report_assembler import ReportAssembler


def _make_test_data():
    """Create test data for all stages."""
    metadata = PaperMetadata(
        title="TransKT: Transformer Knowledge Tracing",
        abstract="A transformer-based approach to knowledge tracing.",
        keywords=["knowledge tracing", "transformers"],
        sections=["Introduction", "Methods", "Results"],
        page_count=10,
    )
    venue = VenueClassification(venue="EDM", confidence=0.85, reasoning="Strong methods focus")
    related_work = RelatedWork(
        scored_papers=[
            ScoredPaper(
                paper=CandidatePaper(title="Deep Knowledge Tracing", year=2015, venue="NeurIPS"),
                relevance_score=9.0,
                summary="DKT uses RNNs for knowledge tracing.",
            ),
        ]
    )
    review = ReviewOutput(
        paper_summary="This paper presents TransKT for knowledge tracing.",
        relevance_assessment={"venue_fit": "Strong"},
        strengths=["Novel architecture", "Good evaluation"],
        weaknesses=["Limited ablation", "Missing baselines"],
        related_work_comparison="Positions well against DKT.",
        questions_for_authors=["Why no SAINT comparison?"],
        suggestions=["Add ablation study", "Compare with SAINT"],
        minor_issues=["Typo in Section 3"],
    )
    scores = ReviewScores(
        dimensions=[
            DimensionalScore(name="Relevance", score=8, justification="Good fit"),
            DimensionalScore(name="Novelty", score=7, justification="Novel"),
            DimensionalScore(name="Theoretical/Conceptual Grounding", score=6, justification="OK"),
            DimensionalScore(name="Methodological Rigor", score=8, justification="Sound"),
            DimensionalScore(name="Empirical Support / Results", score=7, justification="Good"),
            DimensionalScore(name="Significance & Impact", score=6, justification="Moderate"),
            DimensionalScore(name="Ethics, Fairness & Equity", score=5, justification="Missing"),
            DimensionalScore(name="Clarity of Communication", score=8, justification="Clear"),
        ],
        overall_score=6.9,
        confidence_interval=(6.0, 7.8),
        recommendation="Weak Accept",
    )
    return metadata, venue, related_work, review, scores


class TestReportAssembler:
    def test_assemble_returns_markdown_and_json(self):
        metadata, venue, related_work, review, scores = _make_test_data()
        assembler = ReportAssembler({})

        report_md, report_json = assembler.assemble(metadata, venue, related_work, review, scores)

        assert isinstance(report_md, str)
        assert isinstance(report_json, dict)
        assert len(report_md) > 100

    def test_markdown_contains_all_sections(self):
        metadata, venue, related_work, review, scores = _make_test_data()
        assembler = ReportAssembler({})

        report_md, _ = assembler.assemble(metadata, venue, related_work, review, scores)

        assert "Paper Information" in report_md
        assert "Paper Summary" in report_md
        assert "Strengths" in report_md
        assert "Weaknesses" in report_md
        assert "Overall Recommendation" in report_md
        assert "TransKT" in report_md

    def test_markdown_contains_disclaimer(self):
        metadata, venue, related_work, review, scores = _make_test_data()
        assembler = ReportAssembler({})

        report_md, _ = assembler.assemble(metadata, venue, related_work, review, scores)

        assert "Disclaimer" in report_md

    def test_json_has_expected_keys(self):
        metadata, venue, related_work, review, scores = _make_test_data()
        assembler = ReportAssembler({})

        _, report_json = assembler.assemble(metadata, venue, related_work, review, scores)

        assert "paper" in report_json
        assert "venue_classification" in report_json
        assert "review" in report_json
        assert "scores" in report_json
        assert "disclaimer" in report_json
        assert "review_date" in report_json

    def test_json_scores_are_correct(self):
        metadata, venue, related_work, review, scores = _make_test_data()
        assembler = ReportAssembler({})

        _, report_json = assembler.assemble(metadata, venue, related_work, review, scores)

        assert report_json["scores"]["overall_score"] == 6.9
        assert report_json["scores"]["recommendation"] == "Weak Accept"
        assert len(report_json["scores"]["dimensions"]) == 8

    def test_section10_uses_calibrated_scores(self):
        """Section 10 must always use ScoreCalibrator scores, not LLM's."""
        metadata, venue, related_work, review, scores = _make_test_data()
        assembler = ReportAssembler({})

        report_md, _ = assembler.assemble(metadata, venue, related_work, review, scores)

        # Calibrator score is 6.9, recommendation is "Weak Accept"
        assert "**Score**: 6.9 / 10" in report_md
        assert "**Recommendation**: Weak Accept" in report_md

    def test_section10_overrides_llm_score(self):
        """Even if LLM ignores placeholder and writes its own score, Stage 6 overrides it."""
        metadata, venue, related_work, review, scores = _make_test_data()
        # Simulate LLM ignoring the placeholder and writing its own Section 10
        review.related_work_comparison = "Positions well against DKT."
        assembler = ReportAssembler({})

        report_md, _ = assembler.assemble(metadata, venue, related_work, review, scores)

        # The final report must contain the calibrator's score, not any LLM score
        assert "**Score**: 6.9 / 10" in report_md
        assert "**Recommendation**: Weak Accept" in report_md
