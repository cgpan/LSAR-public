"""Tests for Stage 2: Venue Classification."""

from unittest.mock import MagicMock

from lsar.models import PaperMetadata
from lsar.stage2_venue_classifier.classifier import VenueClassifier


class TestVenueClassifier:
    def setup_method(self):
        self.mock_llm = MagicMock()
        self.config = {
            "venues": [
                {"name": "AIED", "criteria_file": "venue_criteria/aied_2026.yaml"},
                {"name": "EDM", "criteria_file": "venue_criteria/edm_2026.yaml"},
                {"name": "L@S", "criteria_file": "venue_criteria/las_2026.yaml"},
                {"name": "LAK", "criteria_file": "venue_criteria/lak_2026.yaml"},
            ]
        }

    def test_llm_classification_edm(self):
        """Test that LLM classification returns a valid venue."""
        self.mock_llm.generate_json.return_value = {
            "venue": "EDM",
            "confidence": 0.85,
            "reasoning": "The paper focuses on knowledge tracing with deep learning methods.",
            "track": None,
        }

        classifier = VenueClassifier(self.config, self.mock_llm)
        metadata = PaperMetadata(
            title="Deep Knowledge Tracing with Transformers",
            abstract="We propose a transformer-based knowledge tracing model.",
            keywords=["knowledge tracing", "deep learning", "educational data mining"],
            sections=["Introduction", "Methods", "Results"],
            page_count=10,
        )

        result = classifier.classify("paper text...", metadata)

        assert result.venue == "EDM"
        assert result.confidence > 0.5
        assert isinstance(result.reasoning, str)

    def test_llm_classification_aied_with_track(self):
        """Test AIED classification includes track."""
        self.mock_llm.generate_json.return_value = {
            "venue": "AIED",
            "confidence": 0.9,
            "reasoning": "Technical AIED paper about intelligent tutoring systems.",
            "track": "Track 1 — Technical Aspects of AIED",
        }

        classifier = VenueClassifier(self.config, self.mock_llm)
        metadata = PaperMetadata(
            title="An ITS Architecture for Adaptive Learning",
            abstract="We present a novel ITS architecture using reinforcement learning.",
            keywords=["intelligent tutoring systems", "reinforcement learning"],
            sections=["Introduction", "Architecture", "Evaluation"],
            page_count=14,
        )

        result = classifier.classify("paper text...", metadata)

        assert result.venue == "AIED"
        assert result.track is not None
        assert "Track 1" in result.track

    def test_heuristic_classification_scores(self):
        """Test heuristic scoring produces valid scores for all venues."""
        classifier = VenueClassifier(self.config, self.mock_llm)
        metadata = PaperMetadata(
            title="Test Paper",
            abstract="test",
            keywords=[],
            sections=[],
            page_count=10,
        )

        scores = classifier._heuristic_classification("learning analytics paper", metadata)

        assert set(scores.keys()) == {"AIED", "EDM", "L@S", "LAK"}
        assert all(0 <= v <= 1 for v in scores.values())

    def test_low_confidence_flag(self):
        """Test that low confidence is properly flagged."""
        self.mock_llm.generate_json.return_value = {
            "venue": "EDM",
            "confidence": 0.4,
            "reasoning": "Uncertain classification.",
            "track": None,
        }

        classifier = VenueClassifier(self.config, self.mock_llm)
        metadata = PaperMetadata(
            title="Ambiguous Paper",
            abstract="Could fit multiple venues.",
            keywords=[],
            sections=["Introduction"],
            page_count=10,
        )

        result = classifier.classify("paper text...", metadata)
        assert result.confidence < 0.7


class TestRunStage2:
    def test_user_specified_venue_skips_classification(self, tmp_path):
        """Test that specifying a venue bypasses auto-detection."""
        from lsar.stage2_venue_classifier import run_stage2

        mock_llm = MagicMock()
        config = {"venues": []}
        metadata = PaperMetadata(title="Test", abstract="test")

        result = run_stage2("text", metadata, tmp_path, config, mock_llm, user_venue="EDM")

        assert result.venue == "EDM"
        assert result.confidence == 1.0
        mock_llm.generate_json.assert_not_called()

    def test_las_venue_normalization(self, tmp_path):
        """Test that 'LAS' is normalized to 'L@S'."""
        from lsar.stage2_venue_classifier import run_stage2

        mock_llm = MagicMock()
        config = {"venues": []}
        metadata = PaperMetadata(title="Test", abstract="test")

        result = run_stage2("text", metadata, tmp_path, config, mock_llm, user_venue="LAS")

        assert result.venue == "L@S"
