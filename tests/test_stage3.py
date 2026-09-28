"""Tests for Stage 3: Related Work Retrieval."""

from unittest.mock import MagicMock

from lsar.models import CandidatePaper, PaperMetadata
from lsar.stage3_related_work.query_generator import QueryGenerator
from lsar.stage3_related_work.relevance_scorer import RelevanceScorer
from lsar.stage3_related_work.summarizer import Summarizer


class TestQueryGenerator:
    def test_generate_queries_returns_list(self):
        mock_llm = MagicMock()
        mock_llm.generate_json.return_value = {
            "queries": [
                "knowledge tracing deep learning",
                "transformer knowledge tracing",
                "ASSISTments benchmark",
                "student modeling MOOC",
                "self-attention educational data mining",
                "knowledge tracing performance prediction",
                "deep learning student assessment",
                "attention mechanism knowledge state",
            ]
        }

        gen = QueryGenerator(mock_llm)
        metadata = PaperMetadata(
            title="TransKT: Transformer Knowledge Tracing",
            abstract="A transformer-based approach to knowledge tracing.",
            keywords=["knowledge tracing", "transformers"],
        )

        queries = gen.generate_queries("paper text", metadata)
        assert len(queries) >= 8
        assert len(queries) <= 12
        assert all(isinstance(q, str) for q in queries)

    def test_fallback_queries_on_llm_failure(self):
        mock_llm = MagicMock()
        mock_llm.generate_json.side_effect = Exception("API error")

        gen = QueryGenerator(mock_llm)
        metadata = PaperMetadata(
            title="Test Paper",
            abstract="This paper studies knowledge tracing.",
            keywords=["knowledge tracing", "deep learning"],
        )

        queries = gen._fallback_queries(metadata)
        assert len(queries) >= 1
        assert "Test Paper" in queries[0]


class TestRelevanceScorer:
    def test_score_batch_returns_tuples(self):
        mock_llm = MagicMock()
        mock_llm.generate_json.return_value = {
            "scores": [
                {"index": 0, "score": 8},
                {"index": 1, "score": 5},
            ]
        }

        scorer = RelevanceScorer(mock_llm)
        candidates = [
            CandidatePaper(title="Paper A", abstract="About KT"),
            CandidatePaper(title="Paper B", abstract="About cooking"),
        ]

        result = scorer._score_batch("knowledge tracing abstract", candidates)
        assert len(result) == 2
        assert result[0][1] == 8.0 or result[1][1] == 8.0

    def test_score_returns_top_k(self):
        mock_llm = MagicMock()
        mock_llm.generate_json.return_value = {
            "scores": [
                {"index": 0, "score": 9},
                {"index": 1, "score": 3},
                {"index": 2, "score": 7},
            ]
        }

        scorer = RelevanceScorer(mock_llm)
        candidates = [
            CandidatePaper(title="Paper A", abstract="Very relevant"),
            CandidatePaper(title="Paper B", abstract="Not relevant"),
            CandidatePaper(title="Paper C", abstract="Somewhat relevant"),
        ]

        result = scorer.score("abstract", candidates, top_k=2)
        assert len(result) == 2
        assert result[0][1] >= result[1][1]  # Sorted descending


class TestSummarizer:
    def test_summarize_top_papers(self):
        mock_llm = MagicMock()
        mock_llm.generate.return_value = (
            "This paper addresses knowledge tracing using deep learning."
        )

        summarizer = Summarizer(mock_llm)
        scored_papers = [
            (CandidatePaper(title="Paper A", abstract="About KT", year=2020), 9.0),
            (CandidatePaper(title="Paper B", abstract="About DL", year=2021), 8.0),
        ]

        summaries = summarizer.summarize_top_papers(
            scored_papers, "context abstract", top_k_detailed=2
        )
        assert len(summaries) == 2
        assert "Paper A" in summaries
        assert "Paper B" in summaries

    def test_the_budget_fits_the_longest_summary_it_asks_for(self):
        """max_tokens was 512 while the prompt asks for up to 400 words,
        about 530 tokens or more, so a full-length summary was cut off
        at the cap and refused. Hold the budget to the prompt: at least
        1.5 tokens per requested word."""
        import re

        mock_llm = MagicMock()
        mock_llm.generate.return_value = "A summary."
        Summarizer(mock_llm).summarize_top_papers(
            [(CandidatePaper(title="Paper A", abstract="About KT"), 9.0)], "context"
        )
        kwargs = mock_llm.generate.call_args.kwargs
        upper = int(re.search(r"\((\d+)-(\d+) words\)", kwargs["prompt"]).group(2))
        assert kwargs["max_tokens"] >= 1.5 * upper
