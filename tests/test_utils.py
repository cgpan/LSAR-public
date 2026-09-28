"""Tests for LSAR utility modules."""

import json
import logging
from pathlib import Path
from unittest.mock import patch

import pytest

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
from lsar.utils.file_io import (
    generate_paper_id,
    read_json,
    read_markdown,
    read_yaml,
    write_json,
    write_markdown,
)
from lsar.utils.llm_client import _extract_json, create_llm_client
from lsar.utils.logger import get_logger, setup_logger
from lsar.utils.retry import retry_api_call
from lsar.utils.search_client import _title_similarity

# ---------- Logger Tests ----------


class TestLogger:
    def test_setup_logger_creates_logger(self):
        logger = setup_logger("test.logger.setup", level="DEBUG")
        assert logger.name == "test.logger.setup"
        assert logger.level == logging.DEBUG

    def test_setup_logger_has_console_handler(self):
        logger = setup_logger("test.logger.console", level="INFO")
        handlers = [h for h in logger.handlers if isinstance(h, logging.StreamHandler)]
        assert len(handlers) >= 1

    def test_setup_logger_with_file(self, tmp_path):
        log_file = tmp_path / "test.log"
        logger = setup_logger("test.logger.file", level="INFO", log_file=log_file)
        logger.info("test message")
        file_handlers = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
        assert len(file_handlers) >= 1

    def test_get_logger_returns_logger(self):
        logger = get_logger("test.logger.get")
        assert isinstance(logger, logging.Logger)


# ---------- Retry Tests ----------


class TestRetry:
    def test_retry_succeeds_after_failures(self):
        call_count = 0

        @retry_api_call(
            max_attempts=3, base_delay=0.1, max_delay=0.2, retryable_exceptions=(ValueError,)
        )
        def flaky_fn():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("transient error")
            return "success"

        result = flaky_fn()
        assert result == "success"
        assert call_count == 3

    def test_retry_exhausted_raises(self):
        @retry_api_call(
            max_attempts=2, base_delay=0.1, max_delay=0.2, retryable_exceptions=(ValueError,)
        )
        def always_fails():
            raise ValueError("persistent error")

        with pytest.raises(ValueError, match="persistent error"):
            always_fails()

    def test_retry_does_not_catch_unexpected_exceptions(self):
        @retry_api_call(
            max_attempts=3, base_delay=0.1, max_delay=0.2, retryable_exceptions=(ValueError,)
        )
        def raises_type_error():
            raise TypeError("unexpected")

        with pytest.raises(TypeError, match="unexpected"):
            raises_type_error()


# ---------- File I/O Tests ----------


class TestFileIO:
    def test_write_and_read_json(self, tmp_path):
        data = {"key": "value", "number": 42, "nested": {"a": [1, 2, 3]}}
        filepath = tmp_path / "test.json"
        write_json(filepath, data)
        result = read_json(filepath)
        assert result == data

    def test_read_yaml(self, tmp_path):
        yaml_content = "key: value\nnested:\n  a: 1\n  b: 2\n"
        filepath = tmp_path / "test.yaml"
        filepath.write_text(yaml_content, encoding="utf-8")
        result = read_yaml(filepath)
        assert result == {"key": "value", "nested": {"a": 1, "b": 2}}

    def test_write_and_read_markdown(self, tmp_path):
        content = "# Title\n\nSome content here."
        filepath = tmp_path / "test.md"
        write_markdown(filepath, content)
        result = read_markdown(filepath)
        assert result == content

    def test_generate_paper_id_format(self):
        pdf_path = Path("My Paper on Knowledge Tracing.pdf")
        paper_id = generate_paper_id(pdf_path)
        assert "my_paper_on_knowledge_tracing" in paper_id
        # Should contain timestamp
        assert len(paper_id.split("_")) >= 4

    def test_generate_paper_id_truncates_long_names(self):
        long_name = "a" * 100 + ".pdf"
        paper_id = generate_paper_id(Path(long_name))
        # slug portion should be <= 50 chars
        slug_part = "_".join(paper_id.split("_")[:-2])  # remove timestamp parts
        assert len(slug_part) <= 50

    def test_write_json_creates_parent_dirs(self, tmp_path):
        filepath = tmp_path / "sub" / "dir" / "test.json"
        write_json(filepath, {"hello": "world"})
        assert filepath.exists()


# ---------- LLM Client Tests ----------


class TestExtractJson:
    def test_extract_plain_json(self):
        result = _extract_json('{"key": "value"}')
        assert result == {"key": "value"}

    def test_extract_json_from_code_fence(self):
        text = '```json\n{"key": "value"}\n```'
        result = _extract_json(text)
        assert result == {"key": "value"}

    def test_extract_json_from_text_with_surrounding(self):
        text = 'Here is the result:\n{"key": "value"}\nDone.'
        result = _extract_json(text)
        assert result == {"key": "value"}

    def test_extract_json_array(self):
        text = "Results: [1, 2, 3]"
        result = _extract_json(text)
        assert result == [1, 2, 3]

    def test_extract_json_raises_on_invalid(self):
        with pytest.raises(json.JSONDecodeError):
            _extract_json("no json here at all")


class TestCreateLLMClient:
    def test_create_anthropic_client(self):
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}):
            client = create_llm_client(
                {"llm": {"provider": "anthropic", "model": "claude-sonnet-4-20250514"}}
            )
            assert hasattr(client, "generate")
            assert hasattr(client, "generate_json")

    def test_create_openai_client(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            client = create_llm_client({"llm": {"provider": "openai", "model": "gpt-4o"}})
            assert hasattr(client, "generate")

    def test_create_minimax_client(self):
        with patch.dict("os.environ", {"MINIMAX_API_KEY": "test-key"}):
            client = create_llm_client({"llm": {"provider": "minimax", "model": "MiniMax-M2.7"}})
            assert hasattr(client, "generate")
            assert hasattr(client, "generate_json")

    def test_create_minimax_client_default_model(self):
        with patch.dict("os.environ", {"MINIMAX_API_KEY": "test-key"}):
            client = create_llm_client({"llm": {"provider": "minimax"}})
            assert client.model == "MiniMax-M2.7"

    def test_invalid_provider_raises(self):
        with pytest.raises(ValueError, match="Unsupported LLM provider"):
            create_llm_client({"llm": {"provider": "unknown"}})


class TestStageModelTiering:
    """Per-stage model routing (2026-07-11): light stages on flash,
    review/scoring calibration-pinned to deepseek-v4-pro."""

    CFG = {
        "llm": {
            "provider": "deepseek",
            "model": "deepseek-v4-pro",
            "stage_models": {
                "ingestion": "deepseek-flash",
                "related_work": "deepseek-flash",
                "review": "deepseek-v4-pro",
            },
        }
    }

    def test_resolve_stage_override(self):
        from lsar.utils.llm_client import resolve_stage_model

        assert resolve_stage_model(self.CFG, "ingestion") == "deepseek-flash"
        assert resolve_stage_model(self.CFG, "review") == "deepseek-v4-pro"

    def test_resolve_unlisted_stage_falls_back_to_default(self):
        from lsar.utils.llm_client import resolve_stage_model

        assert resolve_stage_model(self.CFG, "scoring") == "deepseek-v4-pro"
        assert resolve_stage_model(self.CFG, None) == "deepseek-v4-pro"

    def test_stage_client_gets_stage_model(self):
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-key"}):
            client = create_llm_client(self.CFG, stage="ingestion")
            assert client.model == "deepseek-flash"
            default = create_llm_client(self.CFG)
            assert default.model == "deepseek-v4-pro"

    def test_pinned_stage_off_model_warns(self):
        from unittest.mock import patch as mock_patch

        from lsar.utils.llm_client import check_calibration_pin

        with mock_patch("lsar.utils.llm_client.logger") as mock_logger:
            check_calibration_pin("review", "deepseek-flash")
        assert mock_logger.warning.called
        assert "INVALID" in mock_logger.warning.call_args[0][0]

    def test_pinned_stage_on_model_silent(self):
        from unittest.mock import patch as mock_patch

        from lsar.utils.llm_client import check_calibration_pin

        with mock_patch("lsar.utils.llm_client.logger") as mock_logger:
            check_calibration_pin("review", "deepseek-v4-pro")
            check_calibration_pin("ingestion", "deepseek-flash")
        assert not mock_logger.warning.called

    def test_repo_config_pins_review_and_scoring(self):
        """The shipped config.yaml must keep review+scoring on the
        calibration-pinned model and route light stages to flash."""
        from pathlib import Path

        import yaml

        from lsar.utils.llm_client import (
            CALIBRATION_PINNED_MODEL,
            resolve_stage_model,
        )

        cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert resolve_stage_model(cfg, "review") == CALIBRATION_PINNED_MODEL
        assert resolve_stage_model(cfg, "scoring") == CALIBRATION_PINNED_MODEL
        # The cheap tier's id is `deepseek-flash`. This asserted
        # `deepseek-v4-flash` until 2026-09-20, by which time the API had
        # stopped serving that id -- so the three light stages were
        # calling a model that does not exist, and the test agreed with
        # them because it was pinned to the same dead string.
        assert resolve_stage_model(cfg, "ingestion") == "deepseek-flash"

    def test_repo_config_names_no_retired_model(self):
        """Every model id the shipped config routes to must still be served.

        Pinning one literal (above) is how the dead id survived: the test
        and the config agreed with each other and nobody asked the API.
        """
        from pathlib import Path

        import yaml

        from lsar.utils.llm_client import RETIRED_MODEL_IDS

        cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
        llm = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["llm"]
        configured = {llm["model"], *llm.get("stage_models", {}).values()}
        assert not configured & set(RETIRED_MODEL_IDS), configured

    def test_retired_model_warns_at_client_construction(self):
        from unittest.mock import patch as mock_patch

        cfg = {"llm": {"provider": "deepseek", "model": "deepseek-v4-pro",
                       "stage_models": {"related_work": "deepseek-v4-flash"}}}
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-key"}):
            with mock_patch("lsar.utils.llm_client.logger") as mock_logger:
                create_llm_client(cfg, stage="related_work")
        messages = [c.args[0] % c.args[1:] for c in mock_logger.warning.call_args_list]
        assert any("no longer serves" in m and "deepseek-flash" in m for m in messages)

    def test_served_model_does_not_warn_as_retired(self):
        from unittest.mock import patch as mock_patch

        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-key"}):
            with mock_patch("lsar.utils.llm_client.logger") as mock_logger:
                create_llm_client(self.CFG, stage="ingestion")
        assert not mock_logger.warning.called

    def test_pipeline_stage_client_cache_shares_by_model(self, tmp_path):
        """Stages resolving to the same model share one client."""
        import yaml

        cfg_file = tmp_path / "config.yaml"
        cfg = dict(self.CFG)
        cfg["output"] = {"directory": str(tmp_path / "out")}
        cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")

        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-key"}):
            from lsar.pipeline import LSARPipeline

            pipe = LSARPipeline(config_path=cfg_file)
            ing = pipe._stage_client("ingestion")
            rw = pipe._stage_client("related_work")
            rev = pipe._stage_client("review")
            assert ing is rw          # both flash -> shared client
            assert rev is not ing     # pro vs flash -> distinct
            assert rev is pipe.llm_client  # default model reused


# ---------- Search Client Tests ----------


class TestTitleSimilarity:
    def test_identical_titles(self):
        assert _title_similarity("Hello World", "Hello World") == 1.0

    def test_similar_titles(self):
        score = _title_similarity(
            "Knowledge Tracing with Deep Learning", "Deep Knowledge Tracing with Learning"
        )
        assert score > 0.5

    def test_different_titles(self):
        score = _title_similarity("Knowledge Tracing", "Completely Unrelated Title About Cooking")
        assert score < 0.5

    def test_case_insensitive(self):
        assert _title_similarity("HELLO", "hello") == 1.0


# ---------- Models Tests ----------


class TestModels:
    def test_paper_metadata_roundtrip(self):
        meta = PaperMetadata(
            title="Test Paper",
            abstract="This is a test.",
            keywords=["test", "paper"],
            sections=["Introduction", "Methods"],
            page_count=10,
            raw_text_length=5000,
        )
        data = meta.to_dict()
        restored = PaperMetadata.from_dict(data)
        assert restored.title == meta.title
        assert restored.keywords == meta.keywords

    def test_venue_classification_roundtrip(self):
        vc = VenueClassification(
            venue="EDM", confidence=0.85, reasoning="Strong methods focus", track=None
        )
        data = vc.to_dict()
        restored = VenueClassification.from_dict(data)
        assert restored.venue == "EDM"
        assert restored.confidence == 0.85

    def test_candidate_paper_roundtrip(self):
        paper = CandidatePaper(
            title="Deep Knowledge Tracing",
            authors=["Piech", "Bassen"],
            year=2015,
            venue="NeurIPS",
            source="semantic_scholar",
        )
        data = paper.to_dict()
        restored = CandidatePaper.from_dict(data)
        assert restored.title == paper.title
        assert restored.authors == paper.authors

    def test_related_work_top_papers(self):
        rw = RelatedWork(
            scored_papers=[
                ScoredPaper(paper=CandidatePaper(title="A"), relevance_score=5.0),
                ScoredPaper(paper=CandidatePaper(title="B"), relevance_score=9.0),
                ScoredPaper(paper=CandidatePaper(title="C"), relevance_score=7.0),
            ]
        )
        top = rw.top_papers(k=2)
        assert top[0].paper.title == "B"
        assert top[1].paper.title == "C"

    def test_review_scores_roundtrip(self):
        scores = ReviewScores(
            dimensions=[
                DimensionalScore(name="Relevance", score=8, justification="Good fit"),
                DimensionalScore(name="Novelty", score=6, justification="Incremental"),
            ],
            overall_score=7.0,
            confidence_interval=(6.0, 8.0),
            recommendation="Weak Accept",
        )
        data = scores.to_dict()
        restored = ReviewScores.from_dict(data)
        assert restored.overall_score == 7.0
        assert restored.recommendation == "Weak Accept"
        assert len(restored.dimensions) == 2

    def test_review_output_roundtrip(self):
        review = ReviewOutput(
            paper_summary="A paper about X.",
            strengths=["Strong methods", "Clear writing"],
            weaknesses=["Limited data"],
            questions_for_authors=["Why not use Y?"],
        )
        data = review.to_dict()
        restored = ReviewOutput.from_dict(data)
        assert len(restored.strengths) == 2
        assert restored.paper_summary == "A paper about X."
