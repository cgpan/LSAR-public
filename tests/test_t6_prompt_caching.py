"""Phase 1j WP-T T6: Anthropic prompt caching on Stage 4's repeated paper text.

Tests the T6 requirements (PHASE1J_PLAN.md section 8.2, T6) without network calls:
- Stage 4 splits the rendered review prompt at the trailing Related Work Context
  heading so the repeated paper-text prefix block carries Anthropic cache_control
  ({"type": "ephemeral"}), while related works stay in the uncached second block;
- Stage 4 request bodies with prompt_caching=True and prompt_caching=False differ
  ONLY by the cache_control field, and their joined text equals the flat
  PromptBuilder.build_review_prompt output and a prompt_blocks=None request;
- across three independent reviews of the same paper with three distinct Stage 3
  RelatedWork lists, the system prompt and cached block 0 are byte-identical
  while block 1 varies per review;
- token_usage.json records cache_read_input_tokens, cache_creation_input_tokens,
  cached_prompt_tokens, and inclusive prompt_tokens on Anthropic responses while
  keeping calibration pins and all SHA-256 prompt/scoring pins intact.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lsar.models import (
    CandidatePaper,
    PaperMetadata,
    RelatedWork,
    ScoredPaper,
    VenueClassification,
)
from lsar.pipeline import LSARPipeline, reviewer_record
from lsar.stage4_review_generation import run_stage4, split_review_prompt
from lsar.stage4_review_generation.prompt_builder import PromptBuilder
from lsar.utils.llm_client import (
    CALIBRATION_PINNED_MODEL,
    AnthropicClient,
    _meter,
    create_llm_client,
    drain_usage_log,
    reset_usage_log,
)

COMPLETE_REVIEW_MD = """# LSAR Review Report

## Paper Information
- **Title**: Longitudinal Math Course-Taking and Postsecondary Enrollment
- **Target Venue**: AERA_OPEN (confidence: 1.00)
- **Page Count**: 39 pages
- **Review Date**: 2026-12-10

## 1. Paper Summary
This study estimates the association between high school advanced mathematics and college enrollment.

## 2. Relevance Assessment
- **Venue fit**: Strong — Fits AERA Open's empirical education policy scope.
- **Track/topic fit**: Secondary-to-postsecondary transitions
- **Scope concerns**: None

## 3. Strengths
- Clear identification discussion with explicit covariate balance diagnostics
- Sensitivity checks reported alongside the primary interacted estimate
- Limitations bounded to observational selection on observables

## 4. Weaknesses
- Missing discussion of regional policy heterogeneity across states
- Attrition sensitivity could examine alternative weight specifications
- Mechanism pathways between course-taking and application remain unmeasured

## 5. Detailed Dimensional Assessment

| Dimension | Score (1-10) | Justification |
|---|---|---|
| Relevance | 7 | Strong policy question |
| Novelty | 6 | Solid empirical contribution |
| Theoretical/Conceptual Grounding | 7 | Well grounded |
| Methodological Rigor | 7 | Category (b) causal checks met |
| Empirical Support / Results | 7 | Estimates aligned with tables |
| Significance & Impact | 7 | Clear implications |
| Ethics, Fairness & Equity | 7 | Subgroup estimates reported |
| Clarity of Communication | 7 | Clear prose and displays |

## 6. Comparison with Related Work
Builds appropriately on prior longitudinal coursework studies.

## 7. Questions for Authors
1. How sensitive are subgroup estimates to school-level fixed effects?

## 8. Suggestions for Improvement
1. Expand the discussion of state course graduation requirements.

## 9. Minor Issues
- Clarify Table 2 column abbreviations in the note.

## 10. Overall Recommendation
[LSAR_SCORE_PLACEHOLDER — Do NOT fill this section. The overall score and recommendation will be computed programmatically from your dimensional scores above. Leave this section exactly as-is.]
"""


class _RecordingMessages:
    def __init__(self, text: str = COMPLETE_REVIEW_MD, usage: object = None) -> None:
        self.text = text
        self.usage = usage or SimpleNamespace(
            input_tokens=1800,
            output_tokens=2200,
            cache_read_input_tokens=14200,
            cache_creation_input_tokens=0,
        )
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.text)],
            stop_reason="end_turn",
            model=kwargs["model"],
            usage=self.usage,
        )


def _fake_anthropic_client(
    *,
    prompt_caching: bool = True,
    usage: object = None,
    use_new_without_init: bool = False,
) -> tuple[AnthropicClient, _RecordingMessages]:
    recorder = _RecordingMessages(usage=usage)
    client = AnthropicClient.__new__(AnthropicClient)
    client.model = CALIBRATION_PINNED_MODEL
    client.last_response_model = CALIBRATION_PINNED_MODEL
    if not use_new_without_init:
        client.prompt_caching = prompt_caching
    client.client = SimpleNamespace(messages=recorder)
    return client, recorder


def _strip_cache_control(obj):
    if isinstance(obj, dict):
        return {
            key: _strip_cache_control(val)
            for key, val in obj.items()
            if key != "cache_control"
        }
    if isinstance(obj, list):
        return [_strip_cache_control(item) for item in obj]
    return obj


def _sample_paper() -> tuple[str, PaperMetadata, VenueClassification]:
    paper_md = (
        "# Longitudinal Math Course-Taking and Postsecondary Enrollment\n\n"
        "## Abstract\n\n"
        "Using nationally longitudinal student survey records, we estimate the effect "
        "of advanced mathematics course completion on four-year college enrollment.\n\n"
        "## 1. Introduction\n\n"
        + ("Advanced mathematics coursework shapes postsecondary readiness. " * 120)
        + "\n\n## 2. Method and Results\n\n"
        + ("Interacted regression adjustment and propensity weighting agree closely. " * 120)
    )
    meta = PaperMetadata(
        title="Longitudinal Math Course-Taking and Postsecondary Enrollment",
        abstract="We estimate advanced math effects on four-year college enrollment.",
        keywords=["mathematics", "college enrollment", "causal inference"],
        sections=["Abstract", "1. Introduction", "2. Method and Results"],
        page_count=39,
        raw_text_length=len(paper_md),
    )
    venue = VenueClassification(
        venue="AERA_OPEN", confidence=1.0, reasoning="User specified venue: AERA_OPEN"
    )
    return paper_md, meta, venue


def _related_work(seed: int) -> RelatedWork:
    candidate = CandidatePaper(
        title=f"Prior Coursework Study {seed}",
        authors=[f"Author{seed} A.", "Colleague B."],
        year=2021 + seed,
        venue="AERA Open",
        abstract=f"Abstract of related study {seed} examining course pathways.",
        doi=f"10.1177/233285842100000{seed}",
    )
    return RelatedWork(
        scored_papers=[
            ScoredPaper(
                paper=candidate,
                relevance_score=8.5 - 0.2 * seed,
                summary=f"Focused summary {seed}: estimates secondary math pathway effects.",
            )
        ]
    )


class TestRequestBodyEquivalenceAndThreeReviewPrefix:
    def test_request_bodies_differ_only_by_cache_control_and_match_flat_prompt(
        self, tmp_path: Path
    ) -> None:
        """THE T6 plan test: request bodies differ only by cache_control."""
        reset_usage_log()
        paper_md, meta, venue = _sample_paper()
        rw = _related_work(1)
        cfg = {"llm": {"max_tokens": 16384, "temperature": 0.3}}

        cached_client, cached_rec = _fake_anthropic_client(prompt_caching=True)
        uncached_client, uncached_rec = _fake_anthropic_client(prompt_caching=False)
        plain_client, plain_rec = _fake_anthropic_client(prompt_caching=True)

        run_stage4(paper_md, meta, venue, rw, tmp_path / "cached", cfg, cached_client)
        run_stage4(paper_md, meta, venue, rw, tmp_path / "uncached", cfg, uncached_client)

        builder = PromptBuilder(cfg)
        flat_prompt = builder.build_review_prompt(paper_md, meta, venue, rw)
        system_prompt = builder.build_system_prompt(venue.venue)
        plain_client.generate(
            prompt=flat_prompt,
            system_prompt=system_prompt,
            max_tokens=16384,
            temperature=0.3,
        )

        req_cached = cached_rec.calls[0]
        req_uncached = uncached_rec.calls[0]
        req_plain = plain_rec.calls[0]

        assert req_cached != req_uncached
        blocks = req_cached["messages"][0]["content"]
        assert isinstance(blocks, list) and len(blocks) == 2
        assert blocks[0]["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in blocks[1]
        assert paper_md in blocks[0]["text"]
        assert "Prior Coursework Study 1" in blocks[1]["text"]
        assert "Prior Coursework Study 1" not in blocks[0]["text"]

        # Request bodies differ ONLY by the cache_control field.
        assert _strip_cache_control(req_cached) == req_uncached

        # Non-message fields and reconstructed prompt text match prompt_blocks=None.
        assert {k: v for k, v in req_cached.items() if k != "messages"} == {
            k: v for k, v in req_plain.items() if k != "messages"
        }
        assert "".join(block["text"] for block in blocks) == req_plain["messages"][0]["content"]
        assert "".join(block["text"] for block in blocks) == flat_prompt
        reset_usage_log()

    def test_three_reviews_share_identical_cached_prefix_while_related_works_vary(
        self, tmp_path: Path
    ) -> None:
        reset_usage_log()
        paper_md, meta, venue = _sample_paper()
        cfg = {"llm": {"max_tokens": 16384, "temperature": 0.3}}
        requests: list[dict] = []

        for idx in (1, 2, 3):
            usage = SimpleNamespace(
                input_tokens=1750 + idx * 10,
                output_tokens=2100 + idx * 5,
                cache_read_input_tokens=0 if idx == 1 else 14200,
                cache_creation_input_tokens=14200 if idx == 1 else 0,
            )
            client, rec = _fake_anthropic_client(prompt_caching=True, usage=usage)
            run_stage4(
                paper_md,
                meta,
                venue,
                _related_work(idx),
                tmp_path / f"r{idx}",
                cfg,
                client,
            )
            requests.append(rec.calls[0])
            saved = json.loads((tmp_path / f"r{idx}" / "review.json").read_text(encoding="utf-8"))
            assert saved["answer_model"] == CALIBRATION_PINNED_MODEL

        assert requests[0]["system"] == requests[1]["system"] == requests[2]["system"]
        assert (
            requests[0]["messages"][0]["content"][0]
            == requests[1]["messages"][0]["content"][0]
            == requests[2]["messages"][0]["content"][0]
        )
        assert requests[0]["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
        tails = [req["messages"][0]["content"][1]["text"] for req in requests]
        assert len(set(tails)) == 3
        calls = drain_usage_log()
        assert [c["cache_creation_input_tokens"] for c in calls] == [14200, 0, 0]
        assert [c["cache_read_input_tokens"] for c in calls] == [0, 14200, 14200]

    def test_new_without_init_defaults_to_prompt_caching_enabled(self) -> None:
        reset_usage_log()
        client, rec = _fake_anthropic_client(use_new_without_init=True)
        client.generate("full text", prompt_blocks=["cached prefix", "dynamic suffix"])
        sent_blocks = rec.calls[0]["messages"][0]["content"]
        assert sent_blocks[0]["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in sent_blocks[1]
        reset_usage_log()

    def test_non_anthropic_or_magicmock_client_stays_unwrapped(self, tmp_path: Path) -> None:
        paper_md, meta, venue = _sample_paper()
        mock_llm = MagicMock()
        mock_llm.generate.return_value = COMPLETE_REVIEW_MD
        mock_llm.last_response_model = CALIBRATION_PINNED_MODEL
        run_stage4(
            paper_md,
            meta,
            venue,
            _related_work(1),
            tmp_path / "mock_out",
            {"llm": {"max_tokens": 4096, "temperature": 0.3}},
            mock_llm,
        )
        mock_llm.generate.assert_called_once()
        _, kwargs = mock_llm.generate.call_args
        assert "prompt_blocks" not in kwargs


class TestPromptSplittingAcrossTemplatesAndEdgeCases:
    @pytest.mark.parametrize("venue_name", sorted(PromptBuilder.TEMPLATE_MAP))
    def test_all_twelve_venue_templates_split_cleanly_and_reconstruct_verbatim(
        self, venue_name: str
    ) -> None:
        paper_md, meta, _ = _sample_paper()
        venue = VenueClassification(venue=venue_name, confidence=1.0, reasoning="fixture")
        builder = PromptBuilder({})
        for rw in (_related_work(1), RelatedWork()):
            prompt = builder.build_review_prompt(paper_md, meta, venue, rw)
            blocks = split_review_prompt(prompt)
            assert len(blocks) == 2
            assert all(part.strip() for part in blocks)
            assert "".join(blocks) == prompt
            assert paper_md in blocks[0]
            assert blocks[1].startswith("\n\n### Related Work Context")

    def test_fallback_prompt_with_internal_h3_related_work_heading_splits_at_trailing_h2(
        self,
    ) -> None:
        """SHOULD-1: internal '### Related Work Context' inside paper_text must not split early."""
        paper_md, meta, venue = _sample_paper()
        adversarial_paper = (
            paper_md
            + "\n\n### Related Work Context\n\n"
            + "This subsection belongs to the submitted manuscript itself, not the template tail."
        )
        builder = PromptBuilder({})
        rw_text = builder._format_related_work(_related_work(2))
        fallback = builder._build_fallback_prompt(adversarial_paper, meta, venue, rw_text)
        blocks = split_review_prompt(fallback)
        assert len(blocks) == 2
        assert "".join(blocks) == fallback
        assert adversarial_paper in blocks[0]
        assert blocks[1].startswith("\n\n## Related Work Context")

    def test_whitespace_and_empty_blocks_coalesce_without_empty_anthropic_blocks(self) -> None:
        reset_usage_log()
        client, rec = _fake_anthropic_client(prompt_caching=True)
        client.generate("prefix\n\ntail\n", prompt_blocks=["", "  ", "prefix", "\n\n", "tail", "\n"])
        blocks = rec.calls[0]["messages"][0]["content"]
        assert len(blocks) == 2
        assert all(b["text"].strip() for b in blocks)
        assert "".join(b["text"] for b in blocks) == "  prefix\n\ntail\n"

        # All-whitespace prompt_blocks falls back to a plain string (never {"text": ""}).
        from lsar.utils.retry import TruncatedResponseError

        empty_client, empty_rec = _fake_anthropic_client(prompt_caching=True)
        empty_rec.text = "non-empty answer"
        empty_client.generate("fallback", prompt_blocks=["", "   "])
        assert isinstance(empty_rec.calls[0]["messages"][0]["content"], str)
        reset_usage_log()
        assert TruncatedResponseError is not None

    def test_create_llm_client_handles_none_llm_block_and_prompt_caching_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import anthropic

        monkeypatch.setattr(anthropic, "Anthropic", lambda api_key=None, **kw: SimpleNamespace())
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        default_client = create_llm_client({"llm": None})
        assert isinstance(default_client, AnthropicClient)
        assert default_client.prompt_caching is True

        disabled_client = create_llm_client(
            {"llm": {"provider": "anthropic", "prompt_caching": False}}
        )
        assert isinstance(disabled_client, AnthropicClient)
        assert disabled_client.prompt_caching is False


class TestLedgerCacheTokenMetering:
    def test_pipeline_writes_cache_read_and_cache_creation_tokens_to_token_usage_json(
        self, tmp_path: Path
    ) -> None:
        reset_usage_log()
        # Simulate one review's three billed calls (related_work query, review cache hit, scoring).
        _meter(
            SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=450,
                    output_tokens=180,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=0,
                )
            ),
            CALIBRATION_PINNED_MODEL,
            "anthropic",
            stage="related_work",
            stop_reason="end_turn",
        )
        _meter(
            SimpleNamespace(
                usage={
                    "input_tokens": 1850,
                    "output_tokens": 2400,
                    "cache_read_input_tokens": 14200,
                    "cache_creation_input_tokens": 0,
                }
            ),
            CALIBRATION_PINNED_MODEL,
            "anthropic",
            stage="review",
            stop_reason="end_turn",
        )
        _meter(
            SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=900,
                    output_tokens=520,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=0,
                )
            ),
            CALIBRATION_PINNED_MODEL,
            "anthropic",
            stage="scoring",
            stop_reason="end_turn",
        )

        pipeline = LSARPipeline.__new__(LSARPipeline)
        pipeline.config = {
            "llm": {"provider": "anthropic", "model": CALIBRATION_PINNED_MODEL}
        }
        out_dir = tmp_path / "review_out"
        out_dir.mkdir()
        calls = pipeline._write_review_cost(out_dir, completed=True)
        ledger = json.loads((out_dir / "token_usage.json").read_text(encoding="utf-8"))

        assert ledger["n_calls"] == 3
        assert ledger["cache_read_input_tokens"] == 14200
        assert ledger["cached_prompt_tokens"] == 14200
        assert ledger["cache_creation_input_tokens"] == 0
        # Inclusive prompt_tokens: 450 + (1850 + 14200) + 900 = 17400
        assert ledger["prompt_tokens"] == 17400
        assert ledger["completion_tokens"] == 3100
        assert ledger["by_stage"]["review"]["cache_read_input_tokens"] == 14200
        assert ledger["by_stage"]["review"]["prompt_tokens"] == 16050
        assert ledger["by_model"][CALIBRATION_PINNED_MODEL]["cache_read_input_tokens"] == 14200

        rec = reviewer_record(
            pipeline.config,
            ledger_calls=calls,
            venue="AERA_OPEN",
            venue_calibration={
                "calibrated": True,
                "p25": 5.925,
                "pipeline": f"all-stages:anthropic/{CALIBRATION_PINNED_MODEL}",
            },
        )
        assert rec["thresholds_valid"] is True

    def test_cache_write_and_openai_inclusive_and_bool_magicmock_guards(self) -> None:
        reset_usage_log()
        # 1. Anthropic cache creation (Review 1 cold cache): included in prompt_tokens.
        _meter(
            SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=1800,
                    output_tokens=2300,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=14200,
                )
            ),
            CALIBRATION_PINNED_MODEL,
            "anthropic",
            stage="review",
            stop_reason="end_turn",
        )
        # 2. OpenAI/DeepSeek inclusive prompt_tokens: cached tokens NOT added twice.
        _meter(
            SimpleNamespace(
                usage=SimpleNamespace(
                    prompt_tokens=10000,
                    completion_tokens=500,
                    prompt_cache_hit_tokens=6000,
                )
            ),
            "deepseek-v4-flash",
            "openai-compatible",
            stage="related_work",
            stop_reason="stop",
        )
        # 3. Synthetic/MagicMock/bool attributes must never coerce True -> 1 or MagicMock -> 1.
        weird_usage = MagicMock()
        weird_usage.input_tokens = True
        weird_usage.prompt_tokens = 250
        weird_usage.output_tokens = False
        weird_usage.completion_tokens = 40
        weird_usage.cache_read_input_tokens = None
        weird_usage.prompt_cache_hit_tokens = None
        weird_usage.cache_creation_input_tokens = False
        _meter(
            SimpleNamespace(usage=weird_usage),
            CALIBRATION_PINNED_MODEL,
            "anthropic",
            stage="scoring",
            stop_reason="end_turn",
        )

        rows = drain_usage_log()
        assert rows[0]["prompt_tokens"] == 16000
        assert rows[0]["cache_creation_input_tokens"] == 14200
        assert rows[0]["cache_read_input_tokens"] == 0

        assert rows[1]["prompt_tokens"] == 10000
        assert rows[1]["cached_prompt_tokens"] == 6000
        assert rows[1]["cache_read_input_tokens"] == 6000

        assert rows[2]["prompt_tokens"] == 250
        assert rows[2]["completion_tokens"] == 40
        assert rows[2]["cache_read_input_tokens"] == 0
        assert rows[2]["cache_creation_input_tokens"] == 0
