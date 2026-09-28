"""A review that could not be scored must not come back with a score.

LSARPipeline._run_or_load_stage5 caught every Stage 5 exception --
including the J1 guard's refusal to score half a review -- and
substituted a 5 on every dimension, calibrated into an ordinary report
scoring 5.0. EDM-ARS's review gate cannot tell that from a real review:
it could join the median of a borderline sample, trigger a paid
revision cycle, or pass in an advisory venue.

The contract now: LSARPipeline.run raises ScoringFailedError, writes
scoring_failed.json where scores.json would have been, and produces no
report. EDM-ARS's run_lsar already turns any exception from run() into
"no result", which drops the sample.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from lsar.models import (
    PaperMetadata,
    RelatedWork,
    ReviewOutput,
    VenueClassification,
)
from lsar.stage5_scoring import ScoringFailedError

_DIMENSIONS = [
    "Relevance", "Novelty", "Theoretical/Conceptual Grounding", "Methodological Rigor",
    "Empirical Support / Results", "Significance & Impact", "Ethics, Fairness & Equity",
    "Clarity of Communication",
]


@pytest.fixture
def pipeline(tmp_path: Path):
    cfg = {"llm": {"provider": "deepseek", "model": "deepseek-v4-pro"},
           "search": {"semantic_scholar": {"enabled": False}, "arxiv": {"enabled": False},
                      "web_search": {"enabled": False}}}
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "sk-fake-for-unit-testing-0123"}):
        from lsar.pipeline import LSARPipeline

        yield LSARPipeline(config_path=cfg_file)


def _stub_stages(pipe, review: ReviewOutput, scoring_client) -> None:
    metadata = PaperMetadata(title="T", abstract="A")
    venue = VenueClassification(venue="EDM", confidence=1.0, reasoning="given")
    pipe._run_or_load_stage1 = lambda *a, **k: ("# paper", metadata)
    pipe._run_or_load_stage2 = lambda *a, **k: venue
    pipe._run_or_load_stage3 = lambda *a, **k: RelatedWork()
    pipe._run_or_load_stage4 = lambda *a, **k: (review, "# review")
    real = pipe._stage_client
    pipe._stage_client = lambda stage: scoring_client if stage == "scoring" else real(stage)


def _failing_client() -> MagicMock:
    client = MagicMock()
    client.generate_json.side_effect = RuntimeError("provider down")
    return client


def test_a_scoring_failure_is_raised_not_reported_as_five(pipeline, tmp_path: Path) -> None:
    out = tmp_path / "out"
    _stub_stages(pipeline, ReviewOutput(strengths=["s"], weaknesses=["w"]), _failing_client())

    with pytest.raises(ScoringFailedError, match="provider down"):
        pipeline.run(tmp_path / "paper.pdf", venue="EDM", force=True, output_dir=out)

    assert not (out / "scores.json").exists()
    assert not (out / "LSAR_Review_Report.md").exists()
    record = json.loads((out / "scoring_failed.json").read_text(encoding="utf-8"))
    assert record["failed"] is True
    assert "provider down" in record["reason"]


def test_the_j1_refusal_is_a_failure_too(pipeline, tmp_path: Path) -> None:
    """The scorer refuses a review missing its weaknesses; the pipeline used
    to turn that refusal into default scores, undoing the guard."""
    out = tmp_path / "out"
    scorer_client = MagicMock()
    _stub_stages(pipeline, ReviewOutput(strengths=["s"], weaknesses=[]), scorer_client)

    with pytest.raises(ScoringFailedError, match="weaknesses"):
        pipeline.run(tmp_path / "paper.pdf", venue="EDM", force=True, output_dir=out)
    scorer_client.generate_json.assert_not_called()


def test_a_stale_score_from_an_earlier_run_is_removed(pipeline, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "scores.json").write_text('{"overall_score": 7.4}', encoding="utf-8")
    _stub_stages(pipeline, ReviewOutput(strengths=["s"], weaknesses=["w"]), _failing_client())

    with pytest.raises(ScoringFailedError):
        pipeline.run(tmp_path / "paper.pdf", venue="EDM", force=True, output_dir=out)
    assert not (out / "scores.json").exists()


def test_a_successful_scoring_is_unchanged_and_clears_an_old_failure(
    pipeline, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "scoring_failed.json").write_text('{"failed": true}', encoding="utf-8")
    client = MagicMock()
    client.generate_json.return_value = {
        "dimensions": [{"name": n, "score": 7, "justification": "j"} for n in _DIMENSIONS]
    }
    _stub_stages(pipeline, ReviewOutput(strengths=["s"], weaknesses=["w"]), client)

    scores = pipeline._run_or_load_stage5(
        "# paper", PaperMetadata(title="T", abstract="A"),
        VenueClassification(venue="EDM", confidence=1.0, reasoning="given"),
        ReviewOutput(strengths=["s"], weaknesses=["w"]), out, True,
    )
    assert scores.overall_score == 7.0
    assert (out / "scores.json").exists()
    assert not (out / "scoring_failed.json").exists()


def test_a_host_that_catches_exceptions_gets_no_result(pipeline, tmp_path: Path) -> None:
    """EDM-ARS's run_lsar: `except Exception: return None`. A None report
    is dropped from a median sample and ends a gate cycle, which is what
    an unusable review should do."""
    _stub_stages(pipeline, ReviewOutput(strengths=["s"], weaknesses=["w"]), _failing_client())

    def run_lsar():
        try:
            return pipeline.run(tmp_path / "p.pdf", venue="EDM", force=True,
                                output_dir=tmp_path / "out")
        except Exception:
            return None

    assert run_lsar() is None


# --- a review Stage 4 refuses ----------------------------------------------
#
# The J1 guards also stop a review before Stage 5: the reviewer refuses one
# with no weaknesses (IncompleteReviewError), and the client raises on a
# response cut off at the token cap (TruncatedResponseError). Those escaped
# run() as their own exceptions, so a host that recognises
# ScoringFailedError -- as the README and EDM-ARS's gate both say it can --
# saw a different error for the same outcome, and no scoring_failed.json
# was left behind.

_HALF_REVIEW = """## 1. Paper Summary
A study of something.

## 3. Strengths
- A clear research question.
"""


def _stub_stages_1_to_3(pipe, review_client, scoring_client) -> None:
    metadata = PaperMetadata(title="T", abstract="A")
    venue = VenueClassification(venue="EDM", confidence=1.0, reasoning="given")
    pipe._run_or_load_stage1 = lambda *a, **k: ("# paper", metadata)
    pipe._run_or_load_stage2 = lambda *a, **k: venue
    pipe._run_or_load_stage3 = lambda *a, **k: RelatedWork()
    clients = {"review": review_client, "scoring": scoring_client}
    pipe._stage_client = lambda stage: clients[stage]


def test_a_review_with_no_weaknesses_is_a_scoring_failure(pipeline, tmp_path: Path) -> None:
    out = tmp_path / "out"
    review_client = MagicMock()
    review_client.generate.return_value = _HALF_REVIEW
    scorer_client = MagicMock()
    _stub_stages_1_to_3(pipeline, review_client, scorer_client)

    with pytest.raises(ScoringFailedError, match="no weaknesses parsed") as excinfo:
        pipeline.run(tmp_path / "paper.pdf", venue="EDM", force=True, output_dir=out)

    from lsar.stage4_review_generation.reviewer import IncompleteReviewError

    assert isinstance(excinfo.value.__cause__, IncompleteReviewError)
    scorer_client.generate_json.assert_not_called()
    assert not (out / "scores.json").exists()
    assert not (out / "LSAR_Review_Report.md").exists()
    record = json.loads((out / "scoring_failed.json").read_text(encoding="utf-8"))
    assert record["stage"] == "review"
    assert record["error_type"] == "IncompleteReviewError"


def test_a_truncated_review_is_a_scoring_failure(pipeline, tmp_path: Path) -> None:
    from lsar.utils.retry import TruncatedResponseError

    out = tmp_path / "out"
    review_client = MagicMock()
    review_client.generate.side_effect = TruncatedResponseError("hit the 16384-token cap")
    _stub_stages_1_to_3(pipeline, review_client, MagicMock())

    with pytest.raises(ScoringFailedError, match="16384-token cap"):
        pipeline.run(tmp_path / "paper.pdf", venue="EDM", force=True, output_dir=out)
    record = json.loads((out / "scoring_failed.json").read_text(encoding="utf-8"))
    assert record["stage"] == "review"


def test_other_stage4_failures_are_not_relabelled(pipeline, tmp_path: Path) -> None:
    """Only the J1 refusals mean "no usable review"; a refused key keeps
    its own type and code."""
    from lsar.utils.retry import ProviderRequestError

    review_client = MagicMock()
    review_client.generate.side_effect = ProviderRequestError("NO_CREDIT", "top up")
    _stub_stages_1_to_3(pipeline, review_client, MagicMock())

    with pytest.raises(ProviderRequestError):
        pipeline.run(tmp_path / "paper.pdf", venue="EDM", force=True,
                     output_dir=tmp_path / "out")
