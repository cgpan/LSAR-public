"""The Phase 1j re-anchor driver: same arithmetic as Phase 1c, stricter validity.

scripts/reanchor_phase1j.py replaces the mixed-pipeline AERA_OPEN thresholds,
so its aggregation must be the Phase 1c one exactly (EDM-ARS
scripts/lsar_recalibrate_phase1c.py), or old and new would differ by more than
the pipeline. The first test feeds it the 30 Phase 1c AERA_OPEN reviews
(overall and dimension scores copied from the run directories that
calibration/anchors_phase1c.yaml lists) and requires the recorded numbers back.

The rest pin the validity rules: a review counts only when its own ledger shows
every call on the pinned model and nothing fell back.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "scripts" / "reanchor_phase1j.py"

DIMS = [
    "Clarity of Communication",
    "Empirical Support / Results",
    "Ethics, Fairness & Equity",
    "Methodological Rigor",
    "Novelty",
    "Relevance",
    "Significance & Impact",
    "Theoretical/Conceptual Grounding",
]

#: Phase 1c AERA_OPEN: (overall, [8 dimension scores in DIMS order]) x 3 per anchor.
PHASE1C_AERA_OPEN = [
    [(6.2, [7, 5, 6, 5, 7, 8, 6, 6]), (6.4, [7, 5, 6, 5, 7, 8, 7, 7]), (6.4, [8, 5, 6, 5, 7, 8, 6, 7])],
    [(5.8, [6, 4, 5, 4, 7, 8, 6, 7]), (6.6, [7, 6, 7, 5, 7, 8, 7, 7]), (5.4, [6, 4, 5, 4, 6, 8, 6, 5])],
    [(6.7, [8, 5, 7, 6, 7, 8, 7, 6]), (6.5, [7, 5, 7, 5, 7, 9, 7, 6]), (6.4, [7, 5, 6, 5, 7, 9, 7, 6])],
    [(5.4, [5, 4, 7, 4, 6, 8, 5, 6]), (5.3, [6, 4, 6, 4, 6, 8, 5, 5]), (5.9, [6, 5, 6, 5, 6, 8, 6, 6])],
    [(6.5, [7, 5, 7, 5, 6, 9, 7, 7]), (6.3, [7, 5, 6, 5, 6, 9, 7, 6]), (5.8, [5, 4, 7, 5, 6, 9, 6, 6])],
    [(6.2, [7, 4, 7, 5, 7, 8, 6, 7]), (6.3, [7, 5, 6, 5, 7, 8, 6, 7]), (6.1, [7, 4, 6, 5, 7, 8, 6, 7])],
    [(5.9, [6, 5, 5, 5, 6, 8, 6, 6]), (5.9, [6, 5, 5, 5, 6, 8, 6, 6]), (6.0, [6, 5, 5, 5, 6, 8, 6, 7])],
    [(5.6, [6, 4, 6, 4, 6, 8, 6, 6]), (6.0, [7, 5, 6, 4, 6, 8, 7, 6]), (5.6, [6, 4, 6, 4, 6, 8, 6, 6])],
    [(5.9, [7, 5, 4, 5, 6, 8, 6, 6]), (6.1, [7, 5, 5, 5, 7, 8, 6, 6]), (5.9, [7, 5, 5, 4, 7, 8, 6, 6])],
    [(6.3, [6, 5, 7, 6, 6, 8, 6, 7]), (6.3, [7, 5, 6, 6, 6, 8, 6, 7]), (6.2, [7, 5, 6, 6, 5, 8, 6, 7])],
]


@pytest.fixture(scope="module")
def driver():
    spec = importlib.util.spec_from_file_location("reanchor_phase1j", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _anchors(data):
    return [
        {"reviews": [{"overall": overall, "dimensions": dict(zip(DIMS, dims))}
                     for overall, dims in reviews]}
        for reviews in data
    ]


class TestTheArithmeticIsPhase1cs:
    def test_the_phase1c_aera_open_numbers_come_back(self, driver) -> None:
        result = driver.aggregate(_anchors(PHASE1C_AERA_OPEN))
        assert result["n_anchors"] == 10
        assert result["overall_p25"] == 5.825
        assert result["overall_p25_ci95"] == [5.45, 6.225]
        assert result["overall_median"] == 6.05
        assert result["overall_test_retest_sd"] == 0.212
        rigor = result["per_dimension"]["Methodological Rigor"]
        assert (rigor["p25"], rigor["p25_ci95"], rigor["median"], rigor["test_retest_sd"]) == (
            4.25, [4.0, 5.0], 5.0, 0.231
        )
        relevance = result["per_dimension"]["Relevance"]
        assert (relevance["p25"], relevance["p25_ci95"], relevance["test_retest_sd"]) == (
            8.0, [8.0, 8.0], 0.058
        )

    def test_the_percentile_is_numpys_linear_one(self, driver) -> None:
        assert driver.pct([1.0, 2.0, 3.0, 4.0], 25) == 1.75
        assert driver.pct([5.0], 25) == 5.0


class TestCost:
    def test_list_price_for_sonnet(self, driver) -> None:
        call = {"model": "claude-sonnet-5-5", "prompt_tokens": 1_000_000,
                "completion_tokens": 1_000_000, "cached_prompt_tokens": 0}
        assert driver.price_call(call) == pytest.approx(12.0)

    def test_an_unpriced_model_is_refused_not_guessed(self, driver) -> None:
        with pytest.raises(ValueError, match="refusing to guess"):
            driver.price_call({"model": "deepseek-v4-flash", "prompt_tokens": 1})

    def test_the_stop_line_is_the_estimate_plus_half(self, driver) -> None:
        assert driver.DEFAULT_CAP_USD == pytest.approx(10.5)


def _write_review(run_dir: Path, *, calls=None, completed=True, overall=6.1,
                  justification="fine", strengths=("s",), weaknesses=("w",),
                  on_pin=True) -> Path:
    run_dir.mkdir(parents=True)
    if calls is None:
        calls = [
            {"provider": "anthropic", "model": "claude-sonnet-5-5", "stage": stage,
             "prompt_tokens": 100, "completion_tokens": 10, "cached_prompt_tokens": 0,
             "stop_reason": "end_turn"}
            for stage in ("ingestion", "related_work", "review", "scoring")
        ]
    (run_dir / "token_usage.json").write_text(json.dumps(
        {"completed": completed, "calls": calls, "n_calls": len(calls)}))
    (run_dir / "scores.json").write_text(json.dumps({
        "overall_score": overall,
        "answer_model": "claude-sonnet-5-5",
        "dimensions": [{"name": d, "score": 6, "justification": justification} for d in DIMS],
    }))
    (run_dir / "review.json").write_text(json.dumps(
        {"strengths": list(strengths), "weaknesses": list(weaknesses)}))
    (run_dir / "LSAR_Review_Report.json").write_text(json.dumps(
        {"reviewer": {"pipeline_on_pin": on_pin}}))
    return run_dir


class TestValidity:
    def test_a_clean_review_counts(self, driver, tmp_path) -> None:
        assert driver.review_problems(_write_review(tmp_path / "r")) == []

    def test_one_off_pin_ledger_call_refuses_the_review(self, driver, tmp_path) -> None:
        calls = [
            {"provider": "anthropic", "model": "claude-sonnet-5-5", "stage": "review"},
            {"provider": "anthropic", "model": "claude-sonnet-5-5", "stage": "scoring"},
            {"provider": "openai-compatible", "model": "deepseek-v4-flash", "stage": "related_work"},
        ]
        problems = driver.review_problems(_write_review(tmp_path / "r", calls=calls))
        assert any(p.startswith("OFF-PIN") and "deepseek-v4-flash" in p for p in problems)

    def test_a_review_that_did_not_complete_is_refused(self, driver, tmp_path) -> None:
        problems = driver.review_problems(_write_review(tmp_path / "r", completed=False))
        assert "ledger says the review did not complete" in problems

    def test_a_ledger_without_a_scoring_call_is_refused(self, driver, tmp_path) -> None:
        calls = [{"provider": "anthropic", "model": "claude-sonnet-5-5", "stage": "review"}]
        problems = driver.review_problems(_write_review(tmp_path / "r", calls=calls))
        assert "no scoring call in the ledger" in problems

    def test_scorer_fallback_fives_are_refused(self, driver, tmp_path) -> None:
        problems = driver.review_problems(
            _write_review(tmp_path / "r", justification="Default score (scoring failed)"))
        assert any(p.startswith("scorer fell back") for p in problems)

    def test_a_review_without_weaknesses_is_refused(self, driver, tmp_path) -> None:
        problems = driver.review_problems(_write_review(tmp_path / "r", weaknesses=()))
        assert "0 weaknesses (J1)" in problems

    def test_an_off_pin_reviewer_record_is_refused(self, driver, tmp_path) -> None:
        problems = driver.review_problems(_write_review(tmp_path / "r", on_pin=False))
        assert "reviewer record does not show the pipeline on the pin" in problems

    def test_no_ledger_is_refused(self, driver, tmp_path) -> None:
        run_dir = _write_review(tmp_path / "r")
        (run_dir / "token_usage.json").unlink()
        assert "no ledger" in driver.review_problems(run_dir)


class TestSelection:
    def test_reviews_are_taken_in_launch_order(self, driver, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(driver, "OUTPUTS", tmp_path)
        row = {"pdf": "AERA_Open/01_2025_Some_Anchor.pdf"}
        stem = driver.PREFIX + driver.slug(row["pdf"])
        for name in ("_1793600300_ccc", "_1793600100_aaa", "_1793600200_bbb"):
            (tmp_path / (stem + name)).mkdir()
        (tmp_path / "unrelated_dir").mkdir()
        assert [p.name[-3:] for p in driver.review_dirs(row)] == ["aaa", "bbb", "ccc"]
