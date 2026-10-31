"""The methods-paper rubric is present, complete and honestly uncalibrated.

Brief section 8 asks for a rubric covering correctness of theory,
identification, simulation design, neutrality of comparisons, practical
guidance and reproducibility, plus a calibration plan with negative anchors and
human ratings. A rubric that claims to be calibrated before any of that exists
would be the exact failure the brief warns about.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

RUBRIC = Path(__file__).parent.parent / "venue_criteria" / "methods_paper_rubric.yaml"

REQUIRED = (
    "Correctness of theory",
    "Identification",
    "Simulation design",
    "Neutrality of comparison",
    "Practical guidance",
    "Reproducibility",
)


@pytest.fixture(scope="module")
def rubric() -> dict:
    return yaml.safe_load(RUBRIC.read_text())


class TestDimensions:
    def test_every_named_dimension_is_present(self, rubric: dict) -> None:
        names = [d["name"] for d in rubric["dimensions"]]
        for required in REQUIRED:
            assert required in names, required

    def test_each_dimension_has_anchors_and_fail_conditions(self, rubric: dict) -> None:
        for dimension in rubric["dimensions"]:
            assert dimension.get("question"), dimension["name"]
            assert len(dimension.get("anchors") or {}) >= 3, dimension["name"]
            assert dimension.get("fail_if"), dimension["name"]

    def test_weights_are_positive(self, rubric: dict) -> None:
        for dimension in rubric["dimensions"]:
            assert float(dimension["weight"]) > 0


class TestHonesty:
    def test_the_rubric_declares_itself_uncalibrated(self, rubric: dict) -> None:
        assert rubric["rubric"]["status"] == "uncalibrated"

    def test_the_calibration_plan_is_not_started(self, rubric: dict) -> None:
        assert rubric["calibration_plan"]["status"] == "not_started"

    def test_negative_anchors_are_required(self, rubric: dict) -> None:
        requires = " ".join(rubric["calibration_plan"]["requires"])
        assert "negative anchors" in requires

    def test_human_ratings_are_required(self, rubric: dict) -> None:
        requires = " ".join(rubric["calibration_plan"]["requires"])
        assert "human ratings" in requires

    def test_it_forbids_reusing_the_deepseek_thresholds(self, rubric: dict) -> None:
        assert any(
            "DeepSeek" in item or "deepseek" in item
            for item in rubric["calibration_plan"]["do_not"]
        )

    def test_it_forbids_tuning_against_the_rubric(self, rubric: dict) -> None:
        assert any(
            "tune" in item.lower() for item in rubric["calibration_plan"]["do_not"]
        )

    def test_it_names_the_agreement_statistic(self, rubric: dict) -> None:
        steps = " ".join(rubric["calibration_plan"]["steps"])
        assert "agreement" in steps.lower()
