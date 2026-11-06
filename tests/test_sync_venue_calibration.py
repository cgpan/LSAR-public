"""The calibration mirror is written by a script, not by hand.

venue_criteria/*.yaml must agree with calibration/anchors_edm.yaml -- the 2026
drift happened because a human updated one and not the other. sync_venue_
calibration.py makes the mirror mechanical and refuses a thin anchor set.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "sync_venue_calibration.py"


def _module():
    spec = importlib.util.spec_from_file_location("sync_venue_calibration", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestGuards:
    def test_an_unknown_venue_fails(self, tmp_path, monkeypatch) -> None:
        module = _module()
        monkeypatch.setattr(module, "ROOT", tmp_path)
        anchors = tmp_path / "calibration" / "anchors_edm.yaml"
        anchors.parent.mkdir(parents=True)
        anchors.write_text(yaml.safe_dump({"venues": {}}), encoding="utf-8")
        monkeypatch.setattr(module, "ANCHORS", anchors)
        assert module.main(["NOT_A_VENUE"]) == 2

    def test_a_thin_anchor_set_is_refused(self, tmp_path, monkeypatch) -> None:
        module = _module()
        anchors = tmp_path / "calibration" / "anchors_edm.yaml"
        anchors.parent.mkdir(parents=True)
        anchors.write_text(
            yaml.safe_dump(
                {"venues": {"JEDM": {"p25": 5.0, "median": 6.0, "n_anchors": 3}}}
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(module, "ANCHORS", anchors)
        monkeypatch.setattr(module, "ROOT", tmp_path)
        assert module.main(["JEDM"]) == 2

    def test_a_venue_without_an_anchor_block_is_refused(self, tmp_path, monkeypatch) -> None:
        module = _module()
        anchors = tmp_path / "calibration" / "anchors_edm.yaml"
        anchors.parent.mkdir(parents=True)
        anchors.write_text(yaml.safe_dump({"venues": {}}), encoding="utf-8")
        monkeypatch.setattr(module, "ANCHORS", anchors)
        monkeypatch.setattr(module, "ROOT", tmp_path)
        assert module.main(["JEDM"]) == 2


class TestMirror:
    def test_every_calibrated_venue_matches_the_corpus(self) -> None:
        module = _module()
        anchors = yaml.safe_load(module.ANCHORS.read_text(encoding="utf-8"))
        for venue, block in (anchors.get("venues") or {}).items():
            stem = module.STEMS.get(venue)
            if stem is None:
                continue
            path = ROOT / "venue_criteria" / f"{stem}.yaml"
            if not path.exists():
                continue
            criteria = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            calibration = criteria.get("calibration") or {}
            if int(block.get("n_anchors") or 0) < 8:
                continue
            assert calibration.get("p25") == block["p25"], stem
            assert calibration.get("median") == block["median"], stem
            assert calibration.get("n_anchors") == block["n_anchors"], stem


class TestThePipelineIsMirrored:
    """Phase 1j: reviewer_record reads a threshold's pipeline from the mirror."""

    def _setup(self, tmp_path, monkeypatch, block: dict):
        module = _module()
        anchors = tmp_path / "calibration" / "anchors_edm.yaml"
        anchors.parent.mkdir(parents=True)
        anchors.write_text(yaml.safe_dump({"venues": {"AERA_OPEN": block}}), encoding="utf-8")
        criteria = tmp_path / "venue_criteria" / "aera_open_2026.yaml"
        criteria.parent.mkdir(parents=True)
        criteria.write_text(
            yaml.safe_dump({"venue": {"abbreviation": "AERA_OPEN"}}), encoding="utf-8"
        )
        monkeypatch.setattr(module, "ANCHORS", anchors)
        monkeypatch.setattr(module, "ROOT", tmp_path)
        return module, criteria

    def test_a_recorded_pipeline_is_copied(self, tmp_path, monkeypatch) -> None:
        module, criteria = self._setup(tmp_path, monkeypatch, {
            "p25": 5.9, "median": 6.1, "n_anchors": 10,
            "pipeline": "all-stages:anthropic/claude-sonnet-5-5",
            "reviews_per_anchor": 3, "p25_ci95": [5.5, 6.2],
        })
        assert module.main(["AERA_OPEN", "--write"]) == 0
        calibration = yaml.safe_load(criteria.read_text(encoding="utf-8"))["calibration"]
        assert calibration["pipeline"] == "all-stages:anthropic/claude-sonnet-5-5"
        assert calibration["reviews_per_anchor"] == 3
        assert calibration["p25_ci95"] == [5.5, 6.2]
        assert calibration["p25"] == 5.9

    def test_no_pipeline_is_invented_for_an_older_block(self, tmp_path, monkeypatch) -> None:
        module, criteria = self._setup(tmp_path, monkeypatch, {
            "p25": 5.825, "median": 6.05, "n_anchors": 10, "reviewer": "claude-sonnet-5-5",
        })
        assert module.main(["AERA_OPEN", "--write"]) == 0
        calibration = yaml.safe_load(criteria.read_text(encoding="utf-8"))["calibration"]
        assert "pipeline" not in calibration
