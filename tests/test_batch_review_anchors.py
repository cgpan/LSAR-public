"""The anchor batch is resumable before it is long (no API calls here).

A 30-anchor re-anchor is hours of wall clock. If the driver cannot be killed and
restarted without re-paying for finished papers, it is unusable in practice, so
the resume logic is tested offline.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "scripts" / "batch_review_anchors.py"


def _module():
    spec = importlib.util.spec_from_file_location("batch_review_anchors", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def driver(tmp_path, monkeypatch):
    module = _module()
    state_file = tmp_path / ".reanchor_progress.json"
    monkeypatch.setattr(module, "STATE", state_file)
    return module


class TestState:
    def test_state_starts_empty(self, driver) -> None:
        assert driver.load_state() == {}

    def test_state_round_trips(self, driver) -> None:
        driver.save_state({"JEDM/01.pdf": {"venue": "JEDM", "score": 6.1}})
        assert driver.load_state()["JEDM/01.pdf"]["score"] == 6.1

    def test_a_completed_anchor_is_skipped(self, driver) -> None:
        driver.save_state({"JEDM/01.pdf": {"venue": "JEDM", "score": 6.1}})
        state = driver.load_state()
        assert "JEDM/01.pdf" in state


class TestScoreReading:
    def test_a_score_file_is_read(self, tmp_path: Path) -> None:
        module = _module()
        out = tmp_path / "run"
        out.mkdir()
        (out / "scores.json").write_text(json.dumps({"overall_score": 6.1}), encoding="utf-8")
        assert module.read_score(out) == 6.1

    def test_a_missing_file_is_none(self, tmp_path: Path) -> None:
        module = _module()
        assert module.read_score(tmp_path) is None

    def test_a_corrupt_file_is_none_not_an_exception(self, tmp_path: Path) -> None:
        module = _module()
        (tmp_path / "scores.json").write_text("{not json", encoding="utf-8")
        assert module.read_score(tmp_path) is None

    def test_a_score_without_an_overall_value_is_none(self, tmp_path: Path) -> None:
        module = _module()
        (tmp_path / "scores.json").write_text(json.dumps({"dimensions": {}}), encoding="utf-8")
        assert module.read_score(tmp_path) is None


class TestVenueNames:
    def test_the_corpus_folder_maps_to_the_configured_key(self) -> None:
        module = _module()
        assert module.configured_venue("AERA_Open") == "AERA_OPEN"

    def test_other_venues_pass_through_unchanged(self) -> None:
        module = _module()
        assert module.configured_venue("JEDM") == "JEDM"
        assert module.configured_venue("JEBS") == "JEBS"
        assert module.configured_venue("JREE") == "JREE"



class TestConcurrentSaves:
    def test_saving_merges_rather_than_overwrites(self, driver) -> None:
        # Two batches can write at once; a plain overwrite would lose the
        # other process's finished anchors.
        driver.save_state({"a.pdf": {"venue": "JEDM", "score": 6.0}})
        driver.save_state({"b.pdf": {"venue": "AERA_OPEN", "score": 7.0}})
        state = driver.load_state()
        assert set(state) == {"a.pdf", "b.pdf"}

    def test_a_second_save_updates_an_existing_entry(self, driver) -> None:
        driver.save_state({"a.pdf": {"venue": "JEDM", "score": 6.0}})
        driver.save_state({"a.pdf": {"venue": "JEDM", "score": 6.5}})
        assert driver.load_state()["a.pdf"]["score"] == 6.5
