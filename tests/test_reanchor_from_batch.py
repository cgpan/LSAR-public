"""Re-anchoring reads the anchor batch, and refuses thin evidence.

The existing re-anchor script scans outputs/ for venue-named run directories;
the journal corpus is paper-named, so that scan finds nothing. This reads the
batch's state file instead, applies the same degenerate-review filter and the
same percentile definition, and refuses to compute a threshold from too few
anchors.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "scripts" / "reanchor_from_batch.py"


def _module():
    spec = importlib.util.spec_from_file_location("reanchor_from_batch", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _healthy_run(root: Path, name: str, score: float) -> dict:
    run = root / name
    run.mkdir(parents=True)
    (run / "review.json").write_text(
        json.dumps({"strengths": ["s"], "weaknesses": ["w"]}), encoding="utf-8"
    )
    (run / "scores.json").write_text(json.dumps({"overall_score": score}), encoding="utf-8")
    return {"venue": "JEDM", "score": score, "output_dir": name}


class TestCollection:
    def test_only_the_requested_venue_is_used(self, tmp_path, monkeypatch) -> None:
        module = _module()
        monkeypatch.setattr(module, "ROOT", tmp_path)
        state = {
            "a.pdf": _healthy_run(tmp_path, "run_a", 6.0),
            "b.pdf": {**_healthy_run(tmp_path, "run_b", 7.0), "venue": "JLA"},
        }
        scores, rejected = module.usable_scores(state, "JEDM")
        assert scores == [6.0]
        assert rejected == []

    def test_a_degenerate_review_is_rejected(self, tmp_path, monkeypatch) -> None:
        module = _module()
        monkeypatch.setattr(module, "ROOT", tmp_path)
        record = _healthy_run(tmp_path, "run_c", 8.0)
        (tmp_path / "run_c" / "review.json").write_text(
            json.dumps({"strengths": [], "weaknesses": []}), encoding="utf-8"
        )
        scores, rejected = module.usable_scores({"c.pdf": record}, "JEDM")
        assert scores == []
        # The filter reports the first problem it finds; an empty review may be
        # "0 strengths" or "0 weaknesses" depending on which it checks first.
        assert rejected
        assert "0 " in rejected[0]

    def test_a_missing_run_directory_is_rejected(self, tmp_path, monkeypatch) -> None:
        module = _module()
        monkeypatch.setattr(module, "ROOT", tmp_path)
        record = {"venue": "JEDM", "score": 6.0, "output_dir": "gone"}
        scores, rejected = module.usable_scores({"d.pdf": record}, "JEDM")
        assert scores == [] and rejected


class TestSummary:
    def test_percentiles_are_computed_over_the_scores(self) -> None:
        module = _module()
        summary = module.summarise([4.0, 5.0, 6.0, 7.0, 8.0])
        assert summary["n_anchors"] == 5
        assert summary["median"] == 6.0
        assert summary["p25"] == 5.0

    def test_scores_are_reported_sorted(self) -> None:
        module = _module()
        assert module.summarise([7.0, 4.0, 8.0])["scores"] == [4.0, 7.0, 8.0]


class TestRefusal:
    def test_too_few_anchors_is_refused(self, tmp_path, monkeypatch) -> None:
        module = _module()
        state_file = tmp_path / "state.json"
        state_file.write_text(json.dumps({"a.pdf": _healthy_run(tmp_path, "r1", 6.0)}))
        monkeypatch.setattr(module, "STATE", state_file)
        monkeypatch.setattr(module, "ROOT", tmp_path)
        assert module.main(["JEDM", "--reason", "test"]) == 2

    def test_missing_state_is_refused(self, tmp_path, monkeypatch) -> None:
        module = _module()
        monkeypatch.setattr(module, "STATE", tmp_path / "nope.json")
        assert module.main(["JEDM", "--reason", "test"]) == 1
