"""calibration_analyze.py must replace the EDM gate and nothing else.

It used to ``yaml.dump`` its proposal over the whole of
calibration/anchors_edm.yaml. The proposal holds only the top-level EDM
conference gate, so every run deleted the ``venues:`` block -- the JEDM
5.15, JLA 5.4 and AERA Open 6.6 thresholds that EDM-ARS's review gate
reads for those venues and that LSAR's prompt builder reads to decide
whether a venue is anchored. The README's calibration loop sent people
straight to it.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts import calibration_analyze  # noqa: E402

SHIPPED_ANCHORS = REPO_ROOT / "calibration" / "anchors_edm.yaml"


def _corpus(root: Path, n_full: int = 6, n_short: int = 2) -> None:
    """An anchor manifest plus one reviewed scores.json per anchor."""
    anchors = root / "Papers" / "calibration_anchors"
    anchors.mkdir(parents=True)
    rows = []
    for i in range(n_full + n_short):
        stratum = "full" if i < n_full else "short"
        slug = f"edm24_{stratum}_{i:02d}"
        rows.append({
            "pdf_path": str(anchors / stratum / f"{slug}.pdf"),
            "venue": "EDM",
            "stratum": stratum,
        })
        run = root / "outputs" / f"{slug}_20260925_120000"
        run.mkdir(parents=True)
        (run / "scores.json").write_text(
            json.dumps({
                "overall_score": 5.0 + i / 2,
                "dimensions": [{"name": "Novelty", "score": 5 + i % 3}],
            }),
            encoding="utf-8",
        )
    with open(anchors / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["pdf_path", "venue", "stratum"])
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _corpus(tmp_path)
    target = tmp_path / "calibration" / "anchors_edm.yaml"
    target.parent.mkdir()
    target.write_text(SHIPPED_ANCHORS.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(calibration_analyze, "ANCHORS", tmp_path / "Papers" / "calibration_anchors")
    monkeypatch.setattr(calibration_analyze, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(calibration_analyze, "ANCHORS_PATH", target)
    return target


def test_the_journal_thresholds_survive_a_run(workspace: Path) -> None:
    before = yaml.safe_load(workspace.read_text(encoding="utf-8"))
    assert set(before["venues"]) >= {"JEDM", "JLA", "AERA_OPEN"}

    calibration_analyze.main()

    after = yaml.safe_load(workspace.read_text(encoding="utf-8"))
    assert after["venues"] == before["venues"]


def test_the_edm_gate_is_replaced_as_a_whole(workspace: Path) -> None:
    calibration_analyze.main()

    after = yaml.safe_load(workspace.read_text(encoding="utf-8"))
    assert after["n_anchors"] == 8
    # full overall scores 5.0 .. 7.5 in steps of 0.5; P25 index int(0.25*5) = 1
    assert after["overall_p25_full"] == 5.5
    # The shipped file carries test-retest numbers from the 2026-07 corpus;
    # this run measured none, so they must not sit next to its gate.
    assert "test_retest_overall_mad" not in after
    assert "test_retest_pairs" not in after
    assert list(after)[-1] == "venues"


def test_merge_keeps_unknown_keys_and_drops_stale_gate_keys() -> None:
    existing = {"overall_p25_full": 6.3, "test_retest_pairs": 4,
                "venues": {"JLA": {"p25": 5.4}}, "notes": "kept"}
    merged = calibration_analyze.merge_edm_gate({"overall_p25_full": 6.0}, existing)
    assert merged == {"overall_p25_full": 6.0, "venues": {"JLA": {"p25": 5.4}},
                      "notes": "kept"}
