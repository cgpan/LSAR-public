"""Every configured venue must be selectable from the command line.

``run_review.py`` hardcoded ``choices=["AIED", "EDM", "L@S", "LAK", "auto"]``
while ``config.yaml`` grew to twelve venues. The eight journals -- including
JEDM, JLA and AERA Open, the three with calibrated thresholds -- were
rejected by argument parsing even though the classifier could load them.

It went unnoticed because the companion project drives LSAR through the
Python API rather than this CLI, so nothing exercised the flag. The
validation now reads the config, which is the only way the two cannot
drift apart again.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_review import _configured_venues  # noqa: E402


def _config_venues() -> set[str]:
    data = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    return {entry["name"] for entry in data["venues"]}


def test_helper_reads_every_venue_from_the_config() -> None:
    assert _configured_venues(None) == _config_venues()


def test_the_calibrated_venues_are_all_reachable() -> None:
    """A threshold nobody can select is a threshold nobody can use."""
    calibrated = {"EDM", "JEDM", "JLA", "AERA_OPEN"}
    assert calibrated <= _configured_venues(None)


@pytest.mark.parametrize("venue", sorted(_config_venues()))
def test_every_configured_venue_has_its_criteria_file(venue: str) -> None:
    data = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    entry = next(e for e in data["venues"] if e["name"] == venue)
    path = REPO_ROOT / entry["criteria_file"]
    assert path.exists(), f"{venue} points at a missing criteria file: {path}"


def test_unknown_venue_is_rejected_with_the_real_list(tmp_path: Path) -> None:
    """The error has to name the valid venues, or the user is guessing."""
    probe = tmp_path / "probe.pdf"
    probe.write_bytes(b"%PDF-1.4\n")

    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_review.py"),
         str(probe), "--venue", "NOT_A_VENUE"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert "unknown venue" in result.stderr.lower()
    for venue in ("JEDM", "AERA_OPEN"):
        assert venue in result.stderr, "the error should list configured venues"


def test_a_missing_config_does_not_break_validation(tmp_path: Path) -> None:
    """An unreadable config should surface the pipeline's error, not a
    confusing one from argument checking."""
    assert _configured_venues(tmp_path / "nope.yaml") == set()
