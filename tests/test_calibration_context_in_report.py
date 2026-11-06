"""The score must be reported next to the distribution it is judged against.

B2. A JEDM paper scoring 5.4 sits ABOVE the 25th percentile of real
published JEDM papers (p25 5.15, median 6.1). Printed as a bare
"5.4 / 10" it reads as a failing grade. The thresholds were already
computed and stored in calibration/anchors_edm.yaml; nothing surfaced
them beside the number.

B3. The same line is the honest place for the measurement noise. Three
independent reviews of one unchanged paper returned 5.1, 5.6 and 5.4, and
dimension scores moved a full point on identical input (Relevance 9/8/8,
Rigor 3/4/4). The recorded test-retest MAD is 1.9. A score printed to one
decimal without that context claims a precision the instrument does not
have.
"""

from __future__ import annotations

import pytest

import yaml
from pathlib import Path

from lsar.stage6_report.report_assembler import ReportAssembler


ROOT = Path(__file__).resolve().parents[1]
ANCHORS = yaml.safe_load(
    (ROOT / "calibration" / "anchors_edm.yaml").read_text(encoding="utf-8")
)

def p25(venue: str) -> float:
    """The venue threshold the corpus currently states."""
    return float(ANCHORS["venues"][venue]["p25"])

def test_a_score_above_p25_is_described_as_such() -> None:
    """The observed case: 5.4 at JEDM is above the published P25 of 5.15."""
    text = ReportAssembler.calibration_context("JEDM", p25("JEDM") + 0.4)
    assert f"P25 {p25("JEDM")}" in text
    assert f"median {ANCHORS["venues"]["JEDM"]["median"]}" in text
    assert "at or above the 25th percentile" in text


def test_a_score_below_p25_is_not_flattered() -> None:
    """The context must cut both ways or it is just spin."""
    text = ReportAssembler.calibration_context("JEDM", 4.0)
    assert "below the 25th percentile" in text


def test_the_boundary_counts_as_meeting_it() -> None:
    assert "at or above" in ReportAssembler.calibration_context("JEDM", p25("JEDM"))


@pytest.mark.parametrize(
    ("venue", "p25"),
    # AERA_OPEN re-anchored 2026-11-06 (Phase 1j WP7, all-Sonnet): 5.825 -> 5.925
    [("EDM", "6.3"), ("JEDM", "5.425"), ("JLA", "5.4"), ("AERA_OPEN", "5.925")],
)
def test_every_calibrated_venue_reports_its_own_threshold(
    venue: str, p25: str
) -> None:
    text = ReportAssembler.calibration_context(venue, 6.0)
    assert p25 in text
    assert venue in text


def test_an_uncalibrated_venue_says_advisory_rather_than_inventing_one() -> None:
    """The reverse error would be worse than the one being fixed."""
    text = ReportAssembler.calibration_context("MBR", 5.0)
    assert "ADVISORY" in text
    assert "no anchor corpus" in text
    assert "P25" not in text.replace("P25 ", "")  # no threshold asserted


def test_measurement_noise_is_always_stated() -> None:
    """B3: applies whether or not the venue is calibrated."""
    for venue in ("JEDM", "MBR", "EDM"):
        text = ReportAssembler.calibration_context(venue, 6.0)
        assert "1.9" in text, f"{venue} omits the test-retest MAD"
        assert "dimension" in text.lower()


def test_the_report_warns_against_overreading_one_decimal() -> None:
    text = ReportAssembler.calibration_context("JEDM", p25("JEDM") + 0.4)
    assert "precise to one decimal" in text


def test_an_unknown_venue_yields_nothing_rather_than_guessing() -> None:
    assert ReportAssembler.calibration_context("NOT_A_VENUE", 6.0) == ""


def test_the_anchor_count_is_shown() -> None:
    """n=10 is the difference between a threshold and a rumour."""
    assert "n=10" in ReportAssembler.calibration_context("JEDM", 6.0)
