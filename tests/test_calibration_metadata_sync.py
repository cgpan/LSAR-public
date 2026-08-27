"""Venue criteria must agree with the anchor corpus about calibration.

B2. `venue_criteria/jedm_2026.yaml` said

    calibrated: false
    note: NO anchor corpus reviewed for this venue yet - scores are ADVISORY

a month after `calibration/anchors_edm.yaml` recorded a complete 10-anchor
JEDM set (p25 5.15, median 6.1, fetched 2026-07-10). Two files disagreed
about whether a venue was calibrated, and the pessimistic one is the file
the reviewer reads — so genuinely calibrated JEDM verdicts were being
presented as advisory.

Sweeping the rest found the same drift twice more: `jla_2026.yaml` also
said false with 9 anchors on record, and `edm_2026.yaml` — the PRIMARY
calibrated venue, 15 anchors — had no calibration block at all.

The anchor corpus is canonical. These tests assert the mirror, because a
mirror nobody checks is what produced the drift.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
ANCHORS = yaml.safe_load(
    (ROOT / "calibration" / "anchors_edm.yaml").read_text(encoding="utf-8")
)

#: venue-criteria stem -> the anchor-file location holding its truth
CALIBRATED = {
    "edm_2026": None,  # EDM lives at the anchor file's top level
    "jedm_2026": "JEDM",
    "jla_2026": "JLA",
    "aera_open_2026": "AERA_OPEN",
}


def _venue(stem: str) -> dict:
    return yaml.safe_load(
        (ROOT / "venue_criteria" / f"{stem}.yaml").read_text(encoding="utf-8")
    )


def _expected(key: str | None) -> dict:
    if key is None:
        return {
            "p25": ANCHORS["overall_p25_full"],
            "median": ANCHORS["overall_median_full"],
            "n_anchors": ANCHORS["n_anchors"],
        }
    block = ANCHORS["venues"][key]
    return {
        "p25": block["p25"],
        "median": block["median"],
        "n_anchors": block["n_anchors"],
    }


@pytest.mark.parametrize("stem", sorted(CALIBRATED))
def test_a_venue_with_anchors_is_marked_calibrated(stem: str) -> None:
    calibration = _venue(stem).get("calibration") or {}
    assert calibration.get("calibrated") is True, (
        f"{stem} has an anchor corpus but does not say so; its verdicts "
        "would be presented as advisory"
    )


@pytest.mark.parametrize("stem,key", sorted(CALIBRATED.items()))
def test_the_threshold_matches_the_anchor_corpus(stem: str, key: str | None) -> None:
    calibration = _venue(stem).get("calibration") or {}
    expected = _expected(key)
    for field, value in expected.items():
        assert calibration.get(field) == value, (
            f"{stem}.calibration.{field} is {calibration.get(field)!r} but the "
            f"anchor corpus says {value!r}"
        )


@pytest.mark.parametrize("stem", sorted(CALIBRATED))
def test_the_reader_can_see_the_threshold(stem: str) -> None:
    """A 5.4 that sits above the venue's 25th percentile should not look
    like a failing grade. The number has to be present to be surfaced."""
    calibration = _venue(stem).get("calibration") or {}
    assert isinstance(calibration.get("p25"), (int, float))
    assert isinstance(calibration.get("median"), (int, float))


@pytest.mark.parametrize("stem", sorted(CALIBRATED))
def test_each_block_names_its_canonical_source(stem: str) -> None:
    """Drift happened because nothing said which file wins."""
    calibration = _venue(stem).get("calibration") or {}
    assert "anchors_edm.yaml" in str(calibration.get("canonical_source", ""))


def test_uncalibrated_venues_are_not_claiming_a_threshold() -> None:
    """The reverse error would be worse: an invented threshold."""
    for path in sorted((ROOT / "venue_criteria").glob("*.yaml")):
        if path.stem in CALIBRATED:
            continue
        calibration = yaml.safe_load(path.read_text(encoding="utf-8")).get(
            "calibration"
        ) or {}
        assert not calibration.get("calibrated"), (
            f"{path.stem} claims calibration but has no anchor corpus"
        )
        assert calibration.get("p25") is None, (
            f"{path.stem} publishes a p25 with no anchors behind it"
        )


def test_every_anchor_venue_has_a_criteria_file() -> None:
    """An anchored venue with no criteria file cannot be reviewed."""
    stems = {p.stem for p in (ROOT / "venue_criteria").glob("*.yaml")}
    for key in ANCHORS.get("venues", {}):
        expected_stem = {
            "JEDM": "jedm_2026", "JLA": "jla_2026", "AERA_OPEN": "aera_open_2026"
        }[key]
        assert expected_stem in stems
