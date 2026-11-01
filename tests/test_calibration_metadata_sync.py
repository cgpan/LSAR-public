"""Venue criteria must agree with the anchor corpus about calibration.

B2. venue_criteria/jedm_2026.yaml said calibrated: false a month after the anchor
corpus recorded a complete 10-anchor JEDM set. Two files disagreed about whether
a venue was calibrated, and the pessimistic one is the file the reviewer reads.

Sweeping the rest found the same drift twice more (JLA, and EDM with no block at
all). The anchor corpus is canonical; these tests assert the mirror.

The venue -> criteria-stem map is DERIVED from scripts/sync_venue_calibration.py
rather than hand-listed here: a hand-listed map of three venues is what made the
fourth recalibration (JEM) fail these tests instead of the mirror.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from sync_venue_calibration import STEMS as _SYNC_STEMS  # noqa: E402

ANCHORS = yaml.safe_load(
    (ROOT / 'calibration' / 'anchors_edm.yaml').read_text(encoding='utf-8')
)

#: venue key -> the criteria stem that mirrors it, for venues WITH anchors.
STEMS = {
    key: stem
    for key, stem in _SYNC_STEMS.items()
    if key in (ANCHORS.get('venues') or {})
}

#: stem -> venue key (or None for EDM, which lives at the anchor file top level).
CALIBRATED = {stem: key for key, stem in STEMS.items() if stem != 'edm_2026'}
CALIBRATED['edm_2026'] = None


def _venue(stem: str) -> dict:
    return yaml.safe_load(
        (ROOT / 'venue_criteria' / f'{stem}.yaml').read_text(encoding='utf-8')
    )


def _expected(key: str | None) -> dict:
    if key is None:
        return {
            'p25': ANCHORS['overall_p25_full'],
            'median': ANCHORS['overall_median_full'],
            'n_anchors': ANCHORS['n_anchors'],
        }
    block = ANCHORS['venues'][key]
    return {
        'p25': block['p25'],
        'median': block['median'],
        'n_anchors': block['n_anchors'],
    }


@pytest.mark.parametrize('stem', sorted(CALIBRATED))
def test_a_venue_with_anchors_is_marked_calibrated(stem: str) -> None:
    calibration = _venue(stem).get('calibration') or {}
    assert calibration.get('calibrated') is True, (
        f'{stem} has an anchor corpus but does not say so; its verdicts '
        'would be presented as advisory'
    )


@pytest.mark.parametrize('stem,key', sorted(CALIBRATED.items()))
def test_the_threshold_matches_the_anchor_corpus(stem: str, key: str | None) -> None:
    calibration = _venue(stem).get('calibration') or {}
    for field, value in _expected(key).items():
        assert calibration.get(field) == value, (
            f'{stem}.calibration.{field} is {calibration.get(field)!r} but the '
            f'anchor corpus says {value!r}'
        )


@pytest.mark.parametrize('stem', sorted(CALIBRATED))
def test_the_reader_can_see_the_threshold(stem: str) -> None:
    calibration = _venue(stem).get('calibration') or {}
    assert isinstance(calibration.get('p25'), (int, float))
    assert isinstance(calibration.get('median'), (int, float))


@pytest.mark.parametrize('stem', sorted(CALIBRATED))
def test_each_block_names_its_canonical_source(stem: str) -> None:
    calibration = _venue(stem).get('calibration') or {}
    assert 'anchors_edm.yaml' in str(calibration.get('canonical_source', ''))


def test_uncalibrated_venues_are_not_claiming_a_threshold() -> None:
    """The reverse error would be worse: an invented threshold."""
    for path in sorted((ROOT / 'venue_criteria').glob('*.yaml')):
        if path.stem in CALIBRATED or path.stem == 'methods_paper_rubric':
            continue
        calibration = yaml.safe_load(path.read_text(encoding='utf-8')).get('calibration') or {}
        assert not calibration.get('calibrated'), (
            f'{path.stem} claims calibration but has no anchor corpus'
        )
        assert calibration.get('p25') is None, (
            f'{path.stem} publishes a p25 with no anchors behind it'
        )


def test_every_anchor_venue_has_a_criteria_file() -> None:
    """An anchored venue with no criteria file cannot be reviewed."""
    stems = {p.stem for p in (ROOT / 'venue_criteria').glob('*.yaml')}
    for key in ANCHORS.get('venues', {}):
        expected_stem = _SYNC_STEMS.get(key)
        if expected_stem is None:
            continue
        assert expected_stem in stems, key
