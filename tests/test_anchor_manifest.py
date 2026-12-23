"""The journal anchor corpus is machine-readable and complete (Q6).

80 papers, eight venues, ten each. Re-anchoring needs them as data -- path,
venue, year, digest -- and an anchor corpus with a silent hole produces a
threshold nobody can defend, so the builder refuses to write when a
bibliography entry has no PDF or a PDF has no entry.
"""
from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "scripts" / "build_anchor_manifest.py"
MANIFEST = ROOT / "calibration" / "journal_anchor_manifest.csv"
PAPERS = ROOT / "docs" / "journal_papers"

pytestmark = pytest.mark.skipif(
    not any(PAPERS.glob("*/*.pdf")),
    reason="local anchor PDFs are not on this machine (docs/journal_papers/**/*.pdf is gitignored)",
)


def _module():
    spec = importlib.util.spec_from_file_location("build_anchor_manifest", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve the defining module through sys.modules, so a
    # module loaded by path must be registered before it is executed.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def anchors():
    module = _module()
    anchors, problems = module.build()
    return anchors, problems


class TestCorpus:
    def test_every_paper_is_covered(self, anchors) -> None:
        found, _ = anchors
        assert len(found) == 80

    def test_no_entry_or_file_is_orphaned(self, anchors) -> None:
        _, problems = anchors
        assert problems == [], problems

    def test_each_venue_has_ten(self, anchors) -> None:
        found, _ = anchors
        counts: dict[str, int] = {}
        for anchor in found:
            counts[anchor.venue] = counts.get(anchor.venue, 0) + 1
        assert set(counts) == {
            "AERA_Open", "JEBS", "JEDM", "JEM",
            "JLA", "JREE", "MBR", "Psychometrika",
        }
        assert all(count == 10 for count in counts.values()), counts

    def test_every_anchor_has_a_digest_and_a_size(self, anchors) -> None:
        found, _ = anchors
        for anchor in found:
            assert len(anchor.sha256) == 16, anchor.pdf
            assert anchor.bytes > 1000, anchor.pdf

    def test_every_anchor_has_a_year_and_a_doi(self, anchors) -> None:
        found, _ = anchors
        for anchor in found:
            # The bibliography says a downloaded file may be an earlier
            # manuscript, so a 2023 PDF is legitimate; the point is that the
            # year is recorded and plausible, not that every paper is new.
            assert 2000 <= anchor.year <= 2026, (anchor.pdf, anchor.year)
            assert anchor.doi, anchor.pdf


class TestManifestFile:
    def test_the_committed_manifest_matches_the_corpus(self, anchors) -> None:
        found, _ = anchors
        assert MANIFEST.exists(), "run scripts/build_anchor_manifest.py --write"
        with open(MANIFEST, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(found)
        assert {row["pdf"] for row in rows} == {anchor.pdf for anchor in found}

    def test_every_manifest_path_still_exists(self) -> None:
        with open(MANIFEST, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                assert (PAPERS / row["pdf"]).exists(), row["pdf"]
