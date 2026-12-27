"""Unpublished manuscripts used for calibration must stay anonymous in tracked files."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from qmar.calibration import corpus_builder as cb

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "calibration" / "wave1_flagship_anchors_manifest.yaml"


def test_public_manifest_does_not_identify_unpublished_manuscripts() -> None:
    rows = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))["anchors"]
    neg_na = [r for r in rows if r["stratum"] == "neg_na"]
    assert len(neg_na) == 6
    for row in neg_na:
        idx = row["anchor_id"].rsplit("_", 1)[1]
        assert row["doi_or_identifier"] == cb.NEG_NA_WITHHELD
        assert row["sha256"] == cb.NEG_NA_WITHHELD
        assert row["source_type"] == cb.NEG_NA_SOURCE_TYPE
        assert row["note"] == cb.NEG_NA_NOTE
        assert Path(row["pdf_path"]).name == f"NA_{idx}.pdf"


def test_builder_keeps_the_identity_in_the_private_index_only(tmp_path: Path, monkeypatch) -> None:
    venue = "PSYCHOLOGICAL_BULLETIN"
    folder = tmp_path / "calibration" / "negative_strata" / "raw_pdfs" / venue
    folder.mkdir(parents=True)
    cached = folder / "NA_01_W1234567890.pdf"
    cached.write_bytes(b"%PDF-1.4 stand-in")
    digest = hashlib.sha256(cached.read_bytes()).hexdigest()
    monkeypatch.setattr(cb, "_validate_downloaded_pdf", lambda *_a, **_k: 12)

    rows = cb.fetch_naturalistic_negative_na(tmp_path, venue, count=1)
    assert len(rows) == 1
    public = yaml.safe_dump(rows[0].to_dict())
    assert "W1234567890" not in public and digest not in public
    assert (tmp_path / rows[0].pdf_path).is_file() and not cached.exists()

    index_path = tmp_path / cb.NEG_NA_PRIVATE_INDEX
    index = yaml.safe_load(index_path.read_text(encoding="utf-8"))
    assert index[f"{venue}_NA_01"] == {"identifier": "NA_01_W1234567890", "sha256": digest}

    # A second build sees only the neutral file name and must not lose the identifier.
    cb.fetch_naturalistic_negative_na(tmp_path, venue, count=1)
    assert yaml.safe_load(index_path.read_text(encoding="utf-8")) == index


def test_private_index_is_gitignored() -> None:
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "calibration/negative_strata/raw_pdfs/" in ignored
    assert cb.NEG_NA_PRIVATE_INDEX.startswith("calibration/negative_strata/raw_pdfs/")
