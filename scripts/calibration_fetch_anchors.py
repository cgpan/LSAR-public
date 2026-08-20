#!/usr/bin/env python
"""Arc L (pilot) — fetch the EDM-2024 anchor corpus from Zenodo.

16 open-access proceedings papers (10 full / 6 short) selected in the
EDM-ARS Arc L investigation. Downloads PDFs via the Zenodo API into
Papers/calibration_anchors/{full,short}/ and writes manifest.csv for
scripts/batch_review.py.
"""
from __future__ import annotations

import csv
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Papers" / "calibration_anchors"

ANCHORS: list[tuple[str, str, str]] = [  # (stratum, zenodo_id, slug)
    ("full", "12729766", "disto_distractors"),
    ("full", "12729768", "bkt_parametric_constraints"),
    ("full", "12729770", "gre_test_optional"),
    ("full", "12729772", "grading_probabilistic_programs"),
    ("full", "12729774", "learning_curves_programming"),
    ("full", "12729776", "llm_judgments_content"),
    ("full", "12729778", "chatgpt_cs1_codegen"),
    ("full", "12729782", "contrastive_mwp_solver"),
    ("full", "12729784", "gpt_vs_llama2_writing"),
    ("full", "12729786", "dialog_acts_peer_tutoring"),
    ("short", "12729810", "fairness_dropout_prediction"),
    ("short", "12729814", "phone_use_programming"),
    ("short", "12729816", "open_science_edm"),
    ("short", "12729820", "dkt_interpretability"),
    ("short", "12729822", "theory_building_dbr"),
    ("short", "12729824", "drl_pedagogical_policy"),
]


def fetch_one(stratum: str, zid: str, slug: str) -> Path | None:
    api = f"https://zenodo.org/api/records/{zid}"
    try:
        with urllib.request.urlopen(api, timeout=60) as resp:
            record = json.load(resp)
        pdfs = [
            f for f in record.get("files", [])
            if f.get("key", "").lower().endswith(".pdf")
        ]
        if not pdfs:
            print(f"  {zid}: no PDF in record", file=sys.stderr)
            return None
        url = pdfs[0]["links"]["self"]
        dest = OUT / stratum / f"{slug}.pdf"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"  {slug}: already present")
            return dest
        urllib.request.urlretrieve(url, dest)
        print(f"  {slug}: {dest.stat().st_size // 1024} KB")
        return dest
    except Exception as exc:  # keep fetching the rest
        print(f"  {zid} ({slug}): FAILED — {exc}", file=sys.stderr)
        return None


def main() -> None:
    rows = []
    for stratum, zid, slug in ANCHORS:
        dest = fetch_one(stratum, zid, slug)
        if dest is not None:
            rows.append({"pdf_path": str(dest), "venue": "EDM", "stratum": stratum})
    manifest = OUT / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["pdf_path", "venue", "stratum"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)}/{len(ANCHORS)} anchors fetched; manifest: {manifest}")


if __name__ == "__main__":
    main()
