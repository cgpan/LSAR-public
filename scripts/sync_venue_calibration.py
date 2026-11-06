#!/usr/bin/env python
"""Copy each venue's calibration block from the anchor corpus into its criteria.

The anchor corpus is canonical and venue_criteria/*.yaml is its mirror; a mirror
nobody updates is what produced the 2026 drift where JEDM was calibrated in one
file and advisory in the other. This script makes the mirror mechanical.

It rewrites ONLY the calibration block, so weights, topics and review process
survive untouched, and it refuses to sync a venue with fewer than --min-anchors
anchors -- a threshold computed from three papers is not a threshold.

Usage:
    python scripts/sync_venue_calibration.py JEDM AERA_OPEN [--write]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
ANCHORS = ROOT / "calibration" / "anchors_edm.yaml"

#: venue key in the anchor file -> venue_criteria stem
STEMS = {
    "EDM": "edm_2026",
    "JEDM": "jedm_2026",
    "JLA": "jla_2026",
    "AERA_OPEN": "aera_open_2026",
    "JEBS": "jebs_2026",
    "JEM": "jem_2026",
    "JREE": "jree_2026",
    "MBR": "mbr_2026",
    "PSYCHOMETRIKA": "psychometrika_2026",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("venues", nargs="+")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--min-anchors", type=int, default=8)
    args = parser.parse_args(argv)

    anchors = yaml.safe_load(ANCHORS.read_text(encoding="utf-8")) or {}
    venues = anchors.get("venues") or {}
    failures = 0
    for venue in args.venues:
        stem = STEMS.get(venue)
        if stem is None:
            print(f"unknown venue {venue}", file=sys.stderr)
            failures += 1
            continue
        block = venues.get(venue)
        if not block:
            print(f"{venue}: no anchor block", file=sys.stderr)
            failures += 1
            continue
        n = int(block.get("n_anchors") or 0)
        if n < args.min_anchors:
            print(f"{venue}: only {n} anchors, below {args.min_anchors}", file=sys.stderr)
            failures += 1
            continue
        path = ROOT / "venue_criteria" / f"{stem}.yaml"
        criteria = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        criteria["calibration"] = {
            "calibrated": True,
            "n_anchors": n,
            "p25": block["p25"],
            "median": block["median"],
            "scores": block.get("scores"),
            "anchor_source": block.get("anchor_source"),
            "reviewer": block.get("reviewer"),
            "weights_version": block.get("weights_version"),
            "canonical_source": f"calibration/anchors_edm.yaml -> venues.{venue}",
            "note": (
                "P25 of published anchor papers reviewed by "
                f"{block.get('reviewer')}; recomputed " + str(block.get("reason", ""))
            ),
        }
        # Phase 1j: the pipeline a threshold was computed on decides whether
        # it applies to a review (lsar.pipeline.reviewer_record reads it from
        # this mirror), so it is copied whenever the corpus records it.
        for optional in ("pipeline", "reviews_per_anchor", "p25_ci95"):
            if block.get(optional) is not None:
                criteria["calibration"][optional] = block[optional]
        print(f"{venue} -> {stem}.yaml: p25 {block['p25']}, median {block['median']}, n {n}")
        if args.write:
            path.write_text(yaml.safe_dump(criteria, sort_keys=False), encoding="utf-8")
    if args.write:
        print("written")
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
