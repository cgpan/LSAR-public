#!/usr/bin/env python
"""Re-anchor ONE venue's calibrated gate from a fresh review batch.

Why this exists separately from ``calibration_analyze.py``: that script
is EDM-conference-specific (it reads the strata manifest under
Papers/calibration_anchors/) and it REWRITES calibration/anchors_edm.yaml
wholesale. Running it to re-anchor a journal would silently destroy the
EDM/JEDM/JLA blocks. This script surgically replaces a single
``venues.<VENUE>`` block and leaves every other byte of the file alone.

When to use it: any time a change alters what the reviewer SEES for a
calibrated venue — a new review template, new scoring anchors, a changed
system prompt, a different reviewer model. A calibrated threshold is only
meaningful against anchors reviewed under the same conditions, so the
template change and the re-anchor ship together.

Percentile method is pinned to numpy's linear interpolation, matching how
the superseded thresholds were computed (verified: the 2026-07-11
AERA_OPEN scores reproduce p25 7.3 / median 7.9 exactly).

Usage:
    python scripts/calibration_reanchor_venue.py AERA_OPEN \\
        --since 20260807 --reason "aera_open_template.md (I4)" [--write]

Without --write it prints the comparison and changes nothing.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import date
from pathlib import Path
from typing import Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
ANCHORS_PATH = ROOT / "calibration" / "anchors_edm.yaml"


def percentile_linear(values: list[float], pct: float) -> float:
    """numpy-compatible linear-interpolation percentile, without numpy."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def collect_scores(
    venue_slug: str, since: str, excluded: set[str]
) -> list[tuple[str, float, Optional[str]]]:
    """Collect (run_dir, overall_score, paper_id) for a venue's runs.

    ``since`` is a YYYYMMDD string compared against the timestamp in the
    run directory name, so an old batch for the same venue cannot leak
    into a fresh calibration.
    """
    found: list[tuple[str, float, Optional[str]]] = []
    for scores_path in sorted(OUTPUTS.rglob("scores.json")):
        run_dir = scores_path.parent
        name = run_dir.name
        if not name.startswith(venue_slug.lower()):
            continue
        parts = name.split("_")
        stamp = next((p for p in parts if len(p) == 8 and p.isdigit()), None)
        if stamp is None or stamp < since:
            continue
        paper_id = next(
            (p for p in parts if p.upper().startswith("EJ")), None
        )
        if paper_id and paper_id.upper() in {e.upper() for e in excluded}:
            print(f"  SKIP (excluded anchor): {name}")
            continue
        try:
            data = json.loads(scores_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"  SKIP (unreadable): {name}: {exc}")
            continue
        overall = data.get("overall_score")
        if overall is None:
            print(f"  SKIP (no overall_score): {name}")
            continue
        # J1: a review that lost its weaknesses scores ~0.8 too high.
        # Such runs silently entered published anchor sets (5 of 10 JLA
        # anchors). An anchor set is a measuring instrument — a
        # degenerate review in it moves the gate for every future paper.
        problem = review_health_problem(run_dir)
        if problem:
            print(f"  SKIP (degenerate review - {problem}): {name}")
            continue
        found.append((name, float(overall), paper_id))
    return found


def review_health_problem(run_dir: Path) -> Optional[str]:
    """Return a reason string when a run's review is unusable, else None."""
    review_path = run_dir / "review.json"
    if not review_path.exists():
        return "no review.json"
    try:
        review = json.loads(review_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return "unreadable review.json"
    if not (review.get("strengths") or []):
        return "0 strengths"
    if not (review.get("weaknesses") or []):
        return "0 weaknesses"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("venue", help="Venue key, e.g. AERA_OPEN")
    parser.add_argument(
        "--since",
        required=True,
        help="YYYYMMDD; only runs stamped on/after this date are used",
    )
    parser.add_argument(
        "--reason", required=True, help="What changed, recorded as provenance"
    )
    parser.add_argument(
        "--expect",
        type=int,
        default=None,
        help="Expected anchor count; mismatch aborts (partial batch guard)",
    )
    parser.add_argument(
        "--write", action="store_true", help="Apply the update (default: dry run)"
    )
    args = parser.parse_args()

    anchors = yaml.safe_load(ANCHORS_PATH.read_text(encoding="utf-8")) or {}
    venues = anchors.get("venues") or {}
    old = venues.get(args.venue)
    if old is None:
        print(f"ERROR: {args.venue} has no existing block in {ANCHORS_PATH}")
        return 1
    excluded = set((old.get("excluded") or {}).keys())
    excluded_ids = {e.split("_")[-1].upper() for e in excluded}

    print(f"Collecting {args.venue} runs stamped >= {args.since} ...")
    rows = collect_scores(args.venue, args.since, excluded_ids)
    scores = sorted(round(s, 2) for _, s, _ in rows)
    if not scores:
        print("ERROR: no scores found; nothing to do.")
        return 1
    if args.expect is not None and len(scores) != args.expect:
        print(
            f"ERROR: found {len(scores)} anchors, expected {args.expect}. "
            "Refusing to re-anchor on a partial batch."
        )
        for name, s, _ in rows:
            print(f"   {s:>5}  {name}")
        return 2

    new_p25 = round(percentile_linear(scores, 25), 2)
    new_median = round(statistics.median(scores), 2)

    print(f"\n  n = {len(scores)}")
    for name, s, _ in sorted(rows, key=lambda r: r[1]):
        print(f"   {s:>5}  {name}")
    print(f"\n  OLD: p25 {old.get('p25')}  median {old.get('median')}  "
          f"n {old.get('n_anchors')}  (reviewed {old.get('reviewed')})")
    print(f"  NEW: p25 {new_p25}  median {new_median}  n {len(scores)}")
    delta = new_p25 - float(old.get("p25", 0))
    print(f"  delta p25: {delta:+.2f}")

    if not args.write:
        print("\n(dry run - pass --write to apply)")
        return 0

    superseded = {
        "p25": old.get("p25"),
        "median": old.get("median"),
        "n_anchors": old.get("n_anchors"),
        "reviewed": old.get("reviewed"),
        "scores": old.get("scores"),
        "why_superseded": args.reason,
    }
    history = list(old.get("superseded") or [])
    history.append(superseded)

    updated = dict(old)
    updated.update(
        {
            "p25": new_p25,
            "median": new_median,
            "n_anchors": len(scores),
            "scores": scores,
            "reviewed": date.today().isoformat(),
            "review_conditions": args.reason,
            "superseded": history,
        }
    )
    venues[args.venue] = updated
    anchors["venues"] = venues
    ANCHORS_PATH.write_text(
        yaml.safe_dump(anchors, sort_keys=False, allow_unicode=False, width=100),
        encoding="utf-8",
    )
    print(f"\nWROTE {ANCHORS_PATH} (venues.{args.venue} only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
