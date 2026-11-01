#!/usr/bin/env python
"""Re-anchor a venue from the anchor batch's own state file.

calibration_reanchor_venue.py scans outputs/ for run directories NAMED after the
venue, which is how the 2026-07 calibration batches were stored. The journal
anchor corpus is different: each paper is reviewed on its own and the run
directory is named after the PAPER, so that scan finds nothing.

batch_review_anchors.py already records venue and score per anchor in
calibration/.reanchor_progress.json, so this script reads that instead, applies
the same degenerate-review filter, and computes the same linear-interpolation
percentiles by importing them -- one definition of a threshold, not two.

Usage:
    python scripts/reanchor_from_batch.py JEDM --reason "sonnet reviewer"
    python scripts/reanchor_from_batch.py JEDM --reason "..." --write
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration_reanchor_venue import (  # noqa: E402
    ANCHORS_PATH,
    percentile_linear,
    review_health_problem,
)

from batch_review_anchors import configured_venue  # noqa: E402

STATE = ROOT / "calibration" / ".reanchor_progress.json"


def usable_scores(state: dict, venue: str) -> tuple[list[float], list[str]]:
    """Scores for a venue, with the reasons any anchor was dropped."""
    scores: list[float] = []
    rejected: list[str] = []
    for pdf, record in sorted(state.items()):
        # State records the CORPUS folder name (AERA_Open); callers use the
        # configured key (AERA_OPEN). Normalise both sides, or a venue looks empty.
        if configured_venue(str(record.get("venue"))) != configured_venue(venue):
            continue
        run_dir = ROOT / str(record.get("output_dir") or "")
        problem = review_health_problem(run_dir) if run_dir.is_dir() else "no run dir"
        if problem:
            rejected.append(f"{pdf}: {problem}")
            continue
        scores.append(float(record["score"]))
    return scores, rejected


def summarise(scores: list[float]) -> dict:
    return {
        "p25": round(percentile_linear(scores, 25), 4),
        "median": round(percentile_linear(scores, 50), 4),
        "n_anchors": len(scores),
        "scores": sorted(scores),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("venue", help="Venue key, e.g. JEDM")
    parser.add_argument("--reason", required=True, help="What changed, recorded as provenance")
    parser.add_argument("--min-anchors", type=int, default=8)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)

    if not STATE.exists():
        print("no anchor batch state: run scripts/batch_review_anchors.py first", file=sys.stderr)
        return 1
    state = json.loads(STATE.read_text(encoding="utf-8"))
    scores, rejected = usable_scores(state, args.venue)
    if rejected:
        print(f"{len(rejected)} anchor(s) rejected:")
        for line in rejected[:10]:
            print(f"  {line}")
    if len(scores) < args.min_anchors:
        print(
            f"only {len(scores)} usable anchor(s) for {args.venue}; "
            f"refusing to compute a threshold below {args.min_anchors}",
            file=sys.stderr,
        )
        return 2

    new = summarise(scores)
    anchors = yaml.safe_load(ANCHORS_PATH.read_text(encoding="utf-8")) or {}
    old = (anchors.get("venues") or {}).get(args.venue) or {}
    print(f"{args.venue}: n={new['n_anchors']}")
    print(f"  old p25 {old.get('p25')} -> new p25 {new['p25']}")
    print(f"  old med {old.get('median')} -> new med {new['median']}")
    print(f"  spread: {statistics.pstdev(scores):.3f} sd, {new['scores'][0]}..{new['scores'][-1]}")

    if args.write:
        anchors.setdefault("venues", {})[args.venue] = {
            **new,
            "anchor_source": "docs/journal_papers (owner-supplied corpus, 2026-10-31)",
            "reason": args.reason,
            "reviewer": "claude-sonnet-5-5",
            "weights_version": f"VENUE_WEIGHTS {args.venue} 2026-10-31",
        }
        ANCHORS_PATH.write_text(
            yaml.safe_dump(anchors, sort_keys=False), encoding="utf-8"
        )
        print(f"wrote {ANCHORS_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
