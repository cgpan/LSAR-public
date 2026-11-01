#!/usr/bin/env python
"""Review anchor papers with the current reviewer, resumably.

Re-anchoring a venue means running the SAME reviewer that will score live
papers over that venue's published anchors, then taking percentiles. That is
~5 minutes and ~$0.23 per paper, so a 30-paper batch is hours of wall clock and
must survive interruption.

State lives in calibration/.reanchor_progress.json: pdf -> {venue, score,
output_dir, finished_at}. A paper already in the state file is skipped, so the
script can be killed and restarted freely. Each paper is reviewed in a
subprocess so one failure cannot take the batch down.

Usage:
    python scripts/batch_review_anchors.py --venues JEDM JLA AERA_Open
    python scripts/batch_review_anchors.py --venues JEDM --limit 1 --dry-run
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "calibration" / "journal_anchor_manifest.csv"
STATE = ROOT / "calibration" / ".reanchor_progress.json"
PAPERS = ROOT / "docs" / "journal_papers"

#: Manifest folder name -> configured venue key. The corpus uses
#: AERA_Open; LSAR configures AERA_OPEN. The first batch run lost ten
#: AERA anchors to this mismatch (they failed before any API call, so it
#: cost time rather than money).
VENUE_ALIAS = {"AERA_Open": "AERA_OPEN", "Psychometrika": "PSYCHOMETRIKA"}

def configured_venue(name: str) -> str:
    """The venue key LSAR actually knows, given a corpus folder name."""
    return VENUE_ALIAS.get(name, name)


OUTPUTS = ROOT / "outputs"


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {}


def save_state(state: dict) -> None:
    """Merge into whatever is on disk, then replace atomically.

    Two batches can run at once (one per venue group), and either can be
    killed and restarted, so a plain overwrite would drop another process's
    finished anchors. Read-merge-write plus os.replace keeps the file always
    parseable.
    """
    STATE.parent.mkdir(parents=True, exist_ok=True)
    merged = load_state()
    merged.update(state)
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(merged, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, STATE)


def newest_output_for(pdf: Path) -> Path | None:
    """The newest output directory whose name starts with the PDF's slug."""
    stem = pdf.stem.lower()[:50]
    candidates = sorted(
        (p for p in OUTPUTS.glob(f"{stem}*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def read_score(output_dir: Path) -> float | None:
    scores = output_dir / "scores.json"
    if not scores.exists():
        return None
    try:
        data = json.loads(scores.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = data.get("overall_score")
    return float(value) if value is not None else None


def review_one(pdf: Path, venue: str, timeout_s: int) -> tuple[bool, str]:
    started = time.time()
    proc = subprocess.run(
        [sys.executable, "scripts/run_review.py", str(pdf), "--venue",
         configured_venue(venue), "--force"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    elapsed = time.time() - started
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        return False, f"exit {proc.returncode} after {elapsed:.0f}s: {' | '.join(tail)}"
    return True, f"ok in {elapsed:.0f}s"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venues", nargs="+", default=["JEDM", "JLA", "AERA_Open"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8")))
    state = load_state()
    todo = [r for r in rows if r["venue"] in args.venues and r["pdf"] not in state]
    if args.limit:
        todo = todo[: args.limit]

    print(f"{len(todo)} anchor(s) to review across {', '.join(args.venues)}", flush=True)
    for index, row in enumerate(todo, 1):
        pdf = PAPERS / row["pdf"]
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        if args.dry_run:
            print(f"[{index}/{len(todo)}] {stamp} would review {row['venue']} {pdf.name}")
            continue
        print(f"[{index}/{len(todo)}] {stamp} reviewing {row['venue']} {pdf.name}", flush=True)
        try:
            ok, detail = review_one(pdf, row["venue"], args.timeout)
        except subprocess.TimeoutExpired:
            ok, detail = False, f"timeout after {args.timeout}s"
        output_dir = newest_output_for(pdf)
        score = read_score(output_dir) if output_dir else None
        print(f"    {'OK ' if ok else 'FAIL'} {detail} | score={score}", flush=True)
        if ok and score is not None:
            state[row["pdf"]] = {
                "venue": row["venue"],
                "score": score,
                "output_dir": str(output_dir.relative_to(ROOT)) if output_dir else "",
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
            save_state(state)
    print(f"done: {len(state)} anchor(s) in state", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
