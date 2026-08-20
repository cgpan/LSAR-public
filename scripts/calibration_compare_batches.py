#!/usr/bin/env python
"""Compare two review batches of the SAME papers, paired by paper id.

Re-anchoring a venue after a prompt/template change raises an obvious
question: did scores move because the framing changed, or is this just
the reviewer's known test-retest noise (MAD 1.9 measured on EDM)? With
the same papers scored under both regimes, the PAIRED mean difference
answers it — per-paper noise largely cancels, while a systematic
framing shift does not.

Reports per-paper deltas, the paired mean/median difference, a paired
t-like signal (mean / standard error), the sign split, and both gate
statistics. Read-only: prints, never writes.

Usage:
    python scripts/calibration_compare_batches.py AERA_OPEN \\
        --old 20260806 --new 20260807
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"

#: The review templates ask for "3-5 bullet points" of strengths and of
#: weaknesses. Fewer than this followed the format but not the spec.
MIN_BULLETS_PER_SPEC = 3


def percentile_linear(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def review_stats(run_dir: Path) -> tuple[int, int, int]:
    """(n_strengths, n_weaknesses, review_chars) for a run, -1 if absent.

    Review COMPLETENESS is not a footnote to this comparison, it is the
    main confound: the J1 defect truncated reviews at the
    Strengths/Weaknesses boundary, and a batch run under a higher token
    cap surfaces more criticism per paper. A score delta between two
    batches means nothing until you know both reviews were complete.
    """
    rj = run_dir / "review.json"
    if not rj.exists():
        return (-1, -1, -1)
    try:
        r = json.loads(rj.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return (-1, -1, -1)
    rm = run_dir / "review.md"
    size = rm.stat().st_size if rm.exists() else len(r.get("raw_markdown") or "")
    return (len(r.get("strengths") or []), len(r.get("weaknesses") or []), size)


def collect(venue_slug: str, stamp: str) -> dict[str, tuple]:
    """paper_id -> (overall_score, recommendation, run_dir)."""
    out: dict[str, tuple] = {}
    for scores_path in sorted(OUTPUTS.rglob("scores.json")):
        name = scores_path.parent.name
        if not name.startswith(venue_slug.lower()):
            continue
        parts = name.split("_")
        if stamp not in parts:
            continue
        paper_id = next((p.upper() for p in parts if p.upper().startswith("EJ")), None)
        if paper_id is None:
            continue
        try:
            data = json.loads(scores_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        score = data.get("overall_score")
        if score is not None:
            # Later runs on the same date win (a retry supersedes) -
            # rglob is sorted, and the timestamp suffix sorts
            # lexicographically in time order, so the last wins.
            out[paper_id] = (float(score), data.get("recommendation"),
                             scores_path.parent)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("venue")
    ap.add_argument("--old", required=True, help="YYYYMMDD of the old batch")
    ap.add_argument("--new", required=True, help="YYYYMMDD of the new batch")
    args = ap.parse_args()

    old = collect(args.venue, args.old)
    new = collect(args.venue, args.new)
    shared = sorted(set(old) & set(new))
    if not shared:
        print("No paired papers found.")
        return 1

    print(f"{args.venue}: {len(shared)} paired papers "
          f"({args.old} -> {args.new})\n")
    print(f"  {'paper':<12} {'old':>5} {'new':>5} {'delta':>7}  "
          f"{'old s/w/KB':>13} {'new s/w/KB':>13}  note")
    deltas = []
    excluded = []
    thin: list = []
    for pid in shared:
        o, o_rec, o_dir = old[pid]
        n, n_rec, n_dir = new[pid]
        os_, ow, osz = review_stats(o_dir)
        ns_, nw, nsz = review_stats(n_dir)
        o_bad = os_ == 0 or ow == 0
        n_bad = ns_ == 0 or nw == 0
        # THIN, not degenerate: the review templates specify 3-5
        # weakness bullets, so a review with 1-2 followed the format but
        # not the spec. EJ1494732's old review had ONE weakness in
        # 4.4 KB where the corrected run produced four in 19 KB. This is
        # reported, NOT auto-excluded: the exclusion rule was fixed
        # before the batch ran, and narrowing it after seeing which
        # papers it catches would be choosing the result.
        o_thin = not o_bad and min(os_, ow) < MIN_BULLETS_PER_SPEC
        n_thin = not n_bad and min(ns_, nw) < MIN_BULLETS_PER_SPEC
        note = ""
        if o_bad or n_bad:
            note = "EXCLUDED (degenerate " + ("old" if o_bad else "new") + ")"
            excluded.append(pid)
        else:
            deltas.append(n - o)
            if o_thin or n_thin:
                thin.append((pid, n - o))
                note = "THIN " + ("old" if o_thin else "new") + " review; "
            if o_rec != n_rec:
                note += f"{o_rec} -> {n_rec}"
        print(f"  {pid:<12} {o:>5.1f} {n:>5.1f} {n - o:>+7.1f}  "
              f"{os_:>3}/{ow:<3}{osz // 1024:>5}K "
              f"{ns_:>3}/{nw:<3}{nsz // 1024:>5}K  {note}")
    if excluded:
        print(f"\n  {len(excluded)} pair(s) excluded from the statistics: "
              f"{', '.join(excluded)}")
        print("  (a truncated review lost its criticism and scores ~+0.8 "
              "high; averaging it in measures the defect, not the change)")
    if not deltas:
        print("\n  No comparable pairs.")
        return 1

    mean_d = statistics.mean(deltas)
    med_d = statistics.median(deltas)
    up = sum(1 for d in deltas if d > 0)
    down = sum(1 for d in deltas if d < 0)
    same = sum(1 for d in deltas if d == 0)
    print(f"\n  paired mean delta   : {mean_d:+.2f}")
    print(f"  paired median delta : {med_d:+.2f}")
    print(f"  direction           : {up} up / {down} down / {same} unchanged")
    if len(deltas) > 1:
        sd = statistics.stdev(deltas)
        se = sd / math.sqrt(len(deltas))
        print(f"  sd of deltas        : {sd:.2f}   (se {se:.2f})")
        if se > 0:
            t = mean_d / se
            print(f"  mean/se             : {t:+.2f}")
            print("  reading             : |mean/se| > ~2.2 at n=11 is a "
                  "systematic shift, not noise")

    if thin:
        robust = [d for pid, d in
                  ((p, dd) for p, dd in zip(
                      [x for x in shared if x not in excluded], deltas))
                  if pid not in {t[0] for t in thin}]
        print(f"\n  SENSITIVITY: {len(thin)} pair(s) have a THIN review on "
              f"one side ({', '.join(t[0] for t in thin)}).")
        if robust:
            print(f"  paired mean excluding them: "
                  f"{statistics.mean(robust):+.2f}  (n={len(robust)})")
        else:
            print("  no pairs remain after excluding them")
        print("  Reported both ways on purpose - the exclusion rule was set "
              "before the batch ran.")

    comparable = [p for p in shared if p not in excluded]
    old_scores = [old[p][0] for p in comparable]
    new_scores = [new[p][0] for p in comparable]
    print(f"\n  OLD gate: p25 {percentile_linear(old_scores, 25):.2f}  "
          f"median {statistics.median(old_scores):.2f}")
    print(f"  NEW gate: p25 {percentile_linear(new_scores, 25):.2f}  "
          f"median {statistics.median(new_scores):.2f}")

    for label, vals in (("OLD", old_scores), ("NEW", new_scores)):
        if len(vals) > 1:
            ties = len(vals) - len(set(vals))
            print(f"  {label} spread: sd {statistics.stdev(vals):.2f}  "
                  f"range {min(vals):.1f}-{max(vals):.1f}  tied scores: {ties}")
    print("  (a batch whose scores collapse toward ties yields a "
          "self-consistent gate that no longer DISCRIMINATES)")

    only_old = sorted(set(old) - set(new))
    only_new = sorted(set(new) - set(old))
    if only_old:
        print(f"\n  in OLD only: {', '.join(only_old)}")
    if only_new:
        print(f"  in NEW only: {', '.join(only_new)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
