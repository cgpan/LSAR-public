#!/usr/bin/env python
"""Arc L (pilot) — calibrate LSAR against the anchor corpus.

Consumes the per-paper scores.json files produced by batch_review.py
over Papers/calibration_anchors/ and produces:

1. Per-dimension score distributions by stratum (full vs short).
2. Percentile-based gate proposal: pass thresholds at the P25 of the
   FULL-paper stratum per dimension + overall (the roadmap's
   "pass if >= 25th percentile of accepted papers" rule).
3. Strata-separation check: full-paper median must exceed short-paper
   median overall (a weak validity probe for the pilot corpus size).
4. Test-retest reliability when second-pass scores exist (run
   batch_review again on the retest subset into outputs/ with
   --force): per-dimension mean absolute difference + overall ICC-like
   consistency (Pearson r on overall scores).

Replaces the top-level (EDM conference) gate in
calibration/anchors_edm.yaml with the proposal and prints a
human-readable report to stdout. Every other key in that file is kept
as it was -- above all ``venues:``, the journal thresholds (JEDM, JLA,
AERA Open) that EDM-ARS's review gate and LSAR's prompt builder read.
This script used to dump the proposal over the whole file, which
deleted them. To re-anchor one of those journals, use
calibration_reanchor_venue.py instead.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
ANCHORS = ROOT / "Papers" / "calibration_anchors"
OUTPUTS = ROOT / "outputs"
ANCHORS_PATH = ROOT / "calibration" / "anchors_edm.yaml"

#: The top-level keys this script computes: the EDM conference gate.
#: They are replaced as a set, so a key the new run does not produce
#: (test-retest numbers from an earlier corpus, say) does not survive
#: next to anchors it was never measured on.
EDM_GATE_KEYS = (
    "per_dimension_p25_full",
    "n_anchors",
    "overall_p25_full",
    "overall_median_full",
    "overall_median_short",
    "strata_separation_ok",
    "test_retest_pairs",
    "test_retest_overall_mad",
)


def _find_scores() -> list[dict]:
    """Collect scores.json files for anchor papers from outputs/."""
    manifest = {}
    import csv

    with open(ANCHORS / "manifest.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            slug = Path(row["pdf_path"]).stem
            manifest[slug] = row["stratum"]
    found = []
    for scores_path in OUTPUTS.rglob("scores.json"):
        # associate by slug substring in the run directory name
        run_name = scores_path.parent.name + " " + scores_path.parent.parent.name
        for slug, stratum in manifest.items():
            if slug in run_name:
                with open(scores_path, encoding="utf-8") as fh:
                    data = json.load(fh)
                found.append(
                    {
                        "slug": slug,
                        "stratum": stratum,
                        "overall": data.get("overall_score"),
                        "dimensions": {
                            d["name"]: d["score"] for d in data.get("dimensions", [])
                        },
                        "path": str(scores_path),
                    }
                )
                break
    # Deduplicate slug keeping FIRST (pass 1); extra passes -> retest list
    first: dict[str, dict] = {}
    retest: list[dict] = []
    for entry in sorted(found, key=lambda e: e["path"]):
        if entry["slug"] in first:
            retest.append(entry)
        else:
            first[entry["slug"]] = entry
    return list(first.values()), retest  # type: ignore[return-value]


def merge_edm_gate(proposal: dict, existing: dict) -> dict:
    """The anchor file with its EDM gate replaced by ``proposal``.

    Keys outside :data:`EDM_GATE_KEYS` -- ``venues:`` and anything
    added later -- are carried over unchanged, after the gate.
    """
    merged = dict(proposal)
    for key, value in (existing or {}).items():
        if key not in EDM_GATE_KEYS and key not in merged:
            merged[key] = value
    return merged


def _pctl(values: list[float], q: float) -> float:
    values = sorted(values)
    idx = max(0, min(len(values) - 1, int(q * (len(values) - 1))))
    return float(values[idx])


def main() -> None:
    primary, retest = _find_scores()
    if len(primary) < 6:
        print(f"Only {len(primary)} anchor reviews found — run the batch first.")
        sys.exit(1)

    dims = sorted({d for e in primary for d in e["dimensions"]})
    full = [e for e in primary if e["stratum"] == "full"]
    short = [e for e in primary if e["stratum"] == "short"]

    print(f"anchors reviewed: {len(primary)} (full={len(full)}, short={len(short)})")
    proposal: dict = {"per_dimension_p25_full": {}, "n_anchors": len(primary)}
    for d in dims:
        fvals = [e["dimensions"][d] for e in full if d in e["dimensions"]]
        svals = [e["dimensions"][d] for e in short if d in e["dimensions"]]
        p25 = _pctl(fvals, 0.25) if fvals else None
        proposal["per_dimension_p25_full"][d] = p25
        print(
            f"  {d:38s} full median={statistics.median(fvals) if fvals else '-'} "
            f"short median={statistics.median(svals) if svals else '-'} "
            f"P25(full)={p25}"
        )
    overall_full = [e["overall"] for e in full if e["overall"] is not None]
    overall_short = [e["overall"] for e in short if e["overall"] is not None]
    proposal["overall_p25_full"] = _pctl(overall_full, 0.25)
    proposal["overall_median_full"] = statistics.median(overall_full)
    proposal["overall_median_short"] = (
        statistics.median(overall_short) if overall_short else None
    )
    proposal["strata_separation_ok"] = bool(
        overall_short
        and statistics.median(overall_full) >= statistics.median(overall_short)
    )
    print(
        f"overall: full median={proposal['overall_median_full']} "
        f"short median={proposal['overall_median_short']} "
        f"P25(full)={proposal['overall_p25_full']} "
        f"separation_ok={proposal['strata_separation_ok']}"
    )

    if retest:
        pairs = []
        by_slug = {e["slug"]: e for e in primary}
        for r in retest:
            p = by_slug.get(r["slug"])
            if p and p["overall"] is not None and r["overall"] is not None:
                pairs.append((p["overall"], r["overall"]))
        if pairs:
            mad = statistics.mean(abs(a - b) for a, b in pairs)
            proposal["test_retest_pairs"] = len(pairs)
            proposal["test_retest_overall_mad"] = round(mad, 3)
            print(f"test-retest: {len(pairs)} pairs, overall MAD={mad:.3f}")

    existing: dict = {}
    if ANCHORS_PATH.exists():
        existing = yaml.safe_load(ANCHORS_PATH.read_text(encoding="utf-8")) or {}
    merged = merge_edm_gate(proposal, existing)
    ANCHORS_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Same dump settings as calibration_reanchor_venue.py, so the two
    # scripts do not reformat each other's blocks.
    ANCHORS_PATH.write_text(
        yaml.safe_dump(merged, sort_keys=False, allow_unicode=False, width=100),
        encoding="utf-8",
    )
    kept = [k for k in merged if k not in proposal]
    print(
        f"EDM gate written: {ANCHORS_PATH}"
        + (f" (kept unchanged: {', '.join(kept)})" if kept else "")
    )


if __name__ == "__main__":
    main()
