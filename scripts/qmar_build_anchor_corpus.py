#!/usr/bin/env python3
"""Assemble Two-Sided Contrastive Anchor Corpus for QMAR v2.0.0 (`M3`).

Builds a pure 7-bit ASCII anchor manifest (`calibration/wave1_flagship_anchors_manifest.yaml`)
across the 6 Flagship Priority Venues (or any specified subset of the 20 QMARS venues),
combining verified open-access published positive articles (`positive`) with 3 lower comparison
strata (`neg_na` unpublished manuscripts, identity withheld; `neg_nb` controlled fatal-flaw
perturbations; `neg_nc` polished AI-slop decoys).

Raw PDF files remain strictly gitignored under `calibration/corpus_pdfs/` and
`calibration/negative_strata/raw_pdfs/`; only 7-bit ASCII metadata and SHA-256 digests are tracked,
and neither an identifier nor a digest is tracked for `neg_na` manuscripts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qmar.calibration.corpus_builder import (  # noqa: E402
    VENUE_CORPUS_SPECS,
    AnchorManifestEntry,
    build_ai_slop_decoys_nc,
    build_perturbed_negatives_nb,
    fetch_naturalistic_negative_na,
    fetch_positive_anchors_for_venue,
)
from qmar.env import get_qmar_env  # noqa: E402

WAVE1_FLAGSHIP_VENUES: tuple[str, ...] = (
    "PSYCHOLOGICAL_BULLETIN",
    "RESEARCH_SYNTHESIS_METHODS",
    "REVIEW_OF_EDUCATIONAL_RESEARCH",
    "PSYCHOLOGICAL_METHODS",
    "JEBS",
    "AERA_OPEN",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--venues",
        nargs="+",
        default=list(WAVE1_FLAGSHIP_VENUES),
        help="Target venue keys (default: 6 flagship priority venues across all 3 tracks)",
    )
    parser.add_argument("--positives-per-venue", type=int, default=6)
    parser.add_argument("--na-per-venue", type=int, default=1)
    parser.add_argument("--nb-per-venue", type=int, default=2)
    parser.add_argument("--nc-per-venue", type=int, default=1)
    parser.add_argument(
        "--out",
        default="calibration/wave1_flagship_anchors_manifest.yaml",
        help="Output YAML manifest path (relative to repo root)",
    )
    args = parser.parse_args()

    contact = get_qmar_env("QMAR_CONTACT", default="qmar@example.com") or "qmar@example.com"
    all_entries: list[AnchorManifestEntry] = []
    summary_by_venue: dict[str, dict[str, int]] = {}

    for v in args.venues:
        v_key = v.strip().upper()
        if v_key not in VENUE_CORPUS_SPECS:
            print(f"ERROR: venue {v_key} not in VENUE_CORPUS_SPECS", file=sys.stderr)
            return 1
        print(f"[{v_key}] Fetching {args.positives_per_venue} published positive OA anchors...")
        pos = fetch_positive_anchors_for_venue(
            REPO_ROOT, v_key, target_count=args.positives_per_venue, contact=contact
        )
        print(f"[{v_key}]   -> collected {len(pos)} positive PDFs")

        print(f"[{v_key}] Fetching {args.na_per_venue} N-A unpublished manuscripts...")
        na = fetch_naturalistic_negative_na(
            REPO_ROOT, v_key, count=args.na_per_venue, contact=contact
        )
        # If network rate-limited on OpenAlex preprint PDFs, add an extra distinct N-B perturbation
        extra_nb = max(0, args.na_per_venue - len(na))
        nb = build_perturbed_negatives_nb(REPO_ROOT, v_key, pos, count=args.nb_per_venue + extra_nb)
        nc = build_ai_slop_decoys_nc(REPO_ROOT, v_key, count=args.nc_per_venue)

        v_items = pos + na + nb + nc
        all_entries.extend(v_items)
        summary_by_venue[v_key] = {
            "positive": len(pos),
            "neg_na": len(na),
            "neg_nb": len(nb),
            "neg_nc": len(nc),
            "total": len(v_items),
        }
        print(f"[{v_key}]   -> summary: {summary_by_venue[v_key]}")

    manifest = {
        "schema_version": "qmar-two-sided-anchor-manifest/v2.0.0",
        "venues_included": [v.upper() for v in args.venues],
        "n_total_anchors": len(all_entries),
        "summary_by_venue": summary_by_venue,
        "anchors": [e.to_dict() for e in all_entries],
    }
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_text = yaml.safe_dump(manifest, sort_keys=False, allow_unicode=False, width=100)
    # Enforce pure 7-bit ASCII
    yaml_text.encode("ascii")
    out_path.write_text(yaml_text, encoding="utf-8")
    print(f"\nWrote {len(all_entries)} two-sided anchors to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
