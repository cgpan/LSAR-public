#!/usr/bin/env python
"""CLI entry point for LSAR single-paper review.

Usage:
    python scripts/run_review.py paper.pdf --venue EDM
    python scripts/run_review.py paper.pdf --venue auto --verbose
    python scripts/run_review.py paper.pdf --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _configured_venues(config_path: Path | None) -> set[str]:
    """Venue names declared in the config's `venues` block.

    Returns an empty set if the config cannot be read, so a malformed or
    missing config produces the pipeline's own error rather than a
    confusing one from argument validation.
    """
    import yaml

    path = config_path or (PROJECT_ROOT / "config.yaml")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return set()
    return {
        entry["name"]
        for entry in data.get("venues", [])
        if isinstance(entry, dict) and entry.get("name")
    }


def main() -> None:
    """Parse arguments and run the LSAR pipeline."""
    parser = argparse.ArgumentParser(
        description="LSAR — Learning Science Auto-Reviewer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/run_review.py paper.pdf --venue EDM\n"
            "  python scripts/run_review.py paper.pdf --venue auto -v\n"
            "  python scripts/run_review.py paper.pdf --force\n"
        ),
    )
    parser.add_argument(
        "pdf_path",
        type=Path,
        help="Path to the paper PDF file",
    )
    parser.add_argument(
        "--venue",
        default="auto",
        help=(
            "Target venue, or 'auto' to detect (default: auto). Valid names "
            "come from the `venues` block of the config file, so a venue you "
            "add there is immediately selectable here."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.yaml (default: auto-detect from project root)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Custom output directory (default: outputs/<paper_id>/)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run all stages, ignoring cached intermediate outputs",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging",
    )

    args = parser.parse_args()

    # Validate PDF exists
    if not args.pdf_path.exists():
        print(f"Error: PDF file not found: {args.pdf_path}", file=sys.stderr)
        sys.exit(1)

    # Set log level
    if args.verbose:
        import os

        os.environ["LSAR_LOG_LEVEL"] = "DEBUG"

    # Import after setting log level
    from lsar.pipeline import LSARPipeline
    from lsar.stage5_scoring import ScoringFailedError

    venue = None if args.venue == "auto" else args.venue

    # Validate against the config rather than an argparse `choices` list.
    # That list was hardcoded to the four original conferences and never
    # updated, so eight venues registered in config.yaml -- every journal,
    # including all three with calibrated thresholds -- were rejected here
    # even though the classifier could load them. Reading the config means
    # adding a venue in one place is enough.
    if venue is not None:
        known = _configured_venues(args.config)
        if known and venue not in known:
            print(
                f"Error: unknown venue {venue!r}.\n"
                f"Configured venues: {', '.join(sorted(known))}\n"
                "Use --venue auto to detect, or add the venue to the "
                "`venues` block of your config.",
                file=sys.stderr,
            )
            sys.exit(2)

    try:
        pipeline = LSARPipeline(config_path=args.config)
        report_md, report_json = pipeline.run(
            pdf_path=args.pdf_path,
            venue=venue,
            force=args.force,
            output_dir=args.output_dir,
        )

        # Print summary
        overall = report_json.get("scores", {}).get("overall_score", "N/A")
        recommendation = report_json.get("scores", {}).get("recommendation", "N/A")
        print("\nReview complete!")
        print(f"  Overall score: {overall}")
        print(f"  Recommendation: {recommendation}")
        print("  Full report saved to the output directory.")

    except ScoringFailedError as e:
        # Not "unexpected": the review exists, it just has no score.
        print(f"Review not scored: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        if args.verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
