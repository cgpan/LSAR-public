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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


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
        choices=["AIED", "EDM", "L@S", "LAK", "auto"],
        default="auto",
        help="Target venue (default: auto-detect)",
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

    venue = None if args.venue == "auto" else args.venue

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
