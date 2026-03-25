#!/usr/bin/env python
"""Batch mode: review multiple papers sequentially.

Usage:
    python scripts/batch_review.py ./papers/          # all PDFs in directory
    python scripts/batch_review.py manifest.csv       # from CSV file
    python scripts/batch_review.py ./papers/ --venue EDM
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    """Parse arguments and run batch reviews."""
    parser = argparse.ArgumentParser(
        description="LSAR Batch Review — review multiple papers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Directory of PDFs or CSV file (columns: pdf_path, venue)",
    )
    parser.add_argument(
        "--venue",
        default="auto",
        help="Default venue for all papers (default: auto)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run all stages for each paper",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging",
    )

    args = parser.parse_args()

    if args.verbose:
        import os

        os.environ["LSAR_LOG_LEVEL"] = "DEBUG"

    from lsar.pipeline import LSARPipeline
    from lsar.utils.logger import get_logger

    logger = get_logger("lsar.batch")

    # Collect papers to review
    papers: list[tuple[Path, str]] = []

    if args.input.is_dir():
        for pdf in sorted(args.input.glob("*.pdf")):
            papers.append((pdf, args.venue))
        logger.info("Found %d PDFs in %s", len(papers), args.input)
    elif args.input.suffix == ".csv":
        papers = _read_csv(args.input, default_venue=args.venue)
        logger.info("Loaded %d papers from %s", len(papers), args.input)
    else:
        print(
            f"Error: Input must be a directory of PDFs or a CSV file: {args.input}", file=sys.stderr
        )
        sys.exit(1)

    if not papers:
        print("No papers found to review.")
        sys.exit(0)

    # Initialize pipeline once
    pipeline = LSARPipeline(config_path=args.config)

    # Process papers
    results: list[dict] = []
    for i, (pdf_path, venue) in enumerate(papers):
        print(f"\n{'=' * 60}")
        print(f"[{i + 1}/{len(papers)}] Reviewing: {pdf_path.name}")
        print(f"{'=' * 60}")

        venue_arg = None if venue == "auto" else venue

        try:
            report_md, report_json = pipeline.run(
                pdf_path=pdf_path,
                venue=venue_arg,
                force=args.force,
            )
            overall = report_json.get("scores", {}).get("overall_score", "N/A")
            recommendation = report_json.get("scores", {}).get("recommendation", "N/A")
            results.append(
                {
                    "file": pdf_path.name,
                    "status": "success",
                    "score": overall,
                    "recommendation": recommendation,
                }
            )
            print(f"  Score: {overall}, Recommendation: {recommendation}")

        except Exception as e:
            logger.error("Failed to review %s: %s", pdf_path.name, e)
            results.append(
                {
                    "file": pdf_path.name,
                    "status": "failed",
                    "error": str(e),
                }
            )
            print(f"  FAILED: {e}")

    # Write summary
    _write_summary(results)
    successes = sum(1 for r in results if r["status"] == "success")
    print(f"\nBatch complete: {successes}/{len(results)} succeeded")


def _read_csv(csv_path: Path, default_venue: str = "auto") -> list[tuple[Path, str]]:
    """Read papers from a CSV manifest.

    Expected columns: pdf_path, venue (optional).

    Args:
        csv_path: Path to the CSV file.
        default_venue: Default venue when not specified in CSV.

    Returns:
        List of (pdf_path, venue) tuples.
    """
    papers = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pdf_path = Path(row.get("pdf_path", "").strip())
            venue = row.get("venue", default_venue).strip() or default_venue
            if pdf_path.exists():
                papers.append((pdf_path, venue))
            else:
                print(f"Warning: PDF not found, skipping: {pdf_path}", file=sys.stderr)
    return papers


def _write_summary(results: list[dict]) -> None:
    """Write a batch summary to CSV and stdout."""
    summary_path = Path("outputs") / "batch_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    with open(summary_path, "w", encoding="utf-8", newline="") as f:
        fieldnames = ["file", "status", "score", "recommendation", "error"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "file": r.get("file", ""),
                    "status": r.get("status", ""),
                    "score": r.get("score", ""),
                    "recommendation": r.get("recommendation", ""),
                    "error": r.get("error", ""),
                }
            )

    print(f"\nBatch summary saved to {summary_path}")


if __name__ == "__main__":
    main()
