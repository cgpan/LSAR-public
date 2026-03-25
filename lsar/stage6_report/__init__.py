"""Stage 6: Report Assembly and Output.

Assembles the final review report combining all stage outputs
into Markdown, JSON, and optionally PDF formats.
"""

from __future__ import annotations

from pathlib import Path

from lsar.models import (
    PaperMetadata,
    RelatedWork,
    ReviewOutput,
    ReviewScores,
    VenueClassification,
)
from lsar.stage6_report.format_converter import FormatConverter
from lsar.stage6_report.report_assembler import ReportAssembler
from lsar.utils.file_io import write_markdown
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage6")


def run_stage6(
    metadata: PaperMetadata,
    venue: VenueClassification,
    related_work: RelatedWork,
    review: ReviewOutput,
    scores: ReviewScores,
    output_dir: Path,
    config: dict,
) -> tuple[str, dict]:
    """Run Stage 6: Report Assembly.

    Args:
        metadata: Paper metadata from Stage 1.
        venue: Venue classification from Stage 2.
        related_work: Related work from Stage 3.
        review: Review output from Stage 4.
        scores: Scores from Stage 5.
        output_dir: Directory to save final outputs.
        config: Configuration dictionary.

    Returns:
        Tuple of (report_markdown, report_json).
    """
    logger.info("Stage 6: Assembling final report")

    # Assemble report
    assembler = ReportAssembler(config)
    report_md, report_json = assembler.assemble(metadata, venue, related_work, review, scores)

    # Save Markdown report
    write_markdown(output_dir / "LSAR_Review_Report.md", report_md)

    # Save JSON report
    converter = FormatConverter(config)
    converter.to_json(report_json, output_dir / "LSAR_Review_Report.json")

    # Optional PDF export
    output_formats = config.get("output", {}).get("formats", ["markdown", "json"])
    if "pdf" in output_formats:
        converter.to_pdf(report_md, output_dir / "LSAR_Review_Report.pdf")

    logger.info("Stage 6 complete: report saved to %s", output_dir)
    return report_md, report_json
