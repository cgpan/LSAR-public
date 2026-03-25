"""Stage 1: PDF Ingestion and Conversion.

Converts PDF papers to structured Markdown, extracts metadata,
and validates the input is an academic paper.
"""

from __future__ import annotations

from pathlib import Path

from lsar.models import PaperMetadata
from lsar.stage1_ingestion.metadata_extractor import MetadataExtractor
from lsar.stage1_ingestion.pdf_converter import PDFConverter
from lsar.stage1_ingestion.sanity_checker import SanityChecker
from lsar.utils.file_io import write_json, write_markdown
from lsar.utils.llm_client import LLMClient
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage1")


def run_stage1(
    pdf_path: Path,
    output_dir: Path,
    config: dict,
    llm_client: LLMClient,
) -> tuple[str, PaperMetadata]:
    """Run the full Stage 1 pipeline: convert, extract, validate.

    Args:
        pdf_path: Path to the input PDF file.
        output_dir: Directory to save intermediate outputs.
        config: Configuration dictionary.
        llm_client: LLM client for metadata extraction.

    Returns:
        Tuple of (markdown_text, metadata).

    Raises:
        ValueError: If the document fails sanity checks.
        FileNotFoundError: If the PDF file doesn't exist.
    """
    logger.info("Stage 1: Processing %s", pdf_path.name)

    # Step 1: Convert PDF to Markdown
    converter = PDFConverter(config)
    markdown_text = converter.convert(pdf_path)

    # Step 2: Extract metadata
    extractor = MetadataExtractor(llm_client)
    metadata = extractor.extract(markdown_text, pdf_path)

    # Step 3: Sanity check
    checker = SanityChecker()
    is_valid, reason = checker.check(markdown_text, metadata)
    if not is_valid:
        raise ValueError(f"Document failed sanity check: {reason}")

    # Save intermediate outputs
    write_markdown(output_dir / "paper.md", markdown_text)
    write_json(output_dir / "metadata.json", metadata.to_dict())

    logger.info(
        "Stage 1 complete: %s (%d pages, %d sections)",
        metadata.title[:60],
        metadata.page_count,
        len(metadata.sections),
    )
    return markdown_text, metadata
