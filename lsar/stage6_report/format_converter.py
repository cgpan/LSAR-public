"""Format conversion utilities.

Converts Markdown reports to PDF and writes JSON output.
PDF generation is optional and uses fpdf2.
"""

from __future__ import annotations

import re
from pathlib import Path

from lsar.utils.file_io import write_json
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage6.format_converter")


class FormatConverter:
    """Converts reports between formats (Markdown, JSON, PDF)."""

    def __init__(self, config: dict):
        self.config = config

    def to_json(self, json_data: dict, output_path: Path) -> None:
        """Write JSON report to file.

        Args:
            json_data: Report data dictionary.
            output_path: Output file path.
        """
        write_json(output_path, json_data)
        logger.info("JSON report saved to %s", output_path)

    def to_pdf(self, markdown_content: str, output_path: Path) -> None:
        """Convert Markdown report to PDF.

        Uses fpdf2 for lightweight PDF generation. This is a best-effort
        conversion; complex tables may not render perfectly.

        Args:
            markdown_content: Report in Markdown format.
            output_path: Output PDF file path.
        """
        try:
            from fpdf import FPDF
        except ImportError:
            logger.warning("fpdf2 not installed, skipping PDF generation")
            return

        try:
            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=15)
            pdf.add_page()

            # Use a built-in font that supports basic characters
            pdf.set_font("Helvetica", size=10)

            for line in markdown_content.split("\n"):
                stripped = line.strip()

                # Handle headings
                if stripped.startswith("# "):
                    pdf.set_font("Helvetica", "B", size=16)
                    pdf.cell(0, 10, stripped[2:], new_x="LMARGIN", new_y="NEXT")
                    pdf.set_font("Helvetica", size=10)
                elif stripped.startswith("## "):
                    pdf.set_font("Helvetica", "B", size=13)
                    pdf.cell(0, 8, stripped[3:], new_x="LMARGIN", new_y="NEXT")
                    pdf.set_font("Helvetica", size=10)
                elif stripped.startswith("### "):
                    pdf.set_font("Helvetica", "B", size=11)
                    pdf.cell(0, 7, stripped[4:], new_x="LMARGIN", new_y="NEXT")
                    pdf.set_font("Helvetica", size=10)
                elif stripped.startswith("- ") or stripped.startswith("* "):
                    # Bullet point
                    clean = self._strip_markdown(stripped[2:])
                    pdf.cell(5)  # indent
                    pdf.multi_cell(0, 5, f"  \u2022 {clean}")
                elif stripped.startswith("|"):
                    # Table row — simplified rendering
                    clean = self._strip_markdown(stripped)
                    pdf.set_font("Courier", size=8)
                    pdf.cell(0, 5, clean, new_x="LMARGIN", new_y="NEXT")
                    pdf.set_font("Helvetica", size=10)
                elif stripped == "---":
                    pdf.cell(0, 3, "", new_x="LMARGIN", new_y="NEXT")
                    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
                    pdf.cell(0, 3, "", new_x="LMARGIN", new_y="NEXT")
                elif stripped.startswith(">"):
                    # Blockquote
                    clean = self._strip_markdown(stripped[1:].strip())
                    pdf.set_font("Helvetica", "I", size=9)
                    pdf.multi_cell(0, 5, clean)
                    pdf.set_font("Helvetica", size=10)
                elif stripped:
                    clean = self._strip_markdown(stripped)
                    pdf.multi_cell(0, 5, clean)
                else:
                    pdf.cell(0, 3, "", new_x="LMARGIN", new_y="NEXT")

            output_path.parent.mkdir(parents=True, exist_ok=True)
            pdf.output(str(output_path))
            logger.info("PDF report saved to %s", output_path)

        except Exception as e:
            logger.error("PDF generation failed: %s", e)

    def _strip_markdown(self, text: str) -> str:
        """Remove Markdown formatting for plain-text rendering."""
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)  # Bold
        text = re.sub(r"\*(.+?)\*", r"\1", text)  # Italic
        text = re.sub(r"`(.+?)`", r"\1", text)  # Code
        text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)  # Links
        return text
