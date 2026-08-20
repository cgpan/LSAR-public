"""J2 — a double-spaced APA-7 manuscript was rejected as having no abstract.

The live re-run of the SES-gap paper (2026-08-08) died at stage 1 with
"No abstract found or abstract too short", so it could not be reviewed
or gated at all — even though its abstract sat correctly on page 2 of
the compiled PDF, 1,536 characters long by the manuscript linter's own
count.

An APA-7 manuscript converts to markdown with a blank line between
EVERY line and a bold rather than "#" heading:

    **Abstract**


    Between the ELS:2002 sophomore cohort and the HSLS:09 ...

which defeated all three extraction paths simultaneously:
  - primary regex: needs a terminator ("#" heading / "**1" / "Keywords:")
    that a double-spaced manuscript never produces;
  - plain fallback: anchored on a bare "^Abstract" line, ours is
    "**Abstract**";
  - positional fallback: needs a 400+ char paragraph, but double
    spacing makes every paragraph exactly one line.
"""
from __future__ import annotations

import pytest

from lsar.stage1_ingestion.metadata_extractor import MetadataExtractor

MIN_SANITY_CHARS = 50  # sanity_checker._check_has_abstract


@pytest.fixture
def extractor() -> MetadataExtractor:
    return MetadataExtractor(None)


def _double_spaced(body_lines: list[str], heading: str = "**Abstract**") -> str:
    """Render front matter the way pymupdf4llm renders APA-7."""
    parts = [
        "**Title Page**",
        "",
        "",
        "RUNNING HEAD IN CAPS ABOUT A THING 1",
        "",
        "",
        heading,
        "",
        "",
    ]
    for line in body_lines:
        parts += [line, "", ""]
    parts += ["**Introduction**", "", "", "Body text starts here."]
    return "\n".join(parts)


_ABSTRACT_LINES = [
    "Between the ELS:2002 sophomore cohort and the HSLS:09 ninth-grade",
    "cohort, the raw gap in within-cohort math achievement percentile rank",
    "between students in the lowest and highest socioeconomic status bands",
    "narrowed by 1.90 percentile points (95% CI [-3.46, -0.38]). This",
    "narrowing is entirely attributable to compositional shift.",
]


class TestDoubleSpacedManuscript:
    def test_bold_heading_and_one_line_paragraphs(self, extractor) -> None:
        md = _double_spaced(_ABSTRACT_LINES)
        abstract = extractor._extract_abstract_regex(md)
        assert abstract is not None
        assert len(abstract) > MIN_SANITY_CHARS
        assert "ELS:2002 sophomore cohort" in abstract
        assert "compositional shift" in abstract

    def test_stops_at_the_next_bold_heading(self, extractor) -> None:
        abstract = extractor._extract_abstract_regex(_double_spaced(_ABSTRACT_LINES))
        assert "Body text starts here" not in abstract
        assert "Introduction" not in abstract

    def test_stops_at_keywords(self, extractor) -> None:
        md = _double_spaced(_ABSTRACT_LINES + ["Keywords: equity, policy"])
        abstract = extractor._extract_abstract_regex(md)
        assert "equity, policy" not in abstract

    def test_running_heads_are_dropped(self, extractor) -> None:
        """Every page repeats the title in caps plus a page number."""
        md = _double_spaced(
            _ABSTRACT_LINES[:2]
            + ["RUNNING HEAD IN CAPS ABOUT A THING 2"]
            + _ABSTRACT_LINES[2:]
        )
        abstract = extractor._extract_abstract_regex(md)
        assert "RUNNING HEAD" not in abstract
        assert "compositional shift" in abstract

    @pytest.mark.parametrize(
        "heading", ["**Abstract**", "Abstract", "*Abstract*", "**Abstract:**",
                    "__Abstract__", "  **Abstract**  "]
    )
    def test_heading_variants(self, extractor, heading: str) -> None:
        abstract = extractor._extract_abstract_regex(
            _double_spaced(_ABSTRACT_LINES, heading=heading)
        )
        assert abstract is not None and len(abstract) > MIN_SANITY_CHARS


class TestExistingLayoutsUnaffected:
    """The new path is a FALLBACK. If it changed extraction for the
    anchor corpus it would invalidate the calibrated gates, so the
    earlier paths must still win where they used to."""

    def test_markdown_heading_layout_still_uses_primary_path(
        self, extractor
    ) -> None:
        md = (
            "# A Paper Title\n\n"
            "## Abstract\n\n"
            + "This is a conventional abstract with plenty of substance to "
            "clear the length floor comfortably and then some more text.\n\n"
            "## 1. Introduction\n\nBody."
        )
        abstract = extractor._extract_abstract_regex(md)
        assert "conventional abstract" in abstract
        assert "Body" not in abstract

    def test_no_abstract_anywhere_still_returns_none_or_positional(
        self, extractor
    ) -> None:
        md = "# Title\n\n## 1. Introduction\n\nShort body.\n"
        assert extractor._extract_abstract_regex(md) is None

    def test_bare_abstract_line_still_uses_plain_fallback(
        self, extractor
    ) -> None:
        md = (
            "Title Line\n"
            "Abstract\n"
            "A perfectly ordinary single-block abstract that is long enough "
            "to pass the hundred character floor without any trouble.\n"
            "\n"
            "Introduction\n"
        )
        abstract = extractor._extract_abstract_regex(md)
        assert abstract is not None
        assert "perfectly ordinary" in abstract
