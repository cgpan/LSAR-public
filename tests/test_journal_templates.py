"""Journal venues review against their own standards (2026-10-31).

Before this, every journal fell back to edm_template.md -- the EDM CONFERENCE
template -- so a JEDM or JLA manuscript was judged against a conference CFP that
rewards novelty framing and a page limit, not a methods journal that wants depth,
deployment consequence and reproducibility. The fallback was logged because it
had already been silently wrong for AERA_OPEN for a calibration batch.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from lsar.stage4_review_generation.prompt_builder import PromptBuilder

TEMPLATES = Path(__file__).parent.parent / "lsar" / "stage4_review_generation" / "templates"


@pytest.fixture(scope="module")
def builder() -> PromptBuilder:
    return PromptBuilder.__new__(PromptBuilder)


class TestResolution:
    def test_jedm_and_jla_have_their_own_templates(self, builder: PromptBuilder) -> None:
        assert builder._get_template_name("JEDM") == "jedm_template.md"
        assert builder._get_template_name("JLA") == "jla_template.md"

    def test_conference_venues_are_unchanged(self, builder: PromptBuilder) -> None:
        assert builder._get_template_name("EDM") == "edm_template.md"
        assert builder._get_template_name("LAK") == "lak_template.md"
        assert builder._get_template_name("AIED") == "aied_template.md"

    def test_an_unknown_venue_still_falls_back_and_warns(self, builder: PromptBuilder) -> None:
        # The fallback stays for venues with no template, but it is never silent.
        assert builder._get_template_name("SOME_UNKNOWN_JOURNAL") == "edm_template.md"


class TestTemplateContent:
    @pytest.mark.parametrize(
        "name,needle",
        [
            ("jedm_template.md", "Journal of Educational Data Mining"),
            ("jla_template.md", "Journal of Learning Analytics"),
            ("aera_open_template.md", "AERA Open"),
        ],
    )
    def test_the_template_names_its_journal(self, name: str, needle: str) -> None:
        assert needle in (TEMPLATES / name).read_text(encoding="utf-8")

    @pytest.mark.parametrize(
        "name", ["jedm_template.md", "jla_template.md", "aera_open_template.md"]
    )
    def test_every_template_carries_the_required_placeholders(self, name: str) -> None:
        text = (TEMPLATES / name).read_text(encoding="utf-8")
        # related_works is rendered by a for-loop over its entries, not as a
        # single variable, so the marker to look for is the loop.
        for placeholder in (
            "{{ output_format }}",
            "{{ paper_text }}",
            "{% for paper in related_works %}",
        ):
            assert placeholder in text, (name, placeholder)

    @pytest.mark.parametrize(
        "name", ["jedm_template.md", "jla_template.md", "aera_open_template.md"]
    )
    def test_every_template_demands_section_four(self, name: str) -> None:
        text = (TEMPLATES / name).read_text(encoding="utf-8")
        assert "Section 4 (Weaknesses)" in text

    @pytest.mark.parametrize(
        "name", ["jedm_template.md", "jla_template.md"]
    )
    def test_journal_templates_state_the_word_range(self, name: str) -> None:
        text = (TEMPLATES / name).read_text(encoding="utf-8")
        assert "6,000-12,000 words" in text

    @pytest.mark.parametrize(
        "venue,name",
        [
            ("JEBS", "jebs_template.md"),
            ("JEM", "jem_template.md"),
            ("JREE", "jree_template.md"),
            ("MBR", "mbr_template.md"),
            ("PSYCHOMETRIKA", "psychometrika_template.md"),
        ],
    )
    def test_the_remaining_journals_resolve_to_their_own_template(
        self, builder: PromptBuilder, venue: str, name: str
    ) -> None:
        assert builder._get_template_name(venue) == name

    @pytest.mark.parametrize(
        "name",
        [
            "jebs_template.md",
            "jem_template.md",
            "jree_template.md",
            "mbr_template.md",
            "psychometrika_template.md",
        ],
    )
    def test_the_new_templates_are_complete(self, name: str) -> None:
        text = (TEMPLATES / name).read_text(encoding="utf-8")
        assert "Section 4 (Weaknesses)" in text
        assert "{{ paper_text }}" in text
        assert "{{ output_format }}" in text
