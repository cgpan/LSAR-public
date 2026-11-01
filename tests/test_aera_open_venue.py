"""Offline tests for the AERA Open venue integration (Option C routing).

Covers: criteria file shape, VENUE_WEIGHTS entry (incl. pinned-venue
guards), config venue listing, journal-AE persona membership, and the
fetcher's pure URL/filter helpers. No network, no LLM.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

from lsar.stage4_review_generation.prompt_builder import PromptBuilder
from lsar.stage5_scoring.score_calibrator import VENUE_WEIGHTS

REPO_ROOT = Path(__file__).resolve().parent.parent
CRITERIA_PATH = REPO_ROOT / "venue_criteria" / "aera_open_2026.yaml"
CONFIG_PATH = REPO_ROOT / "config.yaml"
ANCHORS_PATH = REPO_ROOT / "calibration" / "anchors_edm.yaml"
FETCHER_PATH = REPO_ROOT / "scripts" / "calibration_fetch_aera_open.py"


def _load_fetcher_module():
    spec = importlib.util.spec_from_file_location(
        "calibration_fetch_aera_open", FETCHER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestCriteriaFile:
    def test_parses_and_declares_causal_applied_family(self) -> None:
        with open(CRITERIA_PATH, encoding="utf-8") as f:
            criteria = yaml.safe_load(f)
        venue = criteria["venue"]
        assert venue["abbreviation"] == "AERA_OPEN"
        assert venue["family"] == "causal-applied"
        assert venue["type"] == "journal"
        assert venue["publisher"] == "SAGE"

    def test_word_range_is_journal_scale(self) -> None:
        with open(CRITERIA_PATH, encoding="utf-8") as f:
            criteria = yaml.safe_load(f)
        lo, hi = criteria["format"]["word_range"]
        assert lo == 8000
        assert hi == 14000

    def test_calibrated_flag_matches_the_anchor_file(self) -> None:
        """The criteria YAML's `calibrated` flag is a hand-maintained
        mirror of calibration/anchors_edm.yaml. This assertion used to
        pin `is False` and went stale the day the venue was anchored
        (red from 2026-07-11 to 2026-08-07) — pin the CONTRACT between
        the two files instead of either one's momentary value."""
        with open(CRITERIA_PATH, encoding="utf-8") as f:
            criteria = yaml.safe_load(f)
        with open(ANCHORS_PATH, encoding="utf-8") as f:
            anchors = yaml.safe_load(f)
        anchored = (
            (anchors.get("venues") or {}).get("AERA_OPEN", {}).get("p25")
            is not None
        )
        assert criteria["calibration"]["calibrated"] is anchored


class TestVenueWeights:
    def test_aera_open_present_with_journal_ethics_band(self) -> None:
        assert "AERA_OPEN" in VENUE_WEIGHTS
        ethics = VENUE_WEIGHTS["AERA_OPEN"]["Ethics, Fairness & Equity"]
        assert 0.4 <= ethics <= 0.6

    def test_aera_open_weights_rigor_high(self) -> None:
        rigor = VENUE_WEIGHTS["AERA_OPEN"]["Methodological Rigor"]
        assert rigor >= 1.3  # causal-applied family emphasis

    def test_calibration_pinned_venues_untouched(self) -> None:
        # EDM/JEDM/JLA thresholds (6.3 / 5.15 / 5.4) were computed under
        # these exact weights; drift here silently invalidates the gates.
        assert VENUE_WEIGHTS["EDM"]["Ethics, Fairness & Equity"] == 0.6
        assert VENUE_WEIGHTS["EDM"]["Methodological Rigor"] == 1.3
        assert VENUE_WEIGHTS["JEDM"]["Ethics, Fairness & Equity"] == 0.5
        assert VENUE_WEIGHTS["JLA"]["Ethics, Fairness & Equity"] == 0.6


class TestConfigListing:
    def test_config_lists_aera_open_with_existing_criteria_file(self) -> None:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            config = yaml.safe_load(f)
        entries = {v["name"]: v["criteria_file"] for v in config["venues"]}
        assert "AERA_OPEN" in entries
        assert (REPO_ROOT / entries["AERA_OPEN"]).is_file()


class TestJournalPersona:
    def test_aera_open_gets_journal_ae_persona(self) -> None:
        builder = PromptBuilder(config={})
        prompt = builder.build_system_prompt("AERA_OPEN")
        assert "associate editor" in prompt
        assert "AERA_OPEN" in prompt

    def test_conference_venue_keeps_pc_persona(self) -> None:
        builder = PromptBuilder(config={})
        prompt = builder.build_system_prompt("EDM")
        assert "program committee" in prompt


class TestFetcherPureHelpers:
    def test_eric_search_url_encodes_source_and_year(self) -> None:
        mod = _load_fetcher_module()
        url = mod.eric_search_url("AERA Open", 2024, rows=50, start=0)
        assert url.startswith("https://api.ies.ed.gov/eric/?search=")
        assert "AERA%20Open" in url
        assert "publicationdateyear%3A2024" in url
        assert "format=json" in url
        assert "rows=50" in url

    def test_fulltext_url_matches_proven_eric_pattern(self) -> None:
        mod = _load_fetcher_module()
        assert (
            mod.fulltext_url("EJ1455090")
            == "https://files.eric.ed.gov/fulltext/EJ1455090.pdf"
        )

    def test_anchor_filename(self) -> None:
        mod = _load_fetcher_module()
        assert mod.anchor_filename("EJ1455090") == "aera_open_EJ1455090.pdf"

    def test_non_research_title_filter(self) -> None:
        mod = _load_fetcher_module()
        assert mod.looks_like_non_research("Corrigendum to: Effects of X")
        assert mod.looks_like_non_research("Editorial: A New Era")
        assert not mod.looks_like_non_research(
            "Do Teachers Perceive Absent Students Differently?"
        )

    def test_is_fetchable_research_article(self) -> None:
        mod = _load_fetcher_module()
        good = {
            "id": "EJ1455095",
            "title": "Do Teachers Perceive Absent Students Differently?",
            "e_fulltextauth": 1,
            "publicationtype": ["Journal Articles", "Reports - Research"],
            "publicationdateyear": 2024,
        }
        years = (2025, 2024, 2023)
        assert mod.is_fetchable_research_article(good, years)
        assert not mod.is_fetchable_research_article(
            {**good, "e_fulltextauth": 0}, years
        )
        assert not mod.is_fetchable_research_article(
            {**good, "publicationdateyear": 2021}, years
        )
        assert not mod.is_fetchable_research_article(
            {**good, "publicationtype": ["Journal Articles"]}, years
        )
        assert not mod.is_fetchable_research_article(
            {**good, "title": "Correction: Do Teachers Perceive..."}, years
        )

    def test_rate_limit_and_size_floor_constants(self) -> None:
        mod = _load_fetcher_module()
        assert mod.FETCH_SLEEP_S >= 2.0
        assert mod.MIN_PDF_BYTES == 200 * 1024


class TestReviewTemplateRouting:
    """I4 (2026-08-07). Before this, AERA_OPEN had no review template and
    no scoring anchors, so its reviews were framed against the EDM
    CONFERENCE CFP ("align well with EDM's topics of interest") and
    scored against "SCORING ANCHORS FOR EDM". The 11-anchor calibration
    was computed under that same fallback, so it was internally
    consistent - which is exactly why nothing failed loudly."""

    def test_aera_open_has_its_own_template(self) -> None:
        builder = PromptBuilder(config={})
        assert builder._get_template_name("AERA_OPEN") == "aera_open_template.md"
        assert (
            REPO_ROOT
            / "lsar"
            / "stage4_review_generation"
            / "templates"
            / "aera_open_template.md"
        ).is_file()

    def test_template_frames_the_journal_not_the_edm_conference(self) -> None:
        path = (
            REPO_ROOT
            / "lsar"
            / "stage4_review_generation"
            / "templates"
            / "aera_open_template.md"
        )
        body = path.read_text(encoding="utf-8")
        assert "AERA Open" in body
        assert "EDM 2026" not in body
        assert "Topics of Interest" not in body  # the EDM CFP section
        # The distinctive journal standards must actually be stated.
        for phrase in ("identification", "Robustness", "so what", "APA 7"):
            assert phrase in body, phrase

    def test_scoring_anchors_are_venue_specific(self) -> None:
        builder = PromptBuilder(config={})
        anchors = builder._get_scoring_anchors("AERA_OPEN")
        assert "AERA OPEN" in anchors
        assert "SCORING ANCHORS FOR EDM" not in anchors
        # It must not reward method novelty over well-bounded evidence.
        assert "novelty" in anchors.lower()

    def test_unmapped_venue_still_falls_back_to_edm(self) -> None:
        """JEDM and JLA are CALIBRATED on this fallback; changing their
        template without re-anchoring would invalidate their gates."""
        builder = PromptBuilder(config={})
        # 2026-10-31: JEDM and JLA have purpose-written templates. The old
        # assertion pinned the conference-template fallback, which framed
        # methods-journal reviews against the EDM CFP.
        assert builder._get_template_name("JEDM") == "jedm_template.md"
        assert builder._get_template_name("JLA") == "jla_template.md"

    def test_template_renders_with_the_shared_jinja_contract(self) -> None:
        from jinja2 import Environment, FileSystemLoader

        env = Environment(
            loader=FileSystemLoader(
                str(REPO_ROOT / "lsar" / "stage4_review_generation" / "templates")
            )
        )
        template = env.get_template("aera_open_template.md")

        class _Meta:
            title = "A Title"
            abstract = "An abstract."
            keywords = ["equity", "policy"]
            page_count = 30

        rendered = template.render(
            metadata=_Meta(),
            paper_text="BODY TEXT",
            related_works=[],
            output_format="OUTPUT FORMAT BLOCK",
            ingestion_notice="",
            scoring_instructions="SCORING BLOCK",
        )
        assert "A Title" in rendered
        assert "BODY TEXT" in rendered
        assert "OUTPUT FORMAT BLOCK" in rendered
        assert "SCORING BLOCK" in rendered
        assert "equity, policy" in rendered


class TestCalibrationNoteIsVenueScoped:
    """The journal system prompt hardcoded "no anchored score
    calibration exists" for every journal. Making it read the anchor
    file looked right but broke a stricter rule: a venue's calibrated
    threshold is only comparable to scores produced under the SAME
    prompt, and JEDM (P25 5.15) / JLA (P25 5.4) are NOT being
    re-anchored. The note is therefore per-venue."""

    def test_only_reanchored_venues_get_the_neutral_note(self) -> None:
        builder = PromptBuilder(config={})
        assert builder.NEUTRAL_NOTE_VENUES == {"AERA_OPEN"}

    def test_aera_open_gets_the_neutral_note(self) -> None:
        builder = PromptBuilder(config={})
        note = builder._calibration_note("AERA_OPEN")
        assert "IMPORTANT SCORING NOTE" in note
        assert "advisory" not in note

    def test_neutral_note_is_not_circular(self) -> None:
        """An earlier draft said "calibrate to what a published {venue}
        paper actually looks like" — circular when the papers being
        scored ARE that venue's published anchors, inflating the very
        distribution the batch measures."""
        builder = PromptBuilder(config={})
        note = builder._calibration_note("AERA_OPEN").lower()
        for leak in ("published", "distribution", "p25", "percentile"):
            assert leak not in note, leak

    def test_calibrated_but_not_reanchored_venues_keep_the_legacy_note(self) -> None:
        """Byte-identical to what JEDM's and JLA's anchors were reviewed
        under — changing it would silently invalidate their gates."""
        builder = PromptBuilder(config={})
        for venue in ("JEDM", "JLA"):
            note = builder._calibration_note(venue)
            assert note == (
                f"IMPORTANT CALIBRATION NOTE: no anchored score calibration exists for "
                f"{venue}; apply the venue criteria provided and score on the same 1-10 "
                f"scale, knowing the score is advisory.\n\n"
            )

    def test_unanchored_journal_also_keeps_the_legacy_note(self) -> None:
        builder = PromptBuilder(config={})
        assert "no anchored score calibration exists" in builder._calibration_note("JEBS")

    def test_anchor_detection_reads_the_anchor_file(self) -> None:
        builder = PromptBuilder(config={})
        assert builder._venue_is_anchored("AERA_OPEN") is True
        assert builder._venue_is_anchored("JEDM") is True
        assert builder._venue_is_anchored("JEBS") is False

    def test_unreadable_anchor_file_degrades_safely(self) -> None:
        builder = PromptBuilder(config={})
        builder.ANCHORS_RELPATH = "calibration/does_not_exist.yaml"
        builder._anchored_venues = None
        assert builder._venue_is_anchored("AERA_OPEN") is False
