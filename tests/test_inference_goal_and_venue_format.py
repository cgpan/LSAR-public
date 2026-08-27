"""Rigor is judged against the paper's inference goal; format against its venue.

B1. Two complaints recurred across nearly every review of a set of
predictive-modelling papers: survey weights / complex sampling design not
handled, and single imputation without pooled uncertainty. Both are norms
of SURVEY INFERENCE — estimating population quantities. The papers
reported held-out AUC, calibration and subgroup performance, and scoped
their claims to generalisation. Describing HSLS:09 as nationally
representative is a fact about the dataset, not a weighted estimate.

This is a scope correction, NOT leniency, and these tests are written to
hold that line: the strict checklist must remain intact for population
and causal papers, and the predictive checklist must impose requirements
of its own.

B4. Two format errors. A JEDM review criticised the paper for exceeding
"the EDM 10-page full-paper limit" — JEDM has a word range and no page
limit, and the venue was classified JEDM with confidence 1.0. JEDM has no
template of its own, so the builder falls back to the EDM CONFERENCE
template and the conference's limits come with it. Separately the papers
are `apa7` `man` — double-spaced — where ~43 pages for ~7,500 words is
correct, and the reviewer read the page count as bloat.

The facts were already in venue_criteria/*.yaml; nothing passed them to
the reviewer.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lsar.stage4_review_generation.prompt_builder import PromptBuilder

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def builder() -> PromptBuilder:
    pb = PromptBuilder.__new__(PromptBuilder)
    pb.templates_dir = ROOT / "lsar" / "stage4_review_generation" / "templates"
    return pb


# --- B1: inference goal ------------------------------------------------

def test_all_three_inference_goals_are_offered(builder: PromptBuilder) -> None:
    block = builder._build_inference_goal_rigor_block().lower()
    assert "population description" in block
    assert "causal effect estimation" in block
    assert "predictive modelling" in block or "predictive modeling" in block


def test_the_strict_checklist_survives_for_population_and_causal(
    builder: PromptBuilder,
) -> None:
    """The non-goal: LSAR must not become lenient."""
    block = builder._build_inference_goal_rigor_block()
    assert "For (a) and (b), REQUIRE" in block
    lowered = block.lower()
    assert "survey weights" in lowered
    assert "complex sampling" in lowered
    assert "multiple imputation" in lowered
    assert "pooled" in lowered


def test_predictive_work_is_not_asked_for_survey_weights(
    builder: PromptBuilder,
) -> None:
    block = builder._build_inference_goal_rigor_block()
    assert "do NOT require survey weights" in block


def test_predictive_work_gets_its_own_demands(builder: PromptBuilder) -> None:
    """Substitution, not subtraction — these are not softer."""
    lowered = builder._build_inference_goal_rigor_block().lower()
    for requirement in ("leakage", "split design", "uncertainty", "calibration",
                        "subgroup"):
        assert requirement in lowered, f"predictive checklist omits {requirement}"


def test_a_predictive_paper_making_a_population_claim_is_still_caught(
    builder: PromptBuilder,
) -> None:
    """The obvious loophole, closed explicitly."""
    block = builder._build_inference_goal_rigor_block()
    assert "ALSO makes a population" in block
    assert "nationally representative" in block


def test_the_block_says_it_is_not_a_discount(builder: PromptBuilder) -> None:
    block = builder._build_inference_goal_rigor_block()
    assert "not a discount" in block
    assert "should score LOW" in block


def test_the_reviewer_must_state_which_goal_it_chose(
    builder: PromptBuilder,
) -> None:
    """An unstated classification cannot be audited."""
    assert "State which one you chose" in builder._build_inference_goal_rigor_block()


# --- B4: venue format --------------------------------------------------

def test_jedm_gets_its_own_word_range_not_a_page_limit(
    builder: PromptBuilder,
) -> None:
    block = builder._build_venue_format_block("JEDM")
    assert "6000-12000 words" in block
    assert "WORDS, not pages" in block


def test_double_spaced_manuscripts_are_explained(builder: PromptBuilder) -> None:
    """~43pp for ~7,500 words is correct, and was read as bloat."""
    block = builder._build_venue_format_block("JEDM")
    assert "DOUBLE-SPACED" in block
    assert "not padding" in block


def test_borrowing_another_venues_limits_is_forbidden(
    builder: PromptBuilder,
) -> None:
    """The exact observed error: an EDM page limit applied to JEDM."""
    block = builder._build_venue_format_block("JEDM")
    assert "Do NOT apply page or word limits from any other venue" in block
    assert "do not assert one" in block


@pytest.mark.parametrize(
    "venue", ["EDM", "AIED", "LAK", "L@S", "JEDM", "JLA", "AERA_OPEN"]
)
def test_every_supported_venue_resolves_its_own_criteria(
    builder: PromptBuilder, venue: str
) -> None:
    assert builder._venue_criteria(venue), f"no criteria resolved for {venue}"


def test_an_unknown_venue_is_told_to_say_nothing_about_length(
    builder: PromptBuilder,
) -> None:
    """Silence beats inventing a limit."""
    block = builder._build_venue_format_block("NOT_A_VENUE")
    assert "do NOT comment on length" in block
    assert "Do NOT apply another" in block


def test_both_blocks_reach_the_assembled_instructions(
    builder: PromptBuilder,
) -> None:
    """They are useless unless they reach the model."""
    instructions = builder._build_scoring_instructions("JEDM")
    assert "VENUE FORMAT" in instructions
    assert "INFERENCE GOAL" in instructions


# --- (d): the category the corpus proved was missing --------------------

def test_a_fourth_category_exists_for_method_and_qualitative_work(
    builder: PromptBuilder,
) -> None:
    """The three-way scheme had no home for real JEDM papers.

    Live evidence, not speculation: reviewing the published anchor
    corpus, one paper drew "the core goal is qualitative methodological
    development. Under qualitative rigor standards, ..." -- the reviewer
    invented a fourth category AND a rubric to go with it, because the
    prompt offered neither. An improvised standard cannot be audited and
    will not reproduce on a second reading, which manufactures exactly
    the test-retest noise every calibrated threshold here rests on.
    """
    block = builder._build_inference_goal_rigor_block()
    assert "(d) METHOD" in block
    lowered = block.lower()
    assert "qualitative" in lowered
    assert "coding scheme" in lowered or "annotation" in lowered


def test_the_fourth_category_is_not_an_escape_hatch(
    builder: PromptBuilder,
) -> None:
    """It is the most abusable branch, so it carries the most specific asks."""
    lowered = builder._build_inference_goal_rigor_block().lower()
    for requirement in ("reproduced by", "kappa", "hand-picked",
                        "transferability", "beyond a demonstration"):
        assert requirement in lowered, f"(d) omits {requirement}"


def test_agreement_evidence_must_be_external(builder: PromptBuilder) -> None:
    """Self-assessment is what (d) work is most often criticised for."""
    lowered = builder._build_inference_goal_rigor_block().lower()
    assert "external to the authors" in lowered
    assert "double-coded" in lowered


def test_improvising_a_rubric_is_forbidden(builder: PromptBuilder) -> None:
    """The observed failure was invention, not misclassification."""
    block = builder._build_inference_goal_rigor_block()
    assert "Do NOT invent a standard" in block
    assert "CLOSEST" in block
    assert "cannot be audited" in block


def test_a_d_paper_claiming_predictive_performance_is_held_to_c(
    builder: PromptBuilder,
) -> None:
    """Closes the obvious loophole in the new branch."""
    block = builder._build_inference_goal_rigor_block()
    assert "judged under (c) for that claim" in block


def test_every_branch_is_a_substitute_not_a_reduction(
    builder: PromptBuilder,
) -> None:
    """The non-goal, restated for four categories instead of three."""
    block = builder._build_inference_goal_rigor_block()
    assert "never a reduction" in block
    assert "should score LOW on rigor" in block


def test_the_strict_survey_checklist_is_untouched_by_the_addition(
    builder: PromptBuilder,
) -> None:
    """Adding (d) must not weaken (a)/(b) -- the whole point of the guardrail."""
    block = builder._build_inference_goal_rigor_block()
    assert "For (a) and (b), REQUIRE" in block
    lowered = block.lower()
    for kept in ("survey weights", "complex sampling", "multiple imputation",
                 "pooled", "design-based"):
        assert kept in lowered, f"(a)/(b) lost {kept}"
