"""Review prompt construction.

Builds venue-specific review prompts combining the paper text,
related work context, review criteria, and anti-bias instructions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader

from lsar.models import PaperMetadata, RelatedWork, VenueClassification
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage4.prompt_builder")

# The structured output template that all reviews must follow
OUTPUT_FORMAT = """# LSAR Review Report

## Paper Information
- **Title**: [extracted title]
- **Target Venue**: [venue] (confidence: X.XX)
- **Detected Track/Category**: [track if applicable]
- **Page Count**: [N pages]
- **Review Date**: [YYYY-MM-DD]

## 1. Paper Summary (150-250 words)
[Concise summary of the paper's research question, approach, key findings, \
and claimed contributions.]

## 2. Relevance Assessment
- **Venue fit**: [Strong / Moderate / Weak] — [brief justification]
- **Track/topic fit**: [which specific topic(s) from the CFP this paper addresses]
- **Scope concerns**: [any out-of-scope flags, especially for LAK]

## 3. Strengths (3-5 bullet points)
[Each strength should be specific, citing sections/evidence from the paper.]

## 4. Weaknesses (3-5 bullet points)
[Each weakness should be specific and actionable — explain what is wrong \
AND how it could be improved.]

## 5. Detailed Dimensional Assessment

| Dimension | Score (1-10) | Justification |
|---|---|---|
| Relevance | | |
| Novelty | | |
| Theoretical/Conceptual Grounding | | |
| Methodological Rigor | | |
| Empirical Support / Results | | |
| Significance & Impact | | |
| Ethics, Fairness & Equity | | |
| Clarity of Communication | | |

## 6. Comparison with Related Work
[How does this paper position itself relative to the 3-5 most relevant \
prior works? Are key references missing? Are baselines appropriate?]

### Cited References
[List EVERY paper you discussed above with full bibliographic details. \
Format each as: Authors (Year). *Title*. Venue/Journal. DOI or URL if available. \
Include papers from BOTH the submitted paper's own reference list AND the \
related work context provided below.]

## 7. Questions for Authors (2-4 questions)
[Specific questions that would help clarify concerns or ambiguities.]

## 8. Suggestions for Improvement (3-5 suggestions)
[Concrete, actionable suggestions — not vague advice.]

## 9. Minor Issues
[Typos, formatting issues, unclear figures, missing references, etc.]

## 10. Overall Recommendation
[LSAR_SCORE_PLACEHOLDER — Do NOT fill this section. The overall score and recommendation will be computed programmatically from your dimensional scores above. Leave this section exactly as-is.]"""


class PromptBuilder:
    """Constructs venue-specific review prompts."""

    #: Anchor file relative to the project root — the single source of
    #: truth for "is this venue calibrated?" (the venue_criteria YAMLs
    #: carry a hand-maintained `calibrated:` flag that has drifted).
    ANCHORS_RELPATH = "calibration/anchors_edm.yaml"

    def __init__(self, config: dict):
        self.templates_dir = Path(__file__).parent / "templates"
        self.config = config or {}
        self._anchored_venues: Optional[set[str]] = None

    #: Venues whose anchors were reviewed under the NEUTRAL calibration
    #: note below. Every other journal keeps the legacy note verbatim.
    #:
    #: A venue's calibrated threshold is only comparable to scores
    #: produced under the same prompt. The first version of this fix
    #: swapped the note for the whole journal set, which would have
    #: silently invalidated JEDM (P25 5.15) and JLA (P25 5.4) — venues
    #: that are NOT being re-anchored. Moving a venue into this set
    #: REQUIRES re-running its anchor batch
    #: (scripts/calibration_reanchor_venue.py).
    NEUTRAL_NOTE_VENUES = frozenset({"AERA_OPEN"})

    def _calibration_note(self, venue: str) -> str:
        """Venue-appropriate calibration paragraph for the system prompt.

        The neutral note deliberately says NOTHING about where the
        threshold sits or what published papers score. An earlier draft
        told the reviewer to "calibrate to what a published {venue}
        paper actually looks like" — which is circular when the papers
        being scored ARE that venue's published anchors, and would have
        inflated the very distribution it was meant to measure.
        """
        if venue.upper() in self.NEUTRAL_NOTE_VENUES:
            return (
                "IMPORTANT SCORING NOTE: score the manuscript on its own "
                "merits across the full 1-10 scale. Do not aim for any "
                "particular overall value and do not decide accept/reject "
                "— publication thresholds are applied programmatically "
                "elsewhere and are not part of your task.\n\n"
            )
        # Legacy note, kept byte-identical for every venue calibrated
        # under it (JEDM, JLA) and for the uncalibrated journals.
        return (
            f"IMPORTANT CALIBRATION NOTE: no anchored score calibration exists for "
            f"{venue}; apply the venue criteria provided and score on the same 1-10 "
            f"scale, knowing the score is advisory.\n\n"
        )

    def _venue_is_anchored(self, venue: str) -> bool:
        """True when the anchor file carries a P25 for this venue.

        Never raises: an unreadable anchor file means "not anchored",
        which yields the conservative advisory note.
        """
        if self._anchored_venues is None:
            found: set[str] = set()
            try:
                import yaml

                from lsar.utils.file_io import get_project_root

                path = get_project_root() / self.ANCHORS_RELPATH
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                for name, block in (data.get("venues") or {}).items():
                    if isinstance(block, dict) and block.get("p25") is not None:
                        found.add(str(name).upper())
                # The conference-level P25 anchors EDM itself.
                if data.get("overall_p25_full") is not None:
                    found.add("EDM")
            except Exception as exc:  # noqa: BLE001 — advisory fallback
                logger.warning("Could not read anchor calibration: %s", exc)
            self._anchored_venues = found
        return venue.upper() in self._anchored_venues

    def build_review_prompt(
        self,
        markdown_text: str,
        metadata: PaperMetadata,
        venue: VenueClassification,
        related_work: RelatedWork,
    ) -> str:
        """Construct the full review prompt with all context.

        Args:
            markdown_text: Full paper in Markdown.
            metadata: Paper metadata.
            venue: Venue classification result.
            related_work: Related work with scores and summaries.

        Returns:
            Complete prompt string for the LLM.
        """
        # Load venue-specific template
        self._load_template(venue.venue)

        # Build related work context
        rw_context = self._format_related_work(related_work)

        # Truncate paper if too long (keep most important sections)
        paper_text = self._truncate_paper(markdown_text, max_tokens=12000)

        # Build ingestion quality notice if there are warnings
        ingestion_notice = self._build_ingestion_notice(metadata)

        # Build scoring instructions block
        scoring_instructions = self._build_scoring_instructions(venue.venue)

        # Render the template
        env = Environment(loader=FileSystemLoader(str(self.templates_dir)))
        template_name = self._get_template_name(venue.venue)

        try:
            template = env.get_template(template_name)
            rendered = template.render(
                metadata=metadata,
                paper_text=paper_text,
                related_works=self._get_related_work_entries(related_work),
                output_format=OUTPUT_FORMAT,
                ingestion_notice=ingestion_notice,
                scoring_instructions=scoring_instructions,
            )
        except Exception as e:
            logger.warning("Template rendering failed, using fallback: %s", e)
            rendered = self._build_fallback_prompt(paper_text, metadata, venue, rw_context)

        logger.info("Built review prompt: %d chars for venue %s", len(rendered), venue.venue)
        return rendered

    def build_system_prompt(self, venue: str) -> str:
        """Build the system prompt with reviewer persona and calibration.

        Args:
            venue: Venue abbreviation.

        Returns:
            System prompt string.
        """
        journal_venues = {"JEDM", "JLA", "JEM", "JEBS", "MBR",
                          "PSYCHOMETRIKA", "JREE", "AERA_OPEN"}
        if venue.upper() in journal_venues:
            calibration_note = self._calibration_note(venue)
            return (
                f"You are an experienced associate editor and reviewer for {venue}, a "
                f"peer-reviewed journal. You review full-length manuscripts (~8000 words) "
                f"to journal standards: depth of literature synthesis, reproducible methods "
                f"detail, robustness evidence, and claims sized to evidence. Overclaim is "
                f"the primary rejection driver; a rigorous, well-bounded contribution with "
                f"honest limitations can merit acceptance even without flashy novelty.\n\n"
                + calibration_note
            )
        return (
            f"You are a senior program committee member for {venue}, with 10+ years of experience "
            f"reviewing papers in educational data mining, learning analytics, and AI in education. "
            f"You have served as meta-reviewer and understand not just paper quality, but the practical "
            f"standards of what gets accepted at {venue}.\n\n"
            f"CALIBRATION CONTEXT:\n"
            f"- {venue} typically accepts 25-35% of full paper submissions.\n"
            f"- A paper in the top third of submissions (i.e., accept-worthy) should receive "
            f"dimensional scores averaging 7 or above.\n"
            f"- A borderline paper (could go either way) should average around 5.5-6.5.\n"
            f"- Only papers with fundamental, unfixable flaws should average below 4.5.\n"
            f"- Most submitted papers have SOME merit. A score of 5 means 'below average but has "
            f"redeeming qualities,' not 'bad.'\n\n"
            f"ANTI-BIAS INSTRUCTIONS:\n"
            f"- LLM reviewers are empirically documented to be harsher than human reviewers and to "
            f"underweight novelty while overweighting technical completeness (Shin et al., 2025; "
            f"Liang et al., 2024). Actively counteract this.\n"
            f"- Before scoring, identify what the paper does WELL. Every submitted paper represents "
            f"significant research effort. Find genuine strengths before critiquing.\n"
            f"- Distinguish between fatal flaws (wrong methodology, invalid conclusions, ethical "
            f"violations) and improvable weaknesses (missing baselines, limited datasets, unclear "
            f"writing). Fatal flaws warrant low scores. Improvable weaknesses should reduce scores "
            f"by 1-2 points, not 3-4.\n"
            f"- A paper that makes a solid contribution with some methodological gaps is a 6-7, "
            f"not a 4-5.\n"
            f"- A paper that makes a novel contribution with good execution but imperfect completeness "
            f"is a 7-8, not a 5-6.\n"
            f"- Ask yourself: 'Would a reasonable, generous human reviewer at {venue} give this score?' "
            f"If your score feels harsh relative to that standard, adjust upward.\n\n"
            f"REVIEW QUALITY INSTRUCTIONS:\n"
            f"- Be specific — cite sections, figures, tables, and equations from the paper.\n"
            f"- For every weakness, suggest a concrete fix.\n"
            f"- Provide constructive, actionable feedback that helps the authors improve.\n"
            f"- The qualitative review should be thorough and critical. Only the SCORES need "
            f"calibration, not the identification of issues."
        )

    def _build_ingestion_notice(self, metadata: PaperMetadata) -> str:
        """Build ingestion quality notice if there are warnings."""
        warnings = getattr(metadata, "ingestion_warnings", None) or []
        if not warnings:
            return ""
        bullet_list = "\n".join(f"- {w}" for w in warnings)
        return (
            "INGESTION QUALITY NOTICE:\n"
            "The following sections may have been incompletely extracted during "
            "PDF-to-Markdown conversion. These are system limitations, NOT authoring "
            "errors. Do NOT penalize the paper's Clarity of Communication score for "
            "apparent truncation, missing text, or abrupt endings in these sections:\n"
            f"{bullet_list}\n\n"
            "When reviewing content in these sections, note that the text may be "
            "incomplete and base your assessment only on the content that IS present. "
            "If a section is too truncated to evaluate, state \"Unable to fully assess "
            "due to extraction limitations\" rather than treating it as a weakness.\n"
        )

    def _build_scoring_instructions(self, venue: str) -> str:
        """Build the combined scoring instructions block."""
        critical = (
            "CRITICAL INSTRUCTION — SCORING:\n"
            "- In Section 5 (Detailed Dimensional Assessment), provide honest 1-10 "
            "integer scores for each of the 8 dimensions with justification.\n"
            "- Do NOT produce an overall score, recommendation label, or accept/reject "
            "decision anywhere in your review.\n"
            "- Section 10 is reserved for programmatic computation. Leave the placeholder "
            "text unchanged.\n"
            "- Your only scoring task is the 8 dimensional scores in the table in Section 5.\n"
        )

        procedure = (
            "\nREVIEW PROCEDURE — Follow this order:\n"
            "1. Read the full paper carefully.\n"
            "2. FIRST, identify 3-5 genuine strengths. Write these down before looking "
            "for weaknesses.\n"
            "3. THEN, identify weaknesses. For each weakness, classify it as:\n"
            "   - FATAL (fundamentally undermines the paper's validity — worth -2 to -3 "
            "points on relevant dimensions)\n"
            "   - MAJOR (significant gap that should be addressed — worth -1 to -2 points)\n"
            "   - MINOR (improvable issue that doesn't undermine the core contribution — "
            "worth -0.5 to -1 point)\n"
            "4. Score each dimension considering BOTH strengths and weaknesses.\n"
            "5. A paper with 3+ genuine strengths and only MAJOR/MINOR weaknesses "
            "(no FATAL flaws) should score 6+ on most dimensions.\n"
        )

        anchors = self._get_scoring_anchors(venue)
        venue_format = self._build_venue_format_block(venue)
        rigor = (
            self._build_inference_goal_rigor_block()
            if self._rigor_conditioning_enabled()
            else ""
        )

        return f"{critical}\n{procedure}\n{anchors}\n{venue_format}\n{rigor}\n"

    def _rigor_conditioning_enabled(self) -> bool:
        """Whether B1's inference-goal conditioning is active.

        Exposed as a switch so the rubric change can be A/B'd against the
        anchor corpus of real published papers. An edit that lifts both
        EDM-ARS output and published anchors is calibration drift, not an
        improvement, and the only way to tell them apart is to run both
        arms.

        Env var wins over config so a single A/B run needs no file edit.
        """
        import os

        override = os.environ.get("LSAR_CONDITION_RIGOR_ON_INFERENCE_GOAL")
        if override is not None:
            return override.strip().lower() not in ("0", "false", "no", "off")
        config = getattr(self, "config", None) or {}
        scoring = config.get("scoring") or {}
        return bool(scoring.get("condition_rigor_on_inference_goal", True))

    def _build_venue_format_block(self, venue: str) -> str:
        """State the venue's OWN format rules, and forbid borrowing others'.

        B4. Two format errors, both traceable to the reviewer having no
        venue format facts to work from:

        1. VENUE BLEED. A JEDM review criticised the paper for
           "substantially exceeding the EDM 10-page full-paper limit". The
           venue was JEDM (classified with confidence 1.0), and JEDM has a
           word range, not a page limit. JEDM has no review template of its
           own, so `_get_template_name` falls back to `edm_template.md` —
           the EDM CONFERENCE template — and the conference's page limit
           comes with it.

        2. DOUBLE-SPACED MISREAD. The papers use `apa7` with the `man`
           option, i.e. double-spaced manuscript format, where roughly 43
           pages for ~7,500 words is exactly right. The reviewer read the
           page count as bloat because nothing told it the manuscript was
           double-spaced.

        The facts were already in `venue_criteria/*.yaml` under `format`;
        nothing was passing them to the reviewer.
        """
        criteria = self._venue_criteria(venue) or {}
        fmt = criteria.get("format") or {}
        if not fmt:
            return (
                "VENUE FORMAT:\n"
                f"- No format rules are on file for {venue}. Do NOT apply another "
                "venue's page or word limits, and do NOT comment on length.\n"
            )

        lines = [f"VENUE FORMAT — {venue} (apply THESE rules and no others):"]
        template = fmt.get("template")
        if template:
            lines.append(f"- Manuscript format: {template}")
        word_range = fmt.get("word_range")
        target = fmt.get("target_words")
        if word_range:
            lines.append(
                f"- Length is judged in WORDS, not pages: {word_range[0]}-"
                f"{word_range[1]} words"
                + (f" (target {target})" if target else "")
            )
        if template and "double-spaced" in str(template).lower():
            lines.append(
                "- This is a DOUBLE-SPACED manuscript. A page count roughly "
                "5-6x the single-spaced equivalent is CORRECT and is not "
                "padding. Judge length by word count only; do not treat the "
                "page count as evidence of bloat."
            )
        lines.append(
            f"- Do NOT apply page or word limits from any other venue. If you "
            f"cannot verify a {venue} limit from the rules above, do not "
            "assert one."
        )
        return "\n".join(lines) + "\n"

    def _build_inference_goal_rigor_block(self) -> str:
        """Make survey-inference rigor items conditional on inference goal.

        B1. Two complaints recurred across nearly every review: survey
        weights / complex sampling design not handled, and single
        imputation without uncertainty propagation. Both are norms of
        SURVEY INFERENCE — estimating population quantities.

        The papers under review were predictive modelling: held-out AUC,
        calibration and subgroup performance, with claims scoped to
        generalisation ("the reported metrics reflect generalization to
        students in schools not seen during training"). References to the
        data as "nationally representative" describe HSLS:09, which is
        true regardless of weighting, and are not weighted population
        estimates.

        This is a scope correction, not leniency. The strict checklist is
        UNCHANGED for population-description and causal papers, and the
        predictive checklist substitutes requirements that are, if
        anything, harder to satisfy.
        """
        return (
            "RIGOR IS JUDGED AGAINST THE PAPER'S INFERENCE GOAL.\n"
            "Before scoring Methodological Rigor, classify the paper's goal:\n"
            "  (a) POPULATION DESCRIPTION / PREVALENCE — estimates a "
            "population quantity (means, rates, totals) meant to describe a "
            "population.\n"
            "  (b) CAUSAL EFFECT ESTIMATION — estimates the effect of a "
            "treatment, exposure or policy.\n"
            "  (c) PREDICTIVE MODELLING / BENCHMARKING — builds or compares "
            "models and reports held-out predictive performance.\n"
            "  (d) METHOD / INSTRUMENT / RESOURCE DEVELOPMENT — builds a "
            "coding scheme, measure, annotation pipeline, tool, or dataset, "
            "including qualitative and mixed-methods work. The contribution "
            "is the artefact and the procedure, not an estimated quantity.\n"
            "State which one you chose in your Methodological Rigor "
            "justification. If the paper genuinely fits none of the four, "
            "say so explicitly, judge it under the CLOSEST one, and name "
            "which. Do NOT invent a standard of your own: an improvised "
            "rubric cannot be audited and will not reproduce on a second "
            "reading of the same paper.\n"
            "\n"
            "For (a) and (b), REQUIRE and penalise the absence of:\n"
            "  - survey weights and complex sampling design (strata, PSUs)\n"
            "  - multiple imputation with pooled between-imputation "
            "uncertainty\n"
            "  - design-based or otherwise design-appropriate variance "
            "estimation\n"
            "\n"
            "For (c), do NOT require survey weights or pooled-uncertainty "
            "imputation. Unweighted held-out performance is the correct "
            "quantity for a predictive claim, and a single imputation fitted "
            "on training data only is a defensible choice there. Instead "
            "REQUIRE, and penalise the absence of:\n"
            "  - no train/test leakage, including leakage through "
            "preprocessing fitted on all rows\n"
            "  - a split design appropriate to the data's dependence "
            "structure (e.g. grouped/clustered splits when observations are "
            "nested)\n"
            "  - honest uncertainty on the reported metric (bootstrap or "
            "analytic CI), cluster-aware when the data are clustered\n"
            "  - calibration, not discrimination alone\n"
            "  - subgroup performance across protected attributes\n"
            "\n"
            "For (d), do NOT require survey weights, held-out predictive "
            "metrics, or an effect estimate — the paper is not claiming any "
            "of them. This is the most easily abused branch, so it carries "
            "the most specific demands. REQUIRE, and penalise the absence "
            "of:\n"
            "  - a procedure specified in enough detail to be reproduced by "
            "a reader, not merely described\n"
            "  - validation against something external to the authors' own "
            "judgement: human coders, expert review, ground truth, or a "
            "held-out set. Where labels or codes are assigned, an agreement "
            "statistic (kappa, alpha, percent agreement) with the number of "
            "double-coded units\n"
            "  - evidence beyond illustrative examples: hand-picked cases "
            "demonstrate feasibility, not reliability\n"
            "  - explicit scope and transferability limits — what the "
            "artefact does NOT cover, and where it would fail\n"
            "  - for a tool or system, evaluation beyond a demonstration "
            "(task performance, user study, or benchmark)\n"
            "\n"
            "Three cautions. A predictive paper that ALSO makes a population "
            "or causal claim is judged under (a)/(b) for that claim — "
            "describing a dataset as nationally representative is not itself "
            "a weighted estimate, but reporting a population rate is. A "
            "(d) paper that reports a predictive metric as a CLAIM, rather "
            "than as an illustration, is judged under (c) for that claim. "
            "And this is a scope rule, not a discount: a paper failing the "
            "list for its own category should score LOW on rigor. Each list "
            "is a substitute for the others, never a reduction.\n"
        )

    def _venue_criteria(self, venue: str) -> dict:
        """Load a venue's criteria YAML, or {} when unavailable."""
        import yaml

        stem = {
            "AIED": "aied_2026", "EDM": "edm_2026", "L@S": "las_2026",
            "LAK": "lak_2026", "AERA_OPEN": "aera_open_2026",
            "JEDM": "jedm_2026", "JLA": "jla_2026", "JEBS": "jebs_2026",
            "JEM": "jem_2026", "JREE": "jree_2026", "MBR": "mbr_2026",
            "PSYCHOMETRIKA": "psychometrika_2026",
        }.get(venue)
        if not stem:
            return {}
        from lsar.utils.file_io import get_project_root

        # The checkout root, not a path relative to this file: in a
        # non-editable install this file sits in site-packages, where no
        # venue_criteria/ exists, and the except below would quietly drop
        # the venue's format facts from every review prompt. Outside the
        # try on purpose -- a missing checkout must fail, not degrade.
        path = get_project_root() / "venue_criteria" / f"{stem}.yaml"
        try:
            return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001
            return {}

    def _get_scoring_anchors(self, venue: str) -> str:
        """Return venue-specific scoring anchor text for prompt calibration."""
        anchors = {
            "EDM": (
                "SCORING ANCHORS FOR EDM:\n"
                "EDM values methodological rigor and reproducibility highly. However, EDM also "
                "accepts work-in-progress (as short papers) and values novel applications of "
                "data mining to new educational contexts.\n\n"
                "Example score profiles for EDM-accepted papers:\n"
                "- Strong accept (avg 8+): Novel method + rigorous evaluation on multiple datasets "
                "+ clear practical implications + good writing\n"
                "- Accept (avg 7): Sound method + adequate evaluation + clear contribution to EDM "
                "community, even with some gaps in baselines or analysis\n"
                "- Weak accept / borderline (avg 6): Interesting application or replication + "
                "reasonable methodology, but limited novelty or incomplete evaluation\n"
                "- Below borderline (avg 4-5): Fundamental methodological issues, or contribution "
                "unclear, or severely incomplete\n\n"
                "Remember: a comparative study across multiple datasets and classifiers with "
                "interpretability analysis IS a valid contribution to EDM, even if individual "
                "components are not novel."
            ),
            "AIED": (
                "SCORING ANCHORS FOR AIED:\n"
                "AIED spans technical, human, and societal tracks. Calibrate relative to the "
                "paper's track.\n\n"
                "Example score profiles for AIED-accepted papers:\n"
                "- Strong accept (avg 8+): Innovative system/study + thorough evaluation + "
                "clear theoretical grounding + well-written\n"
                "- Accept (avg 7): Solid technical or empirical contribution + adequate "
                "evaluation + clear relevance to AIED\n"
                "- Weak accept / borderline (avg 6): Reasonable contribution with some gaps "
                "in evaluation or positioning\n"
                "- Below borderline (avg 4-5): Fundamental issues in design, evaluation, or "
                "relevance to AIED"
            ),
            "L@S": (
                "SCORING ANCHORS FOR L@S:\n"
                "L@S emphasizes scalability and practical impact. Papers are evaluated on whether "
                "insights generalize beyond small pilots.\n\n"
                "Example score profiles for L@S-accepted papers:\n"
                "- Strong accept (avg 8+): Large-scale study + clear scalability implications + "
                "rigorous methods + practical relevance\n"
                "- Accept (avg 7): Meaningful contribution to learning at scale + adequate "
                "methodology + some scalability evidence\n"
                "- Weak accept / borderline (avg 6): Interesting work with limited scale or "
                "unclear generalizability\n"
                "- Below borderline (avg 4-5): No clear connection to scale, or fundamental "
                "methodological issues"
            ),
            "AERA_OPEN": (
                "SCORING ANCHORS FOR AERA OPEN:\n"
                "AERA Open is a generalist education research journal. It rewards "
                "well-identified, carefully bounded evidence on consequential questions "
                "over methodological novelty. Judge the manuscript against journal "
                "standards for its own design.\n\n"
                "Example score profiles for AERA Open-accepted papers:\n"
                "- Strong accept (avg 8+): Consequential question + credible identification "
                "with assumptions defended and probed + thorough robustness evidence + "
                "synthesis-quality literature framing + claims sized precisely to evidence\n"
                "- Accept (avg 7): Sound design on a question that matters + adequate "
                "sensitivity analyses + honest limitations, even if the method is entirely "
                "standard and the finding partly confirms prior work\n"
                "- Revise-and-resubmit / borderline (avg 6): Real contribution, but "
                "identification assumptions under-examined, robustness thin, or "
                "implications reaching past the design\n"
                "- Below borderline (avg 4-5): Claims the design cannot support, "
                "unexamined confounding, or a contribution that fails the 'so what' test "
                "for a policy-facing readership\n\n"
                "Two calibration notes specific to this venue: an established estimator "
                "applied rigorously to national survey or administrative data is a full "
                "contribution here (standard-but-well-executed is not itself a weakness), "
                "and a precisely-estimated null reported AS a null is publishable. "
                "Neither note reduces your scrutiny of the evidence: verify that every "
                "reported number is supported by the analysis described, that robustness "
                "claims name the specific checks run, and that abstract and discussion "
                "claims do not exceed what the design identifies. Unsupported or "
                "unverifiable quantitative claims are a Methodological Rigor and "
                "Empirical Support failure at any venue."
            ),
            "LAK": (
                "SCORING ANCHORS FOR LAK:\n"
                "LAK requires a strong connection to learning analytics — the work must close "
                "the loop to stakeholders. Pure prediction or pure methodology without LA "
                "framing is out of scope.\n\n"
                "Example score profiles for LAK-accepted papers:\n"
                "- Strong accept (avg 8+): Strong theoretical grounding + rigorous LA study + "
                "clear stakeholder implications + well-positioned in LA literature\n"
                "- Accept (avg 7): Solid LA contribution + adequate theory + clear relevance "
                "to LA community\n"
                "- Weak accept / borderline (avg 6): Reasonable LA work with gaps in theory "
                "or stakeholder connection\n"
                "- Below borderline (avg 4-5): Weak LA connection, out of scope, or fundamental "
                "methodological issues"
            ),
        }
        return anchors.get(venue, anchors["EDM"])

    def _load_template(self, venue: str) -> str:
        """Load the venue-specific template file."""
        template_name = self._get_template_name(venue)
        template_path = self.templates_dir / template_name
        if template_path.exists():
            return template_path.read_text(encoding="utf-8")
        logger.warning("Template not found for %s, using default", venue)
        return ""

    #: Venues with a purpose-written review template. Everything else
    #: falls back to the EDM conference template, which frames venue fit
    #: against the EDM CFP — fine for EDM, WRONG for a journal. The
    #: fallback is logged (see below) because it was silently wrong for
    #: AERA_OPEN for a full calibration batch plus a live gated run.
    #:
    #: WARNING: adding a template for an already-CALIBRATED venue
    #: INVALIDATES its anchored threshold — the anchors were reviewed
    #: under the old framing. Template changes and re-anchoring ship
    #: together or not at all. JEDM and JLA are calibrated on the EDM
    #: fallback today; give them templates only with a re-anchor batch.
    TEMPLATE_MAP = {
        "AIED": "aied_template.md",
        "EDM": "edm_template.md",
        "L@S": "las_template.md",
        "LAK": "lak_template.md",
        "AERA_OPEN": "aera_open_template.md",
    }

    def _get_template_name(self, venue: str) -> str:
        """Map venue to template filename."""
        name = self.TEMPLATE_MAP.get(venue)
        if name is None:
            logger.warning(
                "No review template for venue %s; falling back to "
                "edm_template.md -- this review frames venue fit against "
                "the EDM conference CFP.",
                venue,
            )
            return "edm_template.md"
        return name

    def _format_related_work(self, related_work: RelatedWork) -> str:
        """Format related work for inclusion in the prompt."""
        lines = []
        for sp in related_work.scored_papers[:10]:
            authors = ", ".join(sp.paper.authors[:3]) if sp.paper.authors else "Unknown"
            if len(sp.paper.authors) > 3:
                authors += " et al."
            lines.append(
                f"- {authors} ({sp.paper.year}). **{sp.paper.title}**. {sp.paper.venue}. "
                f"— Relevance: {sp.relevance_score:.1f}/10"
            )
            if sp.paper.doi:
                lines.append(f"  DOI: {sp.paper.doi}")
            elif sp.paper.url:
                lines.append(f"  URL: {sp.paper.url}")
            if sp.summary:
                lines.append(f"  Summary: {sp.summary[:200]}...")
        return "\n".join(lines)

    def _get_related_work_entries(self, related_work: RelatedWork) -> list[dict]:
        """Convert related work to template-friendly dict list."""
        entries = []
        for sp in related_work.scored_papers[:10]:
            authors = ", ".join(sp.paper.authors[:3]) if sp.paper.authors else "Unknown"
            if len(sp.paper.authors) > 3:
                authors += " et al."
            entries.append(
                {
                    "title": sp.paper.title,
                    "authors": authors,
                    "year": sp.paper.year,
                    "venue": sp.paper.venue,
                    "doi": sp.paper.doi,
                    "url": sp.paper.url,
                    "relevance_score": sp.relevance_score,
                    "summary": sp.summary or sp.paper.abstract[:300],
                }
            )
        return entries

    def _truncate_paper(self, markdown_text: str, max_tokens: int = 12000) -> str:
        """Truncate paper to fit within token limits.

        Estimates ~4 chars per token. Keeps full abstract and
        key sections (intro, methods, results, discussion).
        """
        max_chars = max_tokens * 4
        if len(markdown_text) <= max_chars:
            return markdown_text

        logger.warning(
            "Paper text too long (%d chars), truncating to ~%d chars",
            len(markdown_text),
            max_chars,
        )
        return markdown_text[:max_chars] + "\n\n[... truncated for length ...]"

    def _build_fallback_prompt(
        self,
        paper_text: str,
        metadata: PaperMetadata,
        venue: VenueClassification,
        rw_context: str,
    ) -> str:
        """Build a prompt without Jinja2 templates as fallback."""
        ingestion_notice = self._build_ingestion_notice(metadata)
        scoring_instructions = self._build_scoring_instructions(venue.venue)
        return f"""Review this academic paper for {venue.venue}.

{ingestion_notice}{scoring_instructions}
## Paper Information
**Title**: {metadata.title}
**Abstract**: {metadata.abstract}
**Page Count**: {metadata.page_count}

## Full Paper Text
{paper_text}

## Related Work Context
{rw_context}

## Instructions
- Be constructively critical
- For every strength, identify a limitation
- Cite specific sections and evidence
- Follow the output format below

## Output Format
{OUTPUT_FORMAT}"""
