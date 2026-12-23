"""Tri-Track 8-Dimension Rubrics & Adversarial Referee Personas (`qmar/rubrics.py`).

Defines non-compensatory evaluation dimensions across all 3 quantitative tracks
(`empirical`, `methodology`, `meta_analysis`), pairing 2 universal anti-AI-slop
dimensions (`D1` Substantive Necessity, `D2` Citation Entailment) with 6 track-core
scientific rigor dimensions (`D3`..`D8`), plus 5 structured referee personas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from qmar.models import TrackType


@dataclass(frozen=True)
class RubricDimension:
    """Single scored QMAR rubric dimension (1.0 - 10.0 scale)."""

    id: str
    label: str
    weight: float
    non_compensatory: bool
    anchor_9_10: str
    anchor_6_7: str
    anchor_1_4: str


UNIVERSAL_ANTI_SLOP_DIMENSIONS: tuple[RubricDimension, ...] = (
    RubricDimension(
        id="substantive_necessity_and_nontriviality",
        label="Substantive Necessity & Non-Triviality",
        weight=1.35,
        non_compensatory=True,
        anchor_9_10=(
            "Addresses a genuinely consequential, non-trivial scientific or methodological "
            "problem; situates results deeply against the strongest prior studies/syntheses; "
            "delivers non-obvious insight rather than mechanical pipeline execution."
        ),
        anchor_6_7=(
            "Addresses a meaningful question with solid domain grounding and clear comparison "
            "to prior work, though contribution is moderately incremental."
        ),
        anchor_1_4=(
            "Mechanically correct analysis of a trivial/tautological question, toy DGP, or "
            "shallow secondary table reanalysis lacking deep domain theory or comparison to "
            "the source review/benchmark."
        ),
    ),
    RubricDimension(
        id="citation_entailment_and_literature_focus",
        label="Citation Entailment & Literature Focus",
        weight=1.20,
        non_compensatory=True,
        anchor_9_10=(
            "Every cited reference is topically entailed and substantively integrated; "
            "foundational domain theories and prior reviews/benchmarks are accurately cited "
            "with zero peripheral citation stuffing."
        ),
        anchor_6_7=(
            "Appropriate, focused bibliography covering core domain and methodological "
            "literature with minor omissions and no off-topic padding."
        ),
        anchor_1_4=(
            "Contains peripheral/off-domain methodological citation padding, bulk ungrounded "
            "citation dumps, or invokes named theories/source datasets without formal citations."
        ),
    ),
)


TRACK_CORE_DIMENSIONS: dict[TrackType, tuple[RubricDimension, ...]] = {
    "empirical": (
        RubricDimension(
            id="identification_and_estimand_clarity",
            label="Identification & Estimand Clarity",
            weight=1.40,
            non_compensatory=True,
            anchor_9_10=(
                "Target estimand (ATE, ATT, LATE, RD cutoff effect, or out-of-sample predictive "
                "generalization target) is formally defined; identification assumptions are "
                "explicitly stated, defended in context, and stress-tested."
            ),
            anchor_6_7=(
                "Clear research question and estimand with stated assumptions and appropriately "
                "bounded causal vs. associational language."
            ),
            anchor_1_4=(
                "Conflates associational correlations with causal effects, leaves estimand "
                "ambiguous, or makes policy claims unsupported by the design."
            ),
        ),
        RubricDimension(
            id="research_design_and_inference_rigor",
            label="Inference-Goal-Conditioned Design Rigor",
            weight=1.40,
            non_compensatory=True,
            anchor_9_10=(
                "Estimator, variance estimation, and validation split match the inference goal "
                "(complex survey weights/strata/PSUs for population/causal claims; cluster-aware "
                "zero-leakage splits + calibration for predictive claims)."
            ),
            anchor_6_7=(
                "Sound design and appropriate uncertainty quantification for the stated goal "
                "with minor secondary limitations candidly noted."
            ),
            anchor_1_4=(
                "Ignores clustering/survey design on population claims, exhibits train-test "
                "preprocessing leakage, or uses invalid standard errors."
            ),
        ),
        RubricDimension(
            id="measurement_missingness_and_uncertainty",
            label="Measurement, Missingness & Uncertainty Accounting",
            weight=1.15,
            non_compensatory=True,
            anchor_9_10=(
                "Construct operationalization and psychometric reliability are validated; "
                "attrition and missing data are transparently accounted for with principled "
                "uncertainty propagation."
            ),
            anchor_6_7=(
                "Clear variable definitions, sample flow accounting, and defensible missing-data "
                "handling."
            ),
            anchor_1_4=(
                "Opaque sample attrition, unexamined informative missingness, or unvalidated "
                "proxy measures."
            ),
        ),
        RubricDimension(
            id="diagnostic_and_robustness_honesty",
            label="Diagnostic & Sensitivity Honesty",
            weight=1.20,
            non_compensatory=True,
            anchor_9_10=(
                "Reports full design diagnostics (balance/overlap, pre-trends, weak-IV/AR CIs, "
                "unmeasured-confounding E-values/bounds, or subgroup calibration), including "
                "negative or attenuating checks."
            ),
            anchor_6_7=(
                "Includes relevant robustness checks and reports attenuating findings honestly."
            ),
            anchor_1_4=(
                "Omits standard falsification/diagnostic checks, cherry-picks specifications, "
                "or hides failed diagnostics."
            ),
        ),
        RubricDimension(
            id="domain_theoretical_and_policy_impact",
            label="Domain Theoretical Grounding & Practical Impact",
            weight=1.10,
            non_compensatory=False,
            anchor_9_10=(
                "Deeply grounded in substantive domain mechanisms; interprets effect magnitudes "
                "on practical/policy scales with concrete, well-bounded implications."
            ),
            anchor_6_7=("Solid domain framing and practical magnitude interpretation."),
            anchor_1_4=(
                "Thin generic framing or overblown policy prescriptions detached from effect sizes."
            ),
        ),
        RubricDimension(
            id="communication_clarity_and_reproducibility",
            label="Communication Clarity, Display Fidelity & Reproducibility",
            weight=1.10,
            non_compensatory=True,
            anchor_9_10=(
                "Crisp, non-repetitive prose; self-contained publication-grade tables/figures "
                "matching in-text numbers 100%; transparent data/code reproducibility."
            ),
            anchor_6_7=(
                "Well-organized manuscript and readable displays with intact internal consistency."
            ),
            anchor_1_4=(
                "Cross-section boilerplate repetition, table-vs-prose discrepancies, unresolved "
                "placeholders/unverified values, or unreadable displays."
            ),
        ),
    ),
    "methodology": (
        RubricDimension(
            id="mathematical_and_estimand_correctness",
            label="Mathematical Correctness, Regularity Conditions & Estimand",
            weight=1.45,
            non_compensatory=True,
            anchor_9_10=(
                "Formal target estimand, notation, regularity conditions, variance/SE formulas, "
                "and analytical propositions/proofs are mathematically exact and verifiable."
            ),
            anchor_6_7=(
                "Mathematically sound formulation and accurate estimator definitions with minor "
                "expository gaps."
            ),
            anchor_1_4=(
                "Incorrect formulas/proofs, unstated regularity assumptions used silently, "
                "conflated cluster vs. individual estimands, or unverified estimator code."
            ),
        ),
        RubricDimension(
            id="ademp_simulation_and_mcse_rigor",
            label="Preregistered ADEMP Design & Morris et al. MCSE Sizing",
            weight=1.35,
            non_compensatory=True,
            anchor_9_10=(
                "Complete Morris et al. (2019) ADEMP structure; replication count R derived "
                "from target MCSE; cell-level MCSEs, convergence rates, bias, RMSE, coverage, "
                "and interval widths reported across a realistic factorial grid."
            ),
            anchor_6_7=(
                "Structured simulation covering realistic regimes with adequate replications "
                "and Monte Carlo uncertainty reporting."
            ),
            anchor_1_4=(
                "Ad-hoc toy simulation grid, omitted MCSEs or non-convergence rates, or "
                "invoked paired contrasts never displayed in tables."
            ),
        ),
        RubricDimension(
            id="boulesteix_neutrality_and_competitor_parity",
            label="Boulesteix Neutrality, Tuning Parity & Non-Win Boundary",
            weight=1.35,
            non_compensatory=True,
            anchor_9_10=(
                "Compares strong state-of-the-art competitors with identical tuning/information "
                "budgets across each method's home regime AND explicitly maps breakdown/non-win "
                "regimes without overclaiming differences inside 2xMCSE."
            ),
            anchor_6_7=(
                "Fair baseline selection and balanced interpretation acknowledging regime trade-offs."
            ),
            anchor_1_4=(
                "Strawman or crippled baselines, asymmetric information/tuning budgets, or "
                "universal-superiority claims from favorable cells / within 2xMCSE noise."
            ),
        ),
        RubricDimension(
            id="empirical_illustration_and_scope_discipline",
            label="Empirical Illustration Honesty & Scope Discipline",
            weight=1.15,
            non_compensatory=True,
            anchor_9_10=(
                "Real-data illustration demonstrates workflow and method divergence realistically "
                "without pretending unknown empirical ground truth proves estimator accuracy or "
                "making unhedged causal claims."
            ),
            anchor_6_7=(
                "Appropriate real-data application with candid scope and assumption discussion."
            ),
            anchor_1_4=(
                "Treats real-data point-estimate differences as proof of bias reduction without "
                "ground truth, or ignores clustering/weights in the illustration."
            ),
        ),
        RubricDimension(
            id="practitioner_decision_guidance",
            label="Regime-Conditional Practitioner Decision Guidance",
            weight=1.05,
            non_compensatory=False,
            anchor_9_10=(
                "Provides concrete decision rules keyed strictly to observable sample features "
                "(e.g., K, M, ICC, cluster size, attrition rate), never unobservable truth."
            ),
            anchor_6_7=("Clear practical recommendations tied to study characteristics."),
            anchor_1_4=(
                "Vague boilerplate advice or circular rules requiring knowledge of true parameters."
            ),
        ),
        RubricDimension(
            id="communication_clarity_and_reproducibility",
            label="Communication Clarity, Display Fidelity & Reproducibility",
            weight=1.15,
            non_compensatory=True,
            anchor_9_10=(
                "Tight mathematical exposition, complete self-contained benchmark tables/figures "
                "(with MCSEs), verified reference-package parity, and reproducible code/seeds."
            ),
            anchor_6_7=(
                "Clear exposition and consistent tables/figures with documented software versions."
            ),
            anchor_1_4=(
                "Repetitive boilerplate, missing tables/contrasts cited in text, duplicate labels, "
                "or unverified custom code."
            ),
        ),
    ),
    "meta_analysis": (
        RubricDimension(
            id="prisma_mars_transparency_and_coding_provenance",
            label="PRISMA 2020 / APA MARS Transparency & Coding Provenance",
            weight=1.35,
            non_compensatory=True,
            anchor_9_10=(
                "Exact PRISMA 2020 stage conservation, transparent inclusion/exclusion & risk-of-bias "
                "criteria (or candid disclosure + complete primary-study table for curated reanalyses "
                "with zero fake screening claims), and verified effect coding provenance."
            ),
            anchor_6_7=(
                "Consistent PRISMA reporting, clear study characteristics, and transparent coding rules."
            ),
            anchor_1_4=(
                "PRISMA arithmetic mismatches, secondary table reanalysis misframed with fake search "
                "stages, omitted primary-study characteristics, or unverified extractions."
            ),
        ),
        RubricDimension(
            id="effect_size_calculus_and_polarity_rigor",
            label="Effect-Size Calculus, Variance Formulas & Polarity Harmonization",
            weight=1.30,
            non_compensatory=True,
            anchor_9_10=(
                "Exact unbiased effect-size & sampling-variance estimators (Hedges g J(df), cluster "
                "ICC adjustment, log-OR/GLMM, Fisher z) with documented polarity harmonization and "
                "conversion assumptions."
            ),
            anchor_6_7=(
                "Appropriate effect metric, variance calculation, and outcome direction alignment."
            ),
            anchor_1_4=(
                "Unharmonized outcome polarities, flawed variance formulas, or unverified study "
                "aggregates lying outside constituent bounds."
            ),
        ),
        RubricDimension(
            id="dependence_modeling_and_small_sample_inference",
            label="Dependence Modeling (CHE-CR2 / MASEM / NMA) & Small-df Inference",
            weight=1.40,
            non_compensatory=True,
            anchor_9_10=(
                "Principled handling of within-study dependence (3-level CHE + clubSandwich CR2 "
                "Satterthwaite CIs/HTZ tests with rho sensitivity sweep, Stage 1-2 WLS MASEM, or "
                "multi-arm NMA inconsistency checks) and strict caution when df_Satt < 4."
            ),
            anchor_6_7=(
                "Accounts properly for nested/dependent effects with appropriate small-sample SEs."
            ),
            anchor_1_4=(
                "Pools M > K nested effect sizes under naive independence, ignores multi-arm "
                "covariance, or overinterprets HTZ F-tests with df < 4."
            ),
        ),
        RubricDimension(
            id="heterogeneity_pi_and_bias_triangulation",
            label="Heterogeneity, 95% Prediction Interval & Publication-Bias Triangulation",
            weight=1.35,
            non_compensatory=True,
            anchor_9_10=(
                "Reports tau/omega, multilevel I^2, AND 95% Prediction Interval (distinguishing "
                "proportional I^2 from absolute dispersion), paired with multi-method bias "
                "triangulation (variance-stabilized/CR2 Egger, selection models, s-value/worst-case "
                "attenuation, leave-one-study-out)."
            ),
            anchor_6_7=(
                "Reports tau, 95% PI, and complementary publication-bias sensitivity analyses."
            ),
            anchor_1_4=(
                "Omits 95% Prediction Interval, equates I^2 with absolute spread, or claims 'no "
                "publication bias' from a single underpowered test or naive SMD-on-SE regression."
            ),
        ),
        RubricDimension(
            id="substantive_theoretical_synthesis_and_moderator_depth",
            label="Substantive Theoretical Synthesis & Ecological-Boundary Moderator Depth",
            weight=1.35,
            non_compensatory=True,
            anchor_9_10=(
                "Deep domain-theoretical integration comparing findings directly against landmark "
                "prior syntheses; coherent confirmatory vs. exploratory moderator framing; complete "
                "interpretation of all subgroups (including reference levels) respecting within- vs. "
                "between-study ecological boundaries."
            ),
            anchor_6_7=(
                "Solid theoretical framing, coherent moderator interpretation, and ecological caution."
            ),
            anchor_1_4=(
                "Superficial statistical report lacking domain synthesis, omits reference-category "
                "or anomalous subgroup interpretation, contradicts confirmatory/exploratory labels, "
                "or commits ecological fallacy."
            ),
        ),
        RubricDimension(
            id="communication_clarity_and_reproducibility",
            label="Communication Clarity, Display Fidelity & Reproducibility",
            weight=1.15,
            non_compensatory=True,
            anchor_9_10=(
                "Concise non-repetitive synthesis prose; complete study/pooled/moderator/sensitivity "
                "tables and collision-free PRISMA/forest(+PI)/funnel plots; 100% verified numbers."
            ),
            anchor_6_7=(
                "Clear prose and accurate tables/figures with consistent cross-references."
            ),
            anchor_1_4=(
                "Heavy cross-section repetition, duplicate equation labels, omitted subgroup rows in "
                "tables, or printed disclaimers that displayed aggregates are unverified."
            ),
        ),
    ),
}


def get_track_dimensions(track: TrackType) -> tuple[RubricDimension, ...]:
    """Return the 8 rubric dimensions (2 universal anti-slop + 6 track core) for `track`."""
    if track not in TRACK_CORE_DIMENSIONS:
        raise ValueError(
            f"Unknown track {track!r}; expected one of {sorted(TRACK_CORE_DIMENSIONS)}."
        )
    return UNIVERSAL_ANTI_SLOP_DIMENSIONS + TRACK_CORE_DIMENSIONS[track]


@dataclass(frozen=True)
class RefereePersona:
    """Adversarial referee persona definition for QMAR sequential panel draws."""

    persona_id: str
    label: str
    focus_mandate: str


REFEREE_PERSONAS: tuple[RefereePersona, ...] = (
    RefereePersona(
        persona_id="referee_1_domain_synthesis",
        label="Referee 1 (Domain Theory, Necessity & Literature Entailment Editor)",
        focus_mandate=(
            "Scrutinize substantive necessity, non-triviality, comparison against foundational "
            "domain theories and prior landmark studies/reviews, completeness of subgroup/domain "
            "interpretation, and whether every citation is genuinely entailed vs. padded."
        ),
    ),
    RefereePersona(
        persona_id="referee_2_quant_methodology",
        label="Referee 2 (Quantitative Identification, Mathematical & Statistical Specialist)",
        focus_mandate=(
            "Scrutinize mathematical formulas, target estimands, identification assumptions, "
            "ADEMP/MCSE simulation neutrality (or CHE-CR2/MASEM/NMA dependence & 95% PI rigor, "
            "or complex survey/causal variance estimation), and small-sample breakdown limits."
        ),
    ),
    RefereePersona(
        persona_id="referee_3_forensic_reproducibility",
        label="Referee 3 (Forensic Claims, Display Fidelity & Reproducibility Auditor)",
        focus_mandate=(
            "Cross-examine every quantitative claim against displayed tables/figures; check for "
            "undisplayed contrasts cited in text, self-reported unverified aggregates, omitted "
            "reference categories, confirmatory-vs-exploratory contradictions, cross-section "
            "boilerplate repetition, and causal/ecological overclaiming."
        ),
    ),
    RefereePersona(
        persona_id="referee_4_skeptical_gatekeeper",
        label="Referee 4 (Skeptical Flagship Gatekeeper)",
        focus_mandate=(
            "Apply strict flagship desk-review standards: test whether polished technical "
            "formatting masks shallow contribution, strawman comparisons, or unresolved defects."
        ),
    ),
    RefereePersona(
        persona_id="referee_5_editorial_arbiter",
        label="Referee 5 (Associate Editor & Practical-Impact Arbiter)",
        focus_mandate=(
            "Synthesize methodological validity, substantive payoff, practitioner guidance, "
            "and readiness for publication without major structural rework."
        ),
    ),
)


def map_to_legacy_lsar_8d(
    track: TrackType,
    dim_medians: dict[str, float],
) -> list[dict[str, Any]]:
    """Map QMAR v2 track dimensions onto legacy 8-D LSAR dimension names for backwards shims."""
    d1 = dim_medians.get("substantive_necessity_and_nontriviality", 5.0)
    d2 = dim_medians.get("citation_entailment_and_literature_focus", 5.0)
    d8 = dim_medians.get("communication_clarity_and_reproducibility", 5.0)

    if track == "methodology":
        rigor = 0.5 * (
            dim_medians.get("mathematical_and_estimand_correctness", 5.0)
            + dim_medians.get("boulesteix_neutrality_and_competitor_parity", 5.0)
        )
        emp = 0.5 * (
            dim_medians.get("ademp_simulation_and_mcse_rigor", 5.0)
            + dim_medians.get("empirical_illustration_and_scope_discipline", 5.0)
        )
        impact = dim_medians.get("practitioner_decision_guidance", 5.0)
        theory = 0.5 * (d2 + dim_medians.get("mathematical_and_estimand_correctness", 5.0))
    elif track == "meta_analysis":
        rigor = 0.5 * (
            dim_medians.get("effect_size_calculus_and_polarity_rigor", 5.0)
            + dim_medians.get("dependence_modeling_and_small_sample_inference", 5.0)
        )
        emp = 0.5 * (
            dim_medians.get("prisma_mars_transparency_and_coding_provenance", 5.0)
            + dim_medians.get("heterogeneity_pi_and_bias_triangulation", 5.0)
        )
        impact = dim_medians.get("substantive_theoretical_synthesis_and_moderator_depth", 5.0)
        theory = 0.5 * (d2 + impact)
    else:
        rigor = 0.5 * (
            dim_medians.get("identification_and_estimand_clarity", 5.0)
            + dim_medians.get("research_design_and_inference_rigor", 5.0)
        )
        emp = 0.5 * (
            dim_medians.get("measurement_missingness_and_uncertainty", 5.0)
            + dim_medians.get("diagnostic_and_robustness_honesty", 5.0)
        )
        impact = dim_medians.get("domain_theoretical_and_policy_impact", 5.0)
        theory = 0.5 * (d2 + impact)

    mapped = [
        ("Relevance", round(0.5 * (d1 + d2), 1)),
        ("Novelty", round(d1, 1)),
        ("Theoretical/Conceptual Grounding", round(theory, 1)),
        ("Methodological Rigor", round(rigor, 1)),
        ("Empirical Support / Results", round(emp, 1)),
        ("Significance & Impact", round(impact, 1)),
        ("Ethics, Fairness & Equity", round(min(10.0, max(1.0, 0.5 * (emp + d8))), 1)),
        ("Clarity of Communication", round(d8, 1)),
    ]
    return [
        {"name": name, "score": int(round(val)), "continuous_score": val, "justification": ""}
        for name, val in mapped
    ]
