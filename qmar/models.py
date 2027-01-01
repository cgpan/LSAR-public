"""Core typed data models for QMAR v2.0.0 Five-Gate Gatekeeper."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

TrackType = Literal["empirical", "methodology", "meta_analysis"]
EditorialVerdict = Literal["ACCEPT", "MINOR_REVISION", "MAJOR_REVISION", "DESK_REJECT"]
#: `NOT_CHECKED` marks a check that could not run (nothing was found, but nothing was tested).
ForensicSeverity = Literal["HARD_FAIL", "MAJOR_WARNING", "NOT_CHECKED", "INFO"]
#: `INCOMPLETE`: no problem was found, but at least one check could not run. Never `CLEAN`.
ForensicStatus = Literal["CLEAN", "INCOMPLETE", "MAJOR_WARNING", "HARD_FAIL"]
GateVerdictStatus = Literal[
    "CERTIFIED_VENUE_GRADE",
    "FORENSIC_REJECT",
    "VETOED_EDITORIAL",
    "BELOW_VENUE_THRESHOLD",
    "ADVISORY_UNCALIBRATED",
]

VALID_TRACKS: frozenset[str] = frozenset({"empirical", "methodology", "meta_analysis"})
VALID_VERDICTS: frozenset[str] = frozenset(
    {"ACCEPT", "MINOR_REVISION", "MAJOR_REVISION", "DESK_REJECT"}
)


@dataclass(frozen=True)
class ForensicFinding:
    """Single deterministic forensic pre-gate finding."""

    code: str
    module: Literal[
        "stat_consistency",
        "citation_entailment",
        "artifact_scanner",
        "replication_replay",
        "defingerprinter",
    ]
    severity: ForensicSeverity
    message: str
    evidence: str = ""
    capped_dimension: str | None = None
    dimension_cap: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ForensicReport:
    """Aggregated deterministic `$0.00` forensic pre-gate report."""

    status: ForensicStatus
    findings: list[ForensicFinding] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    dimension_caps: dict[str, float] = field(default_factory=dict)
    hard_fail_codes: list[str] = field(default_factory=list)

    @property
    def not_checked_codes(self) -> list[str]:
        """Checks that could not run; a report with any of these is never `CLEAN`."""
        return list(dict.fromkeys(f.code for f in self.findings if f.severity == "NOT_CHECKED"))

    def coverage_line(self) -> str:
        """One plain sentence saying how much the pre-gate really looked at."""
        cite = self.metrics.get("citation_entailment") or {}
        stat = self.metrics.get("stat_consistency") or {}
        return (
            f"{cite.get('n_references', 0)} references read, "
            f"{cite.get('n_doi_checked', 0)} DOIs looked up, "
            f"{cite.get('n_titles_compared', 0)} titles compared, "
            f"{stat.get('n_test_tuples_audited', 0)} test results and "
            f"{stat.get('n_confidence_intervals_audited', 0)} intervals recalculated "
            f"out of about {stat.get('n_statistics_reported', 0)} statistics in the text"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "hard_fail_codes": list(self.hard_fail_codes),
            "not_checked_codes": self.not_checked_codes,
            "dimension_caps": {k: round(float(v), 2) for k, v in self.dimension_caps.items()},
            "metrics": dict(self.metrics),
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class BlindedManuscript:
    """Origin-blinded normalized manuscript representation."""

    title: str
    abstract: str
    sections: list[str]
    page_count: int
    word_count: int
    blinded_markdown: str
    raw_pdf_sha256: str
    stripped_fingerprints: list[str] = field(default_factory=list)
    references_raw: list[str] = field(default_factory=list)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "abstract": self.abstract,
            "sections": list(self.sections),
            "page_count": self.page_count,
            "word_count": self.word_count,
            "raw_text_length": len(self.blinded_markdown),
            "raw_pdf_sha256": self.raw_pdf_sha256,
            "stripped_fingerprint_categories": list(self.stripped_fingerprints),
            "n_references_extracted": len(self.references_raw),
        }


@dataclass(frozen=True)
class BlockingDefect:
    """Structured publication-blocking defect emitted by an adversarial referee."""

    code: str
    severity: Literal["FATAL", "MAJOR"]
    location: str
    description: str
    actionable_fix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RefereeDraw:
    """Single adversarial referee evaluation draw."""

    draw_index: int
    persona_id: str
    persona_label: str
    judge_provider: str
    judge_model: str
    categorical_verdict: EditorialVerdict
    raw_categorical_verdict: str
    prose_verdict_override: bool
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    blocking_defects: list[BlockingDefect]
    dimension_scores: dict[str, float]
    dimension_justifications: dict[str, str]
    questions_for_authors: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    overall_raw_mean: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "draw_index": self.draw_index,
            "persona_id": self.persona_id,
            "persona_label": self.persona_label,
            "judge_provider": self.judge_provider,
            "judge_model": self.judge_model,
            "categorical_verdict": self.categorical_verdict,
            "raw_categorical_verdict": self.raw_categorical_verdict,
            "prose_verdict_override": self.prose_verdict_override,
            "overall_raw_mean": round(float(self.overall_raw_mean), 3),
            "summary": self.summary,
            "strengths": list(self.strengths),
            "weaknesses": list(self.weaknesses),
            "blocking_defects": [b.to_dict() for b in self.blocking_defects],
            "dimension_scores": {k: round(float(v), 2) for k, v in self.dimension_scores.items()},
            "dimension_justifications": dict(self.dimension_justifications),
            "questions_for_authors": list(self.questions_for_authors),
            "suggestions": list(self.suggestions),
        }


@dataclass(frozen=True)
class VetoAssessment:
    """Fail-closed non-compensatory editorial veto evaluation."""

    cleared: bool
    accept_or_minor_fraction: float
    verdict_counts: dict[str, int]
    consensus_blocking_defects: list[dict[str, Any]]
    failed_dimension_floors: list[dict[str, Any]]
    prose_overrides_triggered: int
    veto_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cleared": self.cleared,
            "accept_or_minor_fraction": round(float(self.accept_or_minor_fraction), 4),
            "verdict_counts": dict(self.verdict_counts),
            "consensus_blocking_defects": list(self.consensus_blocking_defects),
            "failed_dimension_floors": list(self.failed_dimension_floors),
            "prose_overrides_triggered": self.prose_overrides_triggered,
            "veto_reasons": list(self.veto_reasons),
        }


@dataclass(frozen=True)
class MFRMPosterior:
    """Many-Facet Rasch / Hierarchical Linear Rater Model posterior summary."""

    theta_mean: float
    theta_sd: float
    theta_lower90: float
    theta_upper90: float
    venue_cutoff_tau: float | None
    venue_calibrated: bool
    prob_above_tau: float | None
    clears_cutoff: bool
    n_draws: int
    n_dimensions: int
    sigma_halo: float
    sigma_resid: float
    calibration_source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "theta_mean": round(float(self.theta_mean), 3),
            "theta_sd": round(float(self.theta_sd), 3),
            "theta_lower90": round(float(self.theta_lower90), 3),
            "theta_upper90": round(float(self.theta_upper90), 3),
            "venue_cutoff_tau": (
                round(float(self.venue_cutoff_tau), 3)
                if self.venue_cutoff_tau is not None
                else None
            ),
            "venue_calibrated": self.venue_calibrated,
            "prob_above_tau": (
                round(float(self.prob_above_tau), 4) if self.prob_above_tau is not None else None
            ),
            "clears_cutoff": self.clears_cutoff,
            "n_draws": self.n_draws,
            "n_dimensions": self.n_dimensions,
            "sigma_halo": round(float(self.sigma_halo), 4),
            "sigma_resid": round(float(self.sigma_resid), 4),
            "calibration_source": self.calibration_source,
        }


@dataclass
class QMARGateReport:
    """Complete Five-Gate QMAR v2.0.0 assessment report."""

    qmar_version: str
    review_timestamp: str
    venue: str
    track: TrackType
    passed: bool
    gate_status: GateVerdictStatus
    editorial_recommendation: EditorialVerdict
    manuscript_meta: dict[str, Any]
    forensics: ForensicReport
    dimension_medians: dict[str, float]
    legacy_8d_scores: list[dict[str, Any]]
    overall_weighted_score: float
    veto: VetoAssessment
    mfrm: MFRMPosterior
    draws: list[RefereeDraw]
    billing_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "qmar-gate-report/v2.0.0",
            "qmar_version": self.qmar_version,
            "review_timestamp": self.review_timestamp,
            "venue": self.venue,
            "track": self.track,
            "passed": self.passed,
            "gate_status": self.gate_status,
            "editorial_recommendation": self.editorial_recommendation,
            "overall_score": round(float(self.overall_weighted_score), 3),
            "paper": dict(self.manuscript_meta),
            "forensics": self.forensics.to_dict(),
            "dimension_medians": {k: round(float(v), 3) for k, v in self.dimension_medians.items()},
            "veto": self.veto.to_dict(),
            "mfrm": self.mfrm.to_dict(),
            "draws": [d.to_dict() for d in self.draws],
            "billing": dict(self.billing_summary),
            # Backwards-compatible `scores` & `review` blocks for legacy consumers
            "scores": {
                "overall_score": round(float(self.overall_weighted_score), 2),
                "confidence_interval": [
                    round(float(self.mfrm.theta_lower90), 2),
                    round(float(self.mfrm.theta_upper90), 2),
                ],
                "recommendation": self._legacy_recommendation_label(),
                "editorial_verdict": self.editorial_recommendation,
                "passed": self.passed,
                "gate_status": self.gate_status,
                # False when QMAR stopped before gate 3: the numbers here are then placeholders.
                "scored_by_referees": bool(self.draws),
                "dimensions": list(self.legacy_8d_scores),
            },
            "review": self._synthesized_review_block(),
        }

    def _legacy_recommendation_label(self) -> str:
        if self.passed and self.editorial_recommendation == "ACCEPT":
            return "Accept"
        if self.passed and self.editorial_recommendation == "MINOR_REVISION":
            return "Weak Accept (Minor Revision)"
        if self.editorial_recommendation == "MAJOR_REVISION":
            return "Major Revision (Gate Failed)"
        if self.editorial_recommendation == "DESK_REJECT":
            return "Reject (Blocking Defect)"
        return "Advisory (Uncalibrated)"

    def _synthesized_review_block(self) -> dict[str, Any]:
        strengths: list[str] = []
        weaknesses: list[str] = []
        questions: list[str] = []
        suggestions: list[str] = []
        summaries: list[str] = []
        for draw in self.draws:
            if draw.summary:
                summaries.append(f"[{draw.persona_label}] {draw.summary}")
            for s in draw.strengths:
                if s not in strengths:
                    strengths.append(s)
            for w in draw.weaknesses:
                if w not in weaknesses:
                    weaknesses.append(w)
            for q in draw.questions_for_authors:
                if q not in questions:
                    questions.append(q)
            for sg in draw.suggestions:
                if sg not in suggestions:
                    suggestions.append(sg)
        for f in self.forensics.findings:
            if f.severity in {"HARD_FAIL", "MAJOR_WARNING"}:
                tag = f"[Forensic {f.severity} - {f.code}] {f.message}"
                if tag not in weaknesses:
                    weaknesses.insert(0, tag)
        return {
            "paper_summary": "\n\n".join(summaries),
            "strengths": strengths[:12] or ["No consensus strengths recorded."],
            "weaknesses": weaknesses[:15] or ["No weaknesses recorded."],
            "questions_for_authors": questions[:8],
            "suggestions": suggestions[:10],
            "minor_issues": [],
        }
