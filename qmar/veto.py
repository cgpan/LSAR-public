"""Gate 4: Non-Compensatory Editorial Veto (`qmar/veto.py`).

Closes the compensatory-averaging loophole where a manuscript achieves a high numeric
mean (e.g., `7.80 / 10`) while referees write *"not ready for acceptance / major revision"*
in prose or flag publication-blocking defects.

A QMAR `PASS` requires ALL of:
  1. `forensics.status != "HARD_FAIL"`
  2. Prose-consistent categorical verdicts with `>= 2/3` `ACCEPT` or `MINOR_REVISION`
  3. Zero consensus `FATAL` blocking defects across the referee panel
  4. Every non-compensatory core dimension median >= `venue_dimension_floor`
     (after deterministic forensic caps are applied).
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from typing import Any

from qmar.models import (
    VALID_VERDICTS,
    EditorialVerdict,
    ForensicReport,
    RefereeDraw,
    TrackType,
    VetoAssessment,
)
from qmar.rubrics import get_track_dimensions

#: Prose patterns in `summary` or `weaknesses` that forbid `ACCEPT` / `MINOR_REVISION`.
_PROSE_DESK_REJECT_RE = re.compile(
    r"\b(?:desk[- ]reject|recommend(?:s|ing)?\s+rejection|should\s+be\s+rejected|"
    r"fundamentally\s+invalid|fabricated\s+results)\b",
    re.IGNORECASE,
)

_PROSE_MAJOR_REVISION_RE = re.compile(
    r"\b(?:not\s+(?:yet\s+)?ready\s+for\s+acceptance|not\s+(?:yet\s+)?publishable|"
    r"cannot\s+be\s+accepted\s+in\s+(?:its\s+)?(?:current|present)\s+form|"
    r"requires?\s+(?:a\s+)?major\s+revision|recommend(?:s|ing)?\s+major\s+revision|"
    r"publication[- ]blocking|submission[- ]blocking|"
    r"clearly\s+revision[- ]requiring)\b",
    re.IGNORECASE,
)


def reconcile_verdict_with_prose(
    raw_verdict: str,
    summary: str,
    weaknesses: list[str],
    *,
    enforce: bool = True,
) -> tuple[EditorialVerdict, bool]:
    """Ensure categorical verdict cannot contradict explicit blocking prose."""
    cleaned = str(raw_verdict or "MAJOR_REVISION").strip().upper().replace(" ", "_")
    if cleaned not in VALID_VERDICTS:
        if "ACCEPT" in cleaned and "MINOR" not in cleaned:
            cleaned = "ACCEPT"
        elif "MINOR" in cleaned:
            cleaned = "MINOR_REVISION"
        elif "REJECT" in cleaned:
            cleaned = "DESK_REJECT"
        else:
            cleaned = "MAJOR_REVISION"

    if not enforce:
        return cleaned, False  # type: ignore[return-value]

    combined_prose = (summary or "") + "\n" + "\n".join(weaknesses[:5])
    if cleaned in {"ACCEPT", "MINOR_REVISION"}:
        if _PROSE_DESK_REJECT_RE.search(combined_prose):
            return "DESK_REJECT", True
        if _PROSE_MAJOR_REVISION_RE.search(combined_prose):
            return "MAJOR_REVISION", True

    return cleaned, False  # type: ignore[return-value]


def compute_capped_dimension_medians(
    track: TrackType,
    draws: list[RefereeDraw],
    forensics: ForensicReport,
) -> dict[str, float]:
    """Compute per-dimension median across draws, capped fail-closed by forensic ceilings."""
    dims = get_track_dimensions(track)
    caps = forensics.dimension_caps
    # Map generic `empirical_or_synthesis_rigor` cap onto track rigor dimensions
    generic_rigor_cap = caps.get("empirical_or_synthesis_rigor", 10.0)
    rigor_ids = {
        "research_design_and_inference_rigor",
        "mathematical_and_estimand_correctness",
        "ademp_simulation_and_mcse_rigor",
        "effect_size_calculus_and_polarity_rigor",
        "dependence_modeling_and_small_sample_inference",
    }

    medians: dict[str, float] = {}
    for d in dims:
        vals = [
            float(draw.dimension_scores[d.id]) for draw in draws if d.id in draw.dimension_scores
        ]
        raw_med = float(statistics.median(vals)) if vals else 5.0
        cap = float(caps.get(d.id, 10.0))
        if d.id in rigor_ids:
            cap = min(cap, float(generic_rigor_cap))
        medians[d.id] = round(min(raw_med, cap), 3)
    return medians


def compute_weighted_overall_score(
    track: TrackType,
    dim_medians: dict[str, float],
) -> float:
    """Compute track-weighted overall score from capped dimension medians."""
    dims = get_track_dimensions(track)
    num = sum(dim_medians.get(d.id, 5.0) * d.weight for d in dims)
    den = sum(d.weight for d in dims)
    return round(num / den if den > 0 else 5.0, 3)


def _normalize_defect_bucket(code: str, description: str) -> str:
    """Group semantically matching blocking defects across independent referee draws."""
    raw = f"{code} {description}".lower()
    if any(k in raw for k in ("unverified", "study 11", "constituent", "recomput", "discrepanc")):
        return "UNVERIFIED_OR_CONTRADICTORY_ESTIMATE"
    if any(k in raw for k in ("independ", "nested", "cluster", "survey weight", "psu")):
        return "IGNORED_DEPENDENCE_OR_DESIGN_WEIGHTS"
    if any(k in raw for k in ("causal", "cross-sectional", "overclaim", "ecological")):
        return "CAUSAL_OR_ECOLOGICAL_OVERCLAIM"
    if any(k in raw for k in ("strawman", "neutrality", "2xmcse", "mcse", "competitor")):
        return "SIMULATION_NEUTRALITY_OR_MCSE_DEFECT"
    if any(k in raw for k in ("prediction interval", "i^2", "i-squared", "publication bias")):
        return "HETEROGENEITY_PI_OR_BIAS_DEFECT"
    if any(
        k in raw
        for k in ("citation", "padding", "tangential", "missing reference", "source review")
    ):
        return "CITATION_PADDING_OR_MISSING_LANDMARK"
    if any(k in raw for k in ("repetit", "duplicate", "boilerplate", "label", "placeholder")):
        return "STRUCTURAL_DRAFTING_OR_LABEL_DEFECT"
    if any(k in raw for k in ("trivial", "shallow", "reanalysis", "novelty", "so what")):
        return "SHALLOW_CONTRIBUTION_OR_TRIVIALITY"
    cleaned_code = re.sub(r"[^A-Z0-9_]", "_", str(code or "FATAL_DEFECT").upper()).strip("_")
    return cleaned_code[:48] or "UNCLASSIFIED_FATAL_DEFECT"


def evaluate_editorial_veto(
    *,
    track: TrackType,
    draws: list[RefereeDraw],
    forensics: ForensicReport,
    dim_medians: dict[str, float],
    venue_dimension_floor: float = 6.5,
    min_accept_or_minor_fraction: float = 2.0 / 3.0,
    enforce_floors: bool = True,
) -> tuple[VetoAssessment, EditorialVerdict]:
    """Evaluate all non-compensatory editorial veto conditions and derive consensus verdict."""
    veto_reasons: list[str] = []

    if forensics.status == "HARD_FAIL":
        veto_reasons.append(f"Forensic Pre-Gate HARD_FAIL: {', '.join(forensics.hard_fail_codes)}")

    verdict_counts: dict[str, int] = {
        "ACCEPT": 0,
        "MINOR_REVISION": 0,
        "MAJOR_REVISION": 0,
        "DESK_REJECT": 0,
    }
    prose_overrides = 0
    fatal_buckets: dict[str, list[tuple[int, str]]] = defaultdict(list)

    for d in draws:
        verdict_counts[d.categorical_verdict] = verdict_counts.get(d.categorical_verdict, 0) + 1
        if d.prose_verdict_override:
            prose_overrides += 1
        seen_buckets_this_draw: set[str] = set()
        for b in d.blocking_defects:
            if b.severity == "FATAL":
                bkt = _normalize_defect_bucket(b.code, b.description)
                if bkt not in seen_buckets_this_draw:
                    seen_buckets_this_draw.add(bkt)
                    fatal_buckets[bkt].append((d.draw_index, b.description))

    k = max(1, len(draws))
    accept_minor = verdict_counts["ACCEPT"] + verdict_counts["MINOR_REVISION"]
    acc_frac = accept_minor / k

    # The tolerance lets 2 of 3 (0.66667) meet a threshold written as 0.6667 in the config.
    if draws and acc_frac + 1e-3 < min_accept_or_minor_fraction:
        veto_reasons.append(
            f"Editorial supermajority veto: only {accept_minor}/{k} ({acc_frac:.0%}) referees "
            f"recommended ACCEPT or MINOR_REVISION (required >= {min_accept_or_minor_fraction:.0%}; "
            f"counts={verdict_counts})."
        )

    consensus_defects: list[dict[str, Any]] = []
    for bkt, occurrences in sorted(fatal_buckets.items()):
        # Consensus FATAL defect if >=2 independent referees flag it, OR >=1 referee flags it
        # and deterministic forensics also emitted a warning/fail. `INCOMPLETE` is neither: a check
        # that could not run is no evidence against the manuscript.
        if len(occurrences) >= 2 or (
            len(occurrences) == 1 and forensics.status in {"MAJOR_WARNING", "HARD_FAIL"}
        ):
            consensus_defects.append(
                {
                    "bucket": bkt,
                    "n_referees": len(occurrences),
                    "draw_indices": [idx for idx, _ in occurrences],
                    "representative_description": occurrences[0][1],
                }
            )
    if consensus_defects:
        veto_reasons.append(
            f"Consensus blocking defect veto ({len(consensus_defects)} FATAL defect(s): "
            + ", ".join(c["bucket"] for c in consensus_defects)
            + ")."
        )

    if not draws:
        veto_reasons.append("No referee read the manuscript, so it has no scores and cannot pass.")

    failed_floors: list[dict[str, Any]] = []
    if enforce_floors and draws:
        for dim in get_track_dimensions(track):
            if not dim.non_compensatory:
                continue
            med = dim_medians.get(dim.id, 0.0)
            if med + 1e-6 < venue_dimension_floor:
                failed_floors.append(
                    {
                        "dimension_id": dim.id,
                        "label": dim.label,
                        "median": round(med, 3),
                        "required_floor": venue_dimension_floor,
                    }
                )
        if failed_floors:
            veto_reasons.append(
                f"Non-compensatory dimension floor veto (floor={venue_dimension_floor:.2f}): "
                + ", ".join(f"{f['dimension_id']}={f['median']:.2f}" for f in failed_floors)
            )

    cleared = len(veto_reasons) == 0

    # Derive final consensus categorical editorial recommendation
    if forensics.status == "HARD_FAIL" or verdict_counts["DESK_REJECT"] >= max(2, (k + 1) // 2):
        consensus_verdict: EditorialVerdict = "DESK_REJECT"
    elif not cleared:
        consensus_verdict = (
            "DESK_REJECT"
            if (verdict_counts["DESK_REJECT"] >= 1 and len(consensus_defects) >= 2)
            else "MAJOR_REVISION"
        )
    elif verdict_counts["ACCEPT"] >= ((k // 2) + 1):
        consensus_verdict = "ACCEPT"
    else:
        consensus_verdict = "MINOR_REVISION"

    return (
        VetoAssessment(
            cleared=cleared,
            accept_or_minor_fraction=acc_frac,
            verdict_counts=verdict_counts,
            consensus_blocking_defects=consensus_defects,
            failed_dimension_floors=failed_floors,
            prose_overrides_triggered=prose_overrides,
            veto_reasons=veto_reasons,
        ),
        consensus_verdict,
    )
