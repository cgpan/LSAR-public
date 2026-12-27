"""Gate 1 & Gate 2 Orchestrator: `$0.00` Forensic Pre-Gate & Blind De-Fingerprinter."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from qmar.env import get_qmar_env
from qmar.forensics.artifact_scanner import audit_drafting_artifacts
from qmar.forensics.citation_entailment import audit_citation_entailment
from qmar.forensics.defingerprinter import (
    BlindedManuscript,
    defingerprint_markdown,
    defingerprint_pdf,
    verify_blinding_clean,
)
from qmar.forensics.replication_replay import audit_replication_package
from qmar.forensics.stat_consistency import audit_statistical_consistency
from qmar.models import ForensicFinding, ForensicReport

#: Below this many extracted words a PDF is treated as unreadable (e.g. a scan without text).
MIN_READABLE_PDF_WORDS: int = 300


def run_forensic_pregate(
    pdf_or_md_path: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    bundle_dir: str | Path | None = None,
    replication_dir: str | Path | None = None,
    execute_replication: bool = True,
) -> tuple[ForensicReport, BlindedManuscript]:
    """Run deterministic `$0.00` forensics and blind de-fingerprinting on a submission."""
    src_path = Path(pdf_or_md_path)
    cfg = dict((config or {}).get("forensics") or {})

    if src_path.suffix.lower() == ".pdf":
        blinded = defingerprint_pdf(src_path)
    else:
        raw_text = src_path.read_text(encoding="utf-8")
        blinded = defingerprint_markdown(raw_text, page_count=0, raw_pdf_sha256="")

    resolved_bundle = Path(bundle_dir) if bundle_dir is not None else None
    resolved_rep = Path(replication_dir) if replication_dir is not None else None
    if resolved_rep is None and resolved_bundle is not None:
        cand_rep = resolved_bundle / "replication_package"
        if cand_rep.is_dir():
            resolved_rep = cand_rep

    all_findings: list[ForensicFinding] = []
    if src_path.suffix.lower() == ".pdf" and blinded.word_count < MIN_READABLE_PDF_WORDS:
        all_findings.append(
            ForensicFinding(
                code="MANUSCRIPT_TEXT_NOT_READ",
                module="defingerprinter",
                severity="NOT_CHECKED",
                message=(
                    f"Only {blinded.word_count} words could be read from this PDF (scanned pages or "
                    "missing text layer?), so the checks below had almost nothing to work on."
                ),
            )
        )
    leaks = verify_blinding_clean(blinded.blinded_markdown)
    if leaks:
        all_findings.append(
            ForensicFinding(
                code="BLINDING_RESIDUAL_WATERMARK",
                module="defingerprinter",
                severity="MAJOR_WARNING",
                message=f"Residual origin token(s) detected after blinding: {', '.join(leaks)}",
            )
        )

    f_stat, m_stat = audit_statistical_consistency(
        blinded.blinded_markdown,
        abstract=blinded.abstract,
        bundle_dir=resolved_bundle,
    )
    all_findings.extend(f_stat)

    contact = get_qmar_env("QMAR_CONTACT", default="qmar@example.com") or "qmar@example.com"
    cache_raw = cfg.get("citation_cache_path", ".cache/qmar_citation_cache.json")
    f_cite, m_cite = audit_citation_entailment(
        blinded.blinded_markdown,
        blinded.references_raw,
        title=blinded.title,
        abstract=blinded.abstract,
        crossref_enabled=bool(cfg.get("crossref_lookup_enabled", False)),
        cache_path=Path(str(cache_raw)) if cache_raw else None,
        padding_warn_threshold=float(cfg.get("max_peripheral_padding_warning", 0.14)),
        padding_fail_threshold=float(cfg.get("max_peripheral_padding_hard_fail", 0.30)),
        hallucination_fail_threshold=float(cfg.get("max_hallucinated_citation_rate", 0.20)),
        contact=contact,
    )
    all_findings.extend(f_cite)

    f_art, m_art = audit_drafting_artifacts(
        blinded.blinded_markdown,
        bundle_dir=resolved_bundle,
        redundancy_warn_threshold=float(cfg.get("max_cross_section_redundancy_warning", 0.24)),
        redundancy_fail_threshold=float(cfg.get("max_cross_section_redundancy_hard_fail", 0.42)),
    )
    all_findings.extend(f_art)

    f_rep, m_rep = audit_replication_package(
        blinded.blinded_markdown,
        resolved_rep,
        timeout_sec=float(cfg.get("replication_timeout_sec", 120.0)),
        rel_tol=float(cfg.get("replication_rel_tol", 1e-3)),
        execute_code=execute_replication,
    )
    all_findings.extend(f_rep)

    dim_caps: dict[str, float] = {}
    hard_fails: list[str] = []
    has_major = False
    has_unchecked = False
    for f in all_findings:
        if f.severity == "HARD_FAIL":
            if f.code not in hard_fails:
                hard_fails.append(f.code)
        elif f.severity == "MAJOR_WARNING":
            has_major = True
        elif f.severity == "NOT_CHECKED":
            has_unchecked = True
        if f.capped_dimension and f.dimension_cap is not None:
            cur = dim_caps.get(f.capped_dimension, 10.0)
            dim_caps[f.capped_dimension] = min(cur, float(f.dimension_cap))

    # `CLEAN` means "checked, nothing found". A check that could not run must never count as a pass.
    if hard_fails:
        status = "HARD_FAIL"
    elif has_major:
        status = "MAJOR_WARNING"
    elif has_unchecked:
        status = "INCOMPLETE"
    else:
        status = "CLEAN"
    report = ForensicReport(
        status=status,  # type: ignore[arg-type]
        findings=all_findings,
        metrics={
            "stat_consistency": m_stat,
            "citation_entailment": m_cite,
            "artifact_scanner": m_art,
            "replication_replay": m_rep,
            "blinding_clean": not leaks,
        },
        dimension_caps=dim_caps,
        hard_fail_codes=hard_fails,
    )
    return report, blinded


__all__ = [
    "BlindedManuscript",
    "defingerprint_markdown",
    "defingerprint_pdf",
    "run_forensic_pregate",
    "verify_blinding_clean",
]
