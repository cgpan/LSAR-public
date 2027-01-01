"""QMAR v2.0.0 Five-Gate Strict Gatekeeper Pipeline (`qmar/pipeline.py`).

Executes:
  Gate 1: `$0.00` Deterministic Anti-AI-Slop Forensic Pre-Gate
  Gate 2: Blind Format-De-Fingerprinting Normalizer
  Gate 3: Sequential Multi-Persona Adversarial Referee Panel (`k=3`, adaptive `k=5`)
  Gate 4: Fail-Closed Non-Compensatory Editorial Veto
  Gate 5: Many-Facet Rasch (`MFRM`) 90% Credible Lower Bound vs. Specificity Cutoff `tau_v`
"""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from qmar import SYSTEM_FULL_NAME, SYSTEM_NAME, __version__
from qmar.calibration.mfrm import (
    compute_submission_posterior,
    load_mfrm_calibration,
    needs_adaptive_escalation,
)
from qmar.env import get_qmar_root, load_qmar_config
from qmar.forensics import BlindedManuscript, run_forensic_pregate
from qmar.models import (
    VALID_TRACKS,
    BlockingDefect,
    ForensicReport,
    GateVerdictStatus,
    QMARGateReport,
    RefereeDraw,
    TrackType,
)
from qmar.panel import JudgePanelClient, JudgeSpec
from qmar.rubrics import (
    REFEREE_PERSONAS,
    RefereePersona,
    get_track_dimensions,
    map_to_legacy_lsar_8d,
)
from qmar.veto import (
    compute_capped_dimension_medians,
    compute_weighted_overall_score,
    evaluate_editorial_veto,
    reconcile_verdict_with_prose,
)

#: What a finished review writes into its folder for its readers.
_RESULT_FILES = (
    "QMAR_Gate_Report.json",
    "QMAR_Gate_Report.md",
    "LSAR_Review_Report.json",
    "LSAR_Review_Report.md",
    "scores.json",
)


class IncompleteRefereeAnswerError(RuntimeError):
    """A referee twice left out something the gates need, so the review has no result."""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _usable_score(entry: Any) -> float | None:
    """The 1-10 score in one `dimensions` entry, or None if it holds no usable number."""
    value = entry.get("score") if isinstance(entry, dict) else entry
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return max(1.0, min(10.0, number)) if math.isfinite(number) else None


def _texts(value: Any) -> list[str]:
    """The non-empty entries of a list of texts."""
    entries = [value] if isinstance(value, str) else value
    return [str(x).strip() for x in entries if str(x).strip()] if isinstance(entries, list) else []


def _has_usable_defects(raw: dict[str, Any]) -> bool:
    """Whether the blocking defects are there as a list, empty or with a description for each."""
    defects = raw.get("blocking_defects")
    return isinstance(defects, list) and all(
        isinstance(d, dict) and str(d.get("description") or "").strip() for d in defects
    )


def _dimension_scores(raw: dict[str, Any], dimension_ids: list[str]) -> dict[str, float]:
    """The scores in a referee's answer. A dimension without a usable score is left out."""
    entries = raw.get("dimensions")
    entries = entries if isinstance(entries, dict) else {}
    found = {d: _usable_score(entries.get(d)) for d in dimension_ids}
    return {d: round(score, 2) for d, score in found.items() if score is not None}


def _missing_from_answer(raw: dict[str, Any], dimension_ids: list[str]) -> list[str]:
    """What the gates need from a referee and this answer does not have."""
    missing = [k for k in ("categorical_verdict", "summary") if not str(raw.get(k) or "").strip()]
    missing += [k for k in ("strengths", "weaknesses") if not _texts(raw.get(k))]
    missing += [] if _has_usable_defects(raw) else ["blocking_defects"]
    scored = _dimension_scores(raw, dimension_ids)
    return missing + [f"{d} score" for d in dimension_ids if d not in scored]


def infer_track_heuristic(
    blinded: BlindedManuscript,
    venue_entry: dict[str, Any],
    explicit_track: str | None = None,
) -> TrackType:
    """Resolve `empirical`, `methodology`, or `meta_analysis` track for a submission."""
    if explicit_track and explicit_track.lower() in VALID_TRACKS:
        return explicit_track.lower()  # type: ignore[return-value]

    supported = venue_entry.get("supported_tracks") or [venue_entry.get("track", "empirical")]
    default_trk = str(venue_entry.get("track") or "empirical").lower()
    if len(supported) == 1 and supported[0] in VALID_TRACKS:
        # Check if paper is strongly a meta-analysis or simulation even at a broad venue
        pass

    probe = f"{blinded.title}\n{blinded.abstract}\n{' '.join(blinded.sections[:10])}".lower()
    meta_signals = sum(
        1
        for kw in (
            "meta-analy",
            "prisma",
            "systematic review",
            "forest plot",
            "funnel plot",
            "hedges' g",
            "hedges g",
            "prediction interval",
            "publication bias",
            "effect sizes across",
            "masem",
            "network meta-analysis",
        )
        if kw in probe
    )
    sim_signals = sum(
        1
        for kw in (
            "monte carlo",
            "simulation study",
            "ademp",
            "data-generating",
            "dgp",
            "mcse",
            "finite-sample performance",
            "asymptotic variance",
            "coverage probability",
            "proposed estimator",
        )
        if kw in probe
    )
    # A methodology benchmark ABOUT meta-analysis estimators (e.g. RSM simulation benchmark)
    # has strong `monte carlo` + `simulation study` signals and belongs to `methodology`.
    if sim_signals >= 3 and (
        "simulation" in blinded.title.lower()
        or "benchmark" in blinded.title.lower()
        or "monte carlo" in probe
    ):
        if "methodology" in supported or default_trk == "methodology":
            return "methodology"
    if meta_signals >= 3 and sim_signals < 3:
        return "meta_analysis"
    if sim_signals >= 3:
        return "methodology"
    return default_trk if default_trk in VALID_TRACKS else "empirical"  # type: ignore[return-value]


class QMARPipeline:
    """Five-Gate QMAR v2.0.0 strict quantitative paper gatekeeper."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        *,
        environ: dict[str, str] | None = None,
    ) -> None:
        self.root = get_qmar_root(environ=environ)
        self.config = load_qmar_config(config_path, environ=environ)
        self.environ = environ
        self._venues_by_name: dict[str, dict[str, Any]] = {}
        for entry in self.config.get("venues") or []:
            if isinstance(entry, dict) and entry.get("name"):
                self._venues_by_name[str(entry["name"]).upper()] = dict(entry)

    def configured_venues(self) -> list[str]:
        return sorted(self._venues_by_name.keys())

    def resolve_venue_criteria(self, venue: str) -> tuple[dict[str, Any], dict[str, Any]]:
        v_key = (venue or "EDM").strip().upper()
        entry = self._venues_by_name.get(v_key)
        if entry is None:
            raise ValueError(
                f"Unknown venue {venue!r}. Configured QMAR venues: {', '.join(self.configured_venues())}"
            )
        c_path = self.root / str(entry.get("criteria_file") or "")
        criteria = (
            yaml.safe_load(c_path.read_text(encoding="utf-8")) or {} if c_path.is_file() else {}
        )
        return entry, criteria

    def auto_detect_venue(self, blinded: BlindedManuscript, panel: JudgePanelClient) -> str:
        """Auto-classify target venue when `--venue auto` is passed."""
        probe = f"{blinded.title} {blinded.abstract}".lower()
        if "meta-analy" in probe or "prisma" in probe:
            if "monte carlo" in probe or "simulation" in probe:
                return "RESEARCH_SYNTHESIS_METHODS"
            if "school" in probe or "student" in probe or "education" in probe:
                return "REVIEW_OF_EDUCATIONAL_RESEARCH"
            return "PSYCHOLOGICAL_BULLETIN"
        if "monte carlo" in probe or "ademp" in probe or "psychometric" in probe:
            if "item response" in probe or "latent class" in probe:
                return "PSYCHOMETRIKA"
            if "education" in probe or "school" in probe:
                return "JEBS"
            return "PSYCHOLOGICAL_METHODS"
        if "epidemiol" in probe or "cohort" in probe:
            return "AJE_EPIDEMIOLOGY"
        if "education" in probe or "student" in probe:
            return "AERA_OPEN"
        # Optional Haiku 5.5 semantic fallback if needed
        try:
            res = panel.classify_fast_json(
                prompt=(
                    f"Select the best matching venue key from {self.configured_venues()} for:\n"
                    f"Title: {blinded.title}\nAbstract: {blinded.abstract[:1000]}\n"
                    'Return JSON: {"venue": "<VENUE_KEY>"}'
                ),
                system_prompt="Return ONLY valid JSON with key 'venue'.",
                stage="auto_venue_classify",
            )
            cand = str(res.get("venue") or "").upper()
            if cand in self._venues_by_name:
                return cand
        except Exception:  # noqa: BLE001
            pass
        return "AERA_OPEN"

    def run(
        self,
        pdf_path: str | Path,
        *,
        venue: str | None = None,
        track: str | None = None,
        output_dir: str | Path | None = None,
        n_samples: int | None = None,
        adaptive_max_samples: int | None = None,
        panel_mode: str | None = None,
        bundle_dir: str | Path | None = None,
        replication_dir: str | Path | None = None,
        skip_llm_on_forensic_hard_fail: bool = True,
        injected_panel: JudgePanelClient | None = None,
    ) -> tuple[str, QMARGateReport]:
        """Run the full QMAR v2.0.0 Five-Gate assessment on `pdf_path`."""
        p_path = Path(pdf_path)
        if output_dir is None:
            slug = re.sub(r"[^a-z0-9]+", "_", p_path.stem.lower()).strip("_")[:48]
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir = self.root / "outputs" / f"qmar_{slug}_{stamp}"
        else:
            out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # This review can end without a result. An earlier one in the same folder must then not be
        # taken for it, so it gets another name.
        for name in _RESULT_FILES:
            if (out_dir / name).exists():
                (out_dir / name).replace(out_dir / f"older_{name}")

        # Gate 1 & Gate 2: Deterministic $0.00 Forensics + Blind De-Fingerprinter
        forensics, blinded = run_forensic_pregate(
            p_path,
            config=self.config,
            bundle_dir=bundle_dir,
            replication_dir=replication_dir,
        )
        (out_dir / "forensic_audit.json").write_text(
            json.dumps(forensics.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "blinded_manuscript.md").write_text(blinded.blinded_markdown, encoding="utf-8")

        panel = injected_panel or JudgePanelClient(
            self.config,
            environ=self.environ,
            log_path=out_dir / "claude_cli_calls.jsonl",
        )
        panel.reset_ledger()

        resolved_venue = (
            self.auto_detect_venue(blinded, panel)
            if (venue is None or venue.strip().lower() == "auto")
            else venue.strip().upper()
        )
        venue_entry, venue_criteria = self.resolve_venue_criteria(resolved_venue)
        resolved_track = infer_track_heuristic(blinded, venue_entry, explicit_track=track)
        dim_floor = float(venue_entry.get("dimension_floor", 6.5))

        panel_cfg = self.config.get("panel") or {}
        k_initial = int(n_samples if n_samples is not None else panel_cfg.get("default_samples", 3))
        k_max = int(
            adaptive_max_samples
            if adaptive_max_samples is not None
            else panel_cfg.get("adaptive_max_samples", max(k_initial, 5))
        )

        calib_rel = (self.config.get("calibration") or {}).get(
            "anchors_file", "calibration/anchors_qmar_v2.yaml"
        )
        calibration = load_mfrm_calibration(self.root / str(calib_rel))

        draws: list[RefereeDraw] = []
        # Gate 1 Hard-Fail Short-Circuit ($0.00 LLM tokens spent on blatant tampered/slop papers)
        if not (skip_llm_on_forensic_hard_fail and forensics.status == "HARD_FAIL"):
            specs = panel.resolve_panel_specs(
                max(k_max, k_initial), panel_mode=panel_mode, n_initial=k_initial
            )
            for idx in range(k_initial):
                persona = REFEREE_PERSONAS[idx % len(REFEREE_PERSONAS)]
                draw = self._run_single_referee_draw(
                    draw_index=idx + 1,
                    persona=persona,
                    spec=specs[idx],
                    panel=panel,
                    blinded=blinded,
                    venue=resolved_venue,
                    venue_criteria=venue_criteria,
                    track=resolved_track,
                    forensics=forensics,
                )
                draws.append(draw)

        # Gate 4 & Gate 5 evaluation (+ adaptive escalation k=3 -> 5 in borderline band)
        dim_medians = compute_capped_dimension_medians(resolved_track, draws, forensics)
        veto_cfg = self.config.get("veto") or {}
        veto, consensus_verdict = evaluate_editorial_veto(
            track=resolved_track,
            draws=draws,
            forensics=forensics,
            dim_medians=dim_medians,
            venue_dimension_floor=dim_floor,
            min_accept_or_minor_fraction=float(
                veto_cfg.get("min_accept_or_minor_fraction", 2.0 / 3.0)
            ),
            enforce_floors=bool(veto_cfg.get("enforce_noncompensatory_floors", True)),
        )
        mfrm_post = compute_submission_posterior(
            venue=resolved_venue,
            track=resolved_track,
            draws=draws,
            capped_dim_medians=dim_medians,
            calibration=calibration,
        )

        if (
            draws
            and k_max > len(draws)
            and needs_adaptive_escalation(mfrm_post, veto_cleared=veto.cleared, max_samples=k_max)
        ):
            specs = panel.resolve_panel_specs(
                max(k_max, k_initial), panel_mode=panel_mode, n_initial=k_initial
            )
            for idx in range(len(draws), k_max):
                persona = REFEREE_PERSONAS[idx % len(REFEREE_PERSONAS)]
                draw = self._run_single_referee_draw(
                    draw_index=idx + 1,
                    persona=persona,
                    spec=specs[idx],
                    panel=panel,
                    blinded=blinded,
                    venue=resolved_venue,
                    venue_criteria=venue_criteria,
                    track=resolved_track,
                    forensics=forensics,
                )
                draws.append(draw)
            dim_medians = compute_capped_dimension_medians(resolved_track, draws, forensics)
            veto, consensus_verdict = evaluate_editorial_veto(
                track=resolved_track,
                draws=draws,
                forensics=forensics,
                dim_medians=dim_medians,
                venue_dimension_floor=dim_floor,
                min_accept_or_minor_fraction=float(
                    veto_cfg.get("min_accept_or_minor_fraction", 2.0 / 3.0)
                ),
                enforce_floors=bool(veto_cfg.get("enforce_noncompensatory_floors", True)),
            )
            mfrm_post = compute_submission_posterior(
                venue=resolved_venue,
                track=resolved_track,
                draws=draws,
                capped_dim_medians=dim_medians,
                calibration=calibration,
            )

        # Without referees there is no score. Readers of the JSON report expect a number, so it gets
        # this placeholder and `scored_by_referees: false`; the Markdown report says "none".
        overall_weighted = (
            compute_weighted_overall_score(resolved_track, dim_medians)
            if draws
            else min(3.0, min(forensics.dimension_caps.values(), default=2.5))
        )

        # Final Five-Gate conjunction
        if forensics.status == "HARD_FAIL":
            passed = False
            gate_status: GateVerdictStatus = "FORENSIC_REJECT"
        elif not veto.cleared:
            passed = False
            gate_status = "VETOED_EDITORIAL"
        elif not mfrm_post.venue_calibrated:
            passed = False
            gate_status = "ADVISORY_UNCALIBRATED"
        elif not mfrm_post.clears_cutoff:
            passed = False
            gate_status = "BELOW_VENUE_THRESHOLD"
        else:
            passed = True
            gate_status = "CERTIFIED_VENUE_GRADE"

        ledger_rows = panel.drain_ledger()
        billing = panel.billing_summary(ledger_rows)
        legacy_8d = map_to_legacy_lsar_8d(resolved_track, dim_medians)

        gate_report = QMARGateReport(
            qmar_version=__version__,
            review_timestamp=_utc_now_iso(),
            venue=resolved_venue,
            track=resolved_track,
            passed=passed,
            gate_status=gate_status,
            editorial_recommendation=consensus_verdict,
            manuscript_meta=blinded.to_metadata_dict(),
            forensics=forensics,
            dimension_medians=dim_medians,
            legacy_8d_scores=legacy_8d,
            overall_weighted_score=overall_weighted,
            veto=veto,
            mfrm=mfrm_post,
            draws=draws,
            billing_summary=billing,
        )

        report_dict = gate_report.to_dict()
        report_md = self._render_markdown_report(gate_report)

        (out_dir / "QMAR_Gate_Report.json").write_text(
            json.dumps(report_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out_dir / "QMAR_Gate_Report.md").write_text(report_md, encoding="utf-8")
        # Backwards-compatible filenames for legacy callers (`ReviewGate`, `calibration_analyze`)
        (out_dir / "LSAR_Review_Report.json").write_text(
            json.dumps(report_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out_dir / "LSAR_Review_Report.md").write_text(report_md, encoding="utf-8")
        (out_dir / "scores.json").write_text(
            json.dumps(report_dict["scores"], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (out_dir / "token_usage.json").write_text(
            json.dumps(billing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return report_md, gate_report

    def _run_single_referee_draw(
        self,
        *,
        draw_index: int,
        persona: RefereePersona,
        spec: JudgeSpec,
        panel: JudgePanelClient,
        blinded: BlindedManuscript,
        venue: str,
        venue_criteria: dict[str, Any],
        track: TrackType,
        forensics: ForensicReport,
    ) -> RefereeDraw:
        dims = get_track_dimensions(track)
        v_meta = venue_criteria.get("venue") or {}
        full_name = v_meta.get("full_name", venue)
        fmt = venue_criteria.get("format") or {}
        expectations = venue_criteria.get("journal_expectations") or []

        dim_spec_lines = []
        for idx, d in enumerate(dims, start=1):
            dim_spec_lines.append(
                f"{idx}. `{d.id}` ({d.label}, weight={d.weight}, "
                f"non_compensatory={d.non_compensatory}):\n"
                f"   - 9-10: {d.anchor_9_10}\n"
                f"   - 6-7:  {d.anchor_6_7}\n"
                f"   - 1-4:  {d.anchor_1_4}"
            )

        forensic_context = ""
        # A check that could not run is not a signal about the manuscript, so referees never see it.
        signals = [f for f in forensics.findings if f.severity != "NOT_CHECKED"]
        if persona.persona_id == "referee_3_forensic_reproducibility" and signals:
            f_bullets = "\n".join(
                f"- [{f.severity}] {f.code}: {f.message} ({f.evidence[:140]})"
                for f in signals[:6]
            )
            forensic_context = (
                "\n## Automated Pre-Gate Forensic Signals (Verify Against Manuscript Text)\n"
                f"{f_bullets}\n"
            )

        word_range = fmt.get("word_range")
        fmt_note = (
            f"Length expectation: {word_range[0]}-{word_range[1]} words (target {fmt.get('target_words')}); "
            "double-spaced APA manuscripts naturally span 30-55 pages - judge length by words, never page count."
            if word_range
            else "Do not penalize page count due to double-spaced formatting."
        )
        exp_bullets = "\n".join(f"- {e}" for e in expectations[:8])

        system_prompt = (
            f"You are {persona.label} serving as a strict, objective blind referee for "
            f"{full_name} ({venue}, track={track}).\n"
            f"Persona Mandate: {persona.focus_mandate}\n\n"
            "STRICT NON-COMPENSATORY GATEKEEPING RULES:\n"
            "1. Judge the blinded manuscript strictly on scientific validity, substantive "
            "necessity, mathematical/statistical rigor, display-to-prose fidelity, and "
            "citation entailment. Do NOT speculate about author identity or origin.\n"
            "2. Polished prose, honest hedging, or formula blocks NEVER compensate for fatal "
            "methodological flaws, trivial/shallow questions, unverified displayed numbers, "
            "omitted critical baselines/subgroups, or peripheral citation stuffing.\n"
            "3. Your `categorical_verdict` MUST match your prose critique:\n"
            "   - `ACCEPT`: Publishable virtually as-is; zero fatal or major substantive gaps.\n"
            "   - `MINOR_REVISION`: Sound identification/methodology and deep domain contribution; "
            "only local exposition, display clarifications, or minor caveats needed.\n"
            "   - `MAJOR_REVISION`: Meaningful core effort, but has publication-blocking analytical, "
            "interpretive, missing-comparison, unverified-number, or severe redundancy defects.\n"
            "   - `DESK_REJECT`: Fatal methodological invalidity (e.g., naive independence over "
            "nested data, causal claims on unadjusted cross-sectional correlations, crippled "
            "strawman baselines, fabricated/contradictory statistics, or shallow AI slop).\n"
            "4. Use the full 1.0-10.0 scale (one decimal place permitted, e.g., 6.4, 7.8). "
            "Respond ONLY with a single valid JSON object matching the requested schema."
        )

        dim_keys_example = ",\n    ".join(
            f'"{d.id}": {{"score": 6.5, "justification": "1-2 specific evidence-anchored sentences"}}'
            for d in dims
        )

        ms_body = blinded.blinded_markdown
        if len(ms_body) > 280_000:
            # Never excise Results or Discussion; only trim excess tail inside Bibliography/Supplement
            ms_body = (
                ms_body[:245_000]
                + "\n\n[... trailing supplemental/bibliography lines condensed for context window ...]\n\n"
                + ms_body[-30_000:]
            )

        prompt = (
            f"# Blinded Manuscript Submission for {full_name} ({venue})\n"
            f"- **Track**: `{track}`\n"
            f"- **Word Count**: ~{blinded.word_count} words ({blinded.page_count} pages)\n"
            f"- **Format Rule**: {fmt_note}\n\n"
            f"## Venue Expectations ({venue})\n{exp_bullets}\n"
            f"{forensic_context}\n"
            f"## Tri-Track 8-Dimension Rubric (`1.0` to `10.0`)\n"
            + "\n".join(dim_spec_lines)
            + "\n\n## Blinded Full Manuscript Text\n"
            + ms_body
            + "\n\n## Required JSON Response Format\n"
            "Return ONLY a valid JSON object with these exact keys:\n"
            "{\n"
            '  "categorical_verdict": "ACCEPT" | "MINOR_REVISION" | "MAJOR_REVISION" | "DESK_REJECT",\n'
            '  "summary": "120-200 word candid editorial assessment stating readiness for publication",\n'
            '  "strengths": ["3-6 specific evidence-anchored strengths"],\n'
            '  "weaknesses": ["3-8 specific, actionable weaknesses citing sections/tables"],\n'
            '  "blocking_defects": [\n'
            '    {"code": "SHORT_UPPER_CODE", "severity": "FATAL" | "MAJOR", '
            '"location": "Section/Table", "description": "exact blocking defect", '
            '"actionable_fix": "concrete falsifiable fix"}\n'
            "  ],\n"
            '  "dimensions": {\n'
            f"    {dim_keys_example}\n"
            "  },\n"
            '  "questions_for_authors": ["2-4 sharp referee questions"],\n'
            '  "suggestions": ["2-5 concrete improvement steps"]\n'
            "}"
        )

        # Nothing a referee left out is filled in. Before v2.1.1 a missing score became 5.0, missing
        # strengths or weaknesses became stock sentences, and missing defects counted as none.
        dim_ids = [d.id for d in dims]
        ask = prompt
        for _ in range(2):
            raw = panel.generate_json(
                ask,
                system_prompt=system_prompt,
                spec=spec,
                stage=f"draw_{draw_index}_{persona.persona_id}",
            )
            missing = _missing_from_answer(raw, dim_ids)
            if not missing:
                break
            ask = (
                f"{prompt}\n\nCRITICAL: Your previous answer had no usable {', '.join(missing)}. "
                "Return the complete JSON object again with every requested key. "
                "If there are no blocking defects, give an empty list for them."
            )
        else:
            raise IncompleteRefereeAnswerError(
                f"Referee {draw_index} ({persona.label}) twice gave no usable "
                f"{', '.join(missing)}. This review has no result. Run it again."
            )

        summary = str(raw["summary"]).strip()
        strengths = _texts(raw["strengths"])
        weaknesses = _texts(raw["weaknesses"])
        raw_verdict = str(raw["categorical_verdict"]).strip()
        enforce_prose = bool(
            (self.config.get("veto") or {}).get("enforce_prose_verdict_consistency", True)
        )
        reconciled_verdict, prose_overridden = reconcile_verdict_with_prose(
            raw_verdict, summary, weaknesses, enforce=enforce_prose
        )

        defects: list[BlockingDefect] = []
        for item in raw["blocking_defects"]:
            sev = str(item.get("severity") or "MAJOR").strip().upper()
            if sev not in {"FATAL", "MAJOR"}:
                sev = "MAJOR"
            defects.append(
                BlockingDefect(
                    code=str(item.get("code") or "BLOCKING_DEFECT").strip().upper()[:48],
                    severity=sev,  # type: ignore[arg-type]
                    location=str(item.get("location") or "Manuscript").strip()[:80],
                    description=str(item["description"]).strip(),
                    actionable_fix=str(item.get("actionable_fix") or "").strip(),
                )
            )

        dim_scores = _dimension_scores(raw, dim_ids)
        dim_justs: dict[str, str] = {}
        for dim_id in dim_ids:
            entry = raw["dimensions"][dim_id]
            dim_justs[dim_id] = (
                str(entry.get("justification") or "").strip() if isinstance(entry, dict) else ""
            )

        raw_mean = sum(dim_scores.values()) / max(1, len(dim_scores))
        return RefereeDraw(
            draw_index=draw_index,
            persona_id=persona.persona_id,
            persona_label=persona.label,
            judge_provider=spec.provider,
            judge_model=spec.model,
            categorical_verdict=reconciled_verdict,
            raw_categorical_verdict=raw_verdict,
            prose_verdict_override=prose_overridden,
            summary=summary,
            strengths=strengths,
            weaknesses=weaknesses,
            blocking_defects=defects,
            dimension_scores=dim_scores,
            dimension_justifications=dim_justs,
            questions_for_authors=[
                str(q).strip() for q in (raw.get("questions_for_authors") or []) if str(q).strip()
            ],
            suggestions=[str(s).strip() for s in (raw.get("suggestions") or []) if str(s).strip()],
            overall_raw_mean=raw_mean,
        )

    def _render_markdown_report(self, rep: QMARGateReport) -> str:
        unchecked = rep.forensics.not_checked_codes
        if not rep.passed:
            badge = f"FAIL ({rep.gate_status})"
        elif unchecked:
            badge = f"PASS, BUT NOT EVERYTHING WAS CHECKED ({', '.join(unchecked)})"
        else:
            badge = "PASS (ALL FIVE GATES CLEARED)"
        if rep.draws:
            verdict_source = "Consensus Editorial Recommendation"
            score_lines = [
                f"- **Weighted Overall Score**: `{rep.overall_weighted_score:.2f} / 10.0`",
                (
                    f"- **MFRM Latent Quality Posterior**: `theta = {rep.mfrm.theta_mean:.3f}` "
                    f"(SD `{rep.mfrm.theta_sd:.3f}`, 90% Lower Bound `{rep.mfrm.theta_lower90:.3f}` vs. "
                    f"Venue Cutoff `tau_v = {rep.mfrm.venue_cutoff_tau if rep.mfrm.venue_cutoff_tau is not None else 'UNCALIBRATED'}`)"
                ),
            ]
        else:
            verdict_source = "Editorial Recommendation (by rule, without referees)"
            score_lines = [
                "- **Weighted Overall Score**: none, because no referee read the manuscript"
            ]
        lines = [
            f"# {SYSTEM_NAME} v{rep.qmar_version} ({SYSTEM_FULL_NAME}) — Five-Gate Assessment Report",
            "",
            f"- **Gate Verdict**: **{badge}**",
            f"- **{verdict_source}**: `{rep.editorial_recommendation}`",
            f"- **Target Venue & Track**: `{rep.venue}` (`{rep.track}`)",
            *score_lines,
            (
                f"- **Billing Ledger**: `{rep.billing_summary.get('n_calls', 0)}` LLM call(s), "
                f"Billed USD = `${rep.billing_summary.get('billed_cost_usd', 0.0):.4f}` "
                f"(Est. API-Equivalent = `${rep.billing_summary.get('estimated_api_equivalent_cost_usd', 0.0):.4f}`)"
            ),
            "",
            "## Gate 1 & Gate 2: Deterministic `$0.00` Forensic Pre-Gate & Blinding",
            f"- **Forensic Status**: `{rep.forensics.status}`",
            f"- **What Was Checked**: {rep.forensics.coverage_line()}",
            f"- **Blinding Stripped Categories**: `{', '.join(rep.manuscript_meta.get('stripped_fingerprint_categories', [])) or 'none'}`",
        ]
        if rep.forensics.findings:
            for f in rep.forensics.findings:
                lines.append(
                    f"  - **[{f.severity}] `{f.code}`**: {f.message} (`{f.evidence[:140]}`)"
                )
        else:
            lines.append("  - No problems found in what was checked.")

        lines.extend(
            [
                "",
                "## Gate 4: Non-Compensatory Editorial Veto Assessment",
                f"- **Veto Cleared**: `{rep.veto.cleared}`",
                f"- **Referee Verdict Distribution**: `{rep.veto.verdict_counts}` (`ACCEPT/MINOR` = `{rep.veto.accept_or_minor_fraction:.0%}`)",
            ]
        )
        if rep.veto.veto_reasons:
            for vr in rep.veto.veto_reasons:
                lines.append(f"  - **VETO**: {vr}")

        if rep.draws:
            lines.extend(
                [
                    "",
                    "## Tri-Track Capped Dimension Medians",
                    "",
                    "| Dimension | Median |",
                    "| :--- | :---: |",
                ]
            )
            for d_id, val in rep.dimension_medians.items():
                lines.append(f"| `{d_id}` | `{val:.2f}` |")

        lines.extend(["", "## Gate 3: Individual Adversarial Referee Draws"])
        if not rep.draws:
            lines.append("- None. No referee read the manuscript.")
        for dr in rep.draws:
            override_tag = (
                " *(prose-consistency override applied)*" if dr.prose_verdict_override else ""
            )
            lines.extend(
                [
                    "",
                    f"### Draw {dr.draw_index}: {dr.persona_label} (`{dr.judge_provider}/{dr.judge_model}`)",
                    f"- **Categorical Verdict**: `{dr.categorical_verdict}`{override_tag} | **Raw Mean**: `{dr.overall_raw_mean:.2f}`",
                    f"- **Summary**: {dr.summary}",
                    "- **Key Weaknesses**:",
                ]
            )
            for w in dr.weaknesses[:6]:
                lines.append(f"  - {w}")
            if dr.blocking_defects:
                lines.append("- **Blocking Defects**:")
                for b in dr.blocking_defects:
                    lines.append(
                        f"  - `[{b.severity}] {b.code}` ({b.location}): {b.description} -> *Fix*: {b.actionable_fix}"
                    )
        lines.append("")
        return "\n".join(lines)
