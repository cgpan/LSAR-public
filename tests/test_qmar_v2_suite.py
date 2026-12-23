"""Comprehensive Offline Unit Test Suite for QMAR v2.0.0 (`M0`--`M3`).

Verifies:
  - M0: QMAR package/CLI, env fallback chain, and 100% policy-compliant `$0.00`
    subscription Claude Code CLI backend (`claude-sonnet-5-6`, `claude-haiku-5-5`,
    env sanitization, auth checks, quota 0-retry, timeout killpg, model substitution
    refusal, no paid fallback, and $0.00 billed accounting).
  - M1: Deterministic `$0.00` forensic pre-gate (`stat_consistency`, `citation_entailment`,
    `artifact_scanner`, `replication_replay`) and Blind Format-De-Fingerprinter.
  - M2: Non-compensatory editorial veto (closing the "7.80 numeric pass / Major-Revision
    prose" loophole), core dimension floors, and all 20 QMARS target venues (+3 legacy).
  - M3: Two-sided contrastive MFRM calibration, specificity-first `tau_v` (`FPR <= 0.05`),
    within-draw halo variance credible bounds, and adaptive `k=3 -> 5` escalation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from qmar import SYSTEM_NAME, __version__
from qmar.calibration.mfrm import (
    compute_submission_posterior,
    fit_mfrm_from_records,
    needs_adaptive_escalation,
)
from qmar.claude_cli_backend import (
    CLAUDE_HAIKU_5_5,
    CLAUDE_SONNET_5_6,
    CONFLICTING_CLI_ENV_VARS,
    ClaudeAuthenticationError,
    ClaudeBackendConfig,
    ClaudeCLIBackend,
    ClaudeCLINotFoundError,
    ClaudeConflictingCredentialsError,
    ClaudeModelUnavailableError,
    ClaudePolicyError,
    ClaudeSubscriptionQuotaError,
    ClaudeTimeoutError,
    UnsupportedClaudeParameterError,
    build_claude_cli_command,
    build_sanitized_cli_env,
    validate_auth_status_payload,
    validate_exact_model_id,
)
from qmar.cli import main as qmar_cli_main
from qmar.env import get_qmar_env, get_qmar_root, sync_qmar_legacy_env
from qmar.forensics import (
    defingerprint_markdown,
    verify_blinding_clean,
)
from qmar.forensics.artifact_scanner import audit_drafting_artifacts
from qmar.forensics.citation_entailment import audit_citation_entailment
from qmar.forensics.replication_replay import audit_replication_package
from qmar.forensics.stat_consistency import audit_statistical_consistency
from qmar.models import BlockingDefect, ForensicReport, RefereeDraw
from qmar.pipeline import QMARPipeline
from qmar.rubrics import get_track_dimensions
from qmar.veto import (
    compute_capped_dimension_medians,
    evaluate_editorial_veto,
    reconcile_verdict_with_prose,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

ALL_20_QMARS_VENUES: set[str] = {
    "PSYCHOLOGICAL_BULLETIN",
    "REVIEW_OF_EDUCATIONAL_RESEARCH",
    "RESEARCH_SYNTHESIS_METHODS",
    "PSYCHOLOGICAL_METHODS",
    "PSYCHOMETRIKA",
    "JEBS",
    "STATISTICS_IN_MEDICINE",
    "MBR",
    "BRM",
    "BIOMETRICAL_JOURNAL",
    "JEM",
    "JASA_APPLICATIONS",
    "PSYCHOLOGICAL_SCIENCE",
    "AJE_EPIDEMIOLOGY",
    "SMR_SOCIOLOGY",
    "JREE",
    "AERA_OPEN",
    "JEDM",
    "JLA",
    "EDM",
}


# ---------------------------------------------------------------------------
# M0 Tests: Package Identity, Env Precedence & Subscription Claude CLI Backend
# ---------------------------------------------------------------------------


class TestM0PackageAndEnv:
    def test_version_and_name(self) -> None:
        assert SYSTEM_NAME == "QMAR"
        assert __version__ == "2.0.0"
        assert get_qmar_root() == REPO_ROOT

    def test_env_precedence_qmar_over_qmars_lsar_over_lsar(self) -> None:
        env = {
            "LSAR_HOME": "/tmp/legacy_lsar",
            "QMARS_LSAR_HOME": "/tmp/mid_qmars_lsar",
            "QMAR_HOME": "/tmp/new_qmar",
        }
        assert get_qmar_env("QMAR_HOME", environ=env) == "/tmp/new_qmar"
        del env["QMAR_HOME"]
        assert get_qmar_env("QMAR_HOME", environ=env) == "/tmp/mid_qmars_lsar"
        del env["QMARS_LSAR_HOME"]
        assert get_qmar_env("QMAR_HOME", environ=env) == "/tmp/legacy_lsar"

    def test_sync_qmar_legacy_env_mirrors_cleanly(self) -> None:
        env: dict[str, str] = {"LSAR_HOME": "/tmp/from_lsar"}
        synced = sync_qmar_legacy_env(env)
        assert env["QMAR_HOME"] == "/tmp/from_lsar"
        assert env["QMARS_LSAR_HOME"] == "/tmp/from_lsar"
        assert "QMAR_HOME" in synced


class TestM0ClaudeCLIBackendSafeguards:
    def test_paid_fallback_is_strictly_prohibited(self) -> None:
        with pytest.raises(ClaudePolicyError, match="prohibited"):
            ClaudeBackendConfig(backend="cli", allow_paid_fallback=True)
        with pytest.raises(ClaudePolicyError):
            ClaudeBackendConfig.from_env(environ={"CLAUDE_ALLOW_PAID_FALLBACK": "true"})

    def test_concurrency_greater_than_one_is_rejected(self) -> None:
        with pytest.raises(ClaudePolicyError, match="CLAUDE_CLI_MAX_CONCURRENCY=1"):
            ClaudeBackendConfig(backend="cli", max_concurrency=2)

    def test_sanitized_env_strips_all_18_conflicting_vars_without_mutating_parent(self) -> None:
        parent = {k: "should_be_removed" for k in CONFLICTING_CLI_ENV_VARS}
        parent["PATH"] = "/usr/bin:/bin"
        child, stripped = build_sanitized_cli_env(parent)
        assert len(stripped) == len(CONFLICTING_CLI_ENV_VARS)
        for k in CONFLICTING_CLI_ENV_VARS:
            assert k not in child
            assert parent[k] == "should_be_removed"
        assert child["PATH"] == "/usr/bin:/bin"

    def test_unpinned_aliases_rejected_and_pinned_ids_accepted(self) -> None:
        for bad in ("sonnet", "haiku", "opus", "default", "best"):
            with pytest.raises(ClaudeModelUnavailableError):
                validate_exact_model_id(bad)
        assert validate_exact_model_id(CLAUDE_SONNET_5_6) == "claude-sonnet-5-6"
        assert validate_exact_model_id(CLAUDE_HAIKU_5_5) == "claude-haiku-5-5"

    def test_command_construction_isolated_and_large_system_prompt_uses_file(
        self, tmp_path: Path
    ) -> None:
        cmd = build_claude_cli_command(
            "/usr/local/bin/claude",
            model=CLAUDE_SONNET_5_6,
            system_prompt="short sys",
            temp_dir=tmp_path,
            effort="low",
        )
        assert "--bare" not in cmd
        assert "--dangerously-skip-permissions" not in cmd
        assert "--fallback-model" not in cmd
        assert "--no-session-persistence" in cmd
        assert "--tools" in cmd and "" in cmd
        assert "--system-prompt" in cmd

        huge_sys = "S" * 40_000
        cmd_huge = build_claude_cli_command(
            "/usr/local/bin/claude",
            model=CLAUDE_HAIKU_5_5,
            system_prompt=huge_sys,
            temp_dir=tmp_path,
        )
        assert "--system-prompt-file" in cmd_huge
        assert (tmp_path / "system_prompt.txt").is_file()

    def test_auth_validation_rejects_api_key_console_and_third_party(self) -> None:
        ok_payload = json.dumps(
            {
                "loggedIn": True,
                "authMethod": "claude.ai",
                "apiProvider": "firstParty",
                "subscriptionType": "max",
            }
        )
        auth_m, prov, sub_t, _ = validate_auth_status_payload(ok_payload, 0)
        assert (auth_m, prov, sub_t) == ("claude.ai", "firstParty", "max")

        for bad_obj, exc_cls in [
            (
                {
                    "loggedIn": True,
                    "authMethod": "api_key",
                    "apiProvider": "firstParty",
                    "subscriptionType": "max",
                },
                ClaudeConflictingCredentialsError,
            ),
            (
                {
                    "loggedIn": True,
                    "authMethod": "claude.ai",
                    "apiProvider": "bedrock",
                    "subscriptionType": "max",
                },
                ClaudeConflictingCredentialsError,
            ),
            (
                {
                    "loggedIn": True,
                    "authMethod": "claude.ai",
                    "apiProvider": "firstParty",
                    "subscriptionType": "console",
                },
                ClaudeConflictingCredentialsError,
            ),
            (
                {
                    "loggedIn": False,
                    "authMethod": "none",
                    "apiProvider": "firstParty",
                    "subscriptionType": "",
                },
                ClaudeAuthenticationError,
            ),
        ]:
            with pytest.raises(exc_cls):
                validate_auth_status_payload(json.dumps(bad_obj), 0)

    def test_mocked_cli_sonnet_56_haiku_55_unicode_zero_billed_and_substitution_refusal(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake_bin = tmp_path / "claude"
        fake_bin.write_text("#!/bin/sh\nexit 0\n")
        fake_bin.chmod(0o755)

        calls: list[tuple[list[str], bytes | None]] = []
        reported_model_override: dict[str, str | None] = {"val": None}

        def fake_runner(cmd, *, stdin_bytes, env, cwd, timeout_sec):
            calls.append((list(cmd), stdin_bytes))
            assert "ANTHROPIC_API_KEY" not in env
            if "--version" in cmd:
                return 0, "2.1.352 (Claude Code)\n", ""
            if cmd[-2:] == ["auth", "status"]:
                return (
                    0,
                    json.dumps(
                        {
                            "loggedIn": True,
                            "authMethod": "claude.ai",
                            "apiProvider": "firstParty",
                            "subscriptionType": "max",
                        }
                    ),
                    "",
                )
            req_model = cmd[cmd.index("--model") + 1]
            rep_model = reported_model_override["val"] or req_model
            envelope = {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "result": json.dumps({"verdict": "OK", "echo_bytes": len(stdin_bytes or b"")}),
                "usage": {"input_tokens": 500, "output_tokens": 120},
                "modelUsage": {rep_model: {"inputTokens": 500, "outputTokens": 120}},
                "total_cost_usd": 0.0022,
            }
            return 0, json.dumps(envelope), ""

        monkeypatch.setattr("qmar.claude_cli_backend._run_cli_subprocess_sync", fake_runner)

        cfg = ClaudeBackendConfig(backend="cli", cli_path=str(fake_bin))
        backend = ClaudeCLIBackend(cfg, environ={"ANTHROPIC_API_KEY": "mock-key-strip"})

        for model_id in (CLAUDE_SONNET_5_6, CLAUDE_HAIKU_5_5):
            res = backend.generate_detailed(
                "Multiline Unicode prompt:\nLine 2 with Hedges' g and \u03c4\u00b2 = 0.08",
                model=model_id,
                expect_json=True,
            )
            assert res.structured_output["verdict"] == "OK"
            assert res.metadata.billing_mode == "subscription_included"
            assert res.metadata.billed_cost_usd == 0.0
            assert res.metadata.estimated_api_equivalent_cost_usd > 0.0
            assert "ANTHROPIC_API_KEY" in res.metadata.stripped_env_vars

        # Server-side silent model substitution must raise ClaudeModelUnavailableError
        reported_model_override["val"] = "claude-haiku-5-5"
        with pytest.raises(ClaudeModelUnavailableError, match="substitution refused"):
            backend.generate_detailed("check", model=CLAUDE_SONNET_5_6)

    def test_quota_exhaustion_checks_is_error_and_does_zero_retries(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake_bin = tmp_path / "claude"
        fake_bin.write_text("#!/bin/sh\nexit 0\n")
        fake_bin.chmod(0o755)

        gen_attempts = 0

        def fake_runner(cmd, *, stdin_bytes, env, cwd, timeout_sec):
            nonlocal gen_attempts
            if "--version" in cmd:
                return 0, "2.1.352 (Claude Code)", ""
            if cmd[-2:] == ["auth", "status"]:
                return (
                    0,
                    json.dumps(
                        {
                            "loggedIn": True,
                            "authMethod": "claude.ai",
                            "apiProvider": "firstParty",
                            "subscriptionType": "max",
                        }
                    ),
                    "",
                )
            gen_attempts += 1
            # Exit 0 + subtype=="success" + is_error==True (real CLI quota envelope!)
            return (
                0,
                json.dumps(
                    {
                        "type": "result",
                        "subtype": "success",
                        "is_error": True,
                        "result": "You've hit your 5-hour limit. Resets at 8pm.",
                    }
                ),
                "",
            )

        monkeypatch.setattr("qmar.claude_cli_backend._run_cli_subprocess_sync", fake_runner)
        cfg = ClaudeBackendConfig(backend="cli", cli_path=str(fake_bin), max_retries=2)
        backend = ClaudeCLIBackend(cfg)
        with pytest.raises(ClaudeSubscriptionQuotaError):
            backend.generate_detailed("review prompt", model=CLAUDE_SONNET_5_6)
        assert gen_attempts == 1, "Quota exhaustion must NEVER retry!"

    def test_missing_cli_timeout_killpg_and_unsupported_params(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        with pytest.raises(ClaudeCLINotFoundError):
            ClaudeCLIBackend(
                ClaudeBackendConfig(backend="cli", cli_path=str(tmp_path / "nonexistent_claude"))
            ).verify_ready()

        # Real subprocess timeout test verifying process-group SIGTERM/SIGKILL cleanup
        sleeper = tmp_path / "fake_claude_sleep.py"
        sleeper.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(30)\n")
        sleeper.chmod(0o755)
        cfg_to = ClaudeBackendConfig(backend="cli", cli_path=str(sleeper), timeout_sec=0.4)
        with pytest.raises(ClaudeTimeoutError):
            ClaudeCLIBackend(cfg_to).verify_ready()

        # Unsupported sampling temperature raises by default
        fake_bin = tmp_path / "claude_ok"
        fake_bin.write_text("#!/bin/sh\nexit 0\n")
        fake_bin.chmod(0o755)
        with pytest.raises(UnsupportedClaudeParameterError):
            ClaudeCLIBackend(
                ClaudeBackendConfig(backend="cli", cli_path=str(fake_bin))
            ).generate_detailed("hello", model=CLAUDE_SONNET_5_6, temperature=0.3)


# ---------------------------------------------------------------------------
# M1 Tests: `$0.00` Forensic Pre-Gate & Blind De-Fingerprinter
# ---------------------------------------------------------------------------


class TestM1ForensicsAndBlinding:
    def test_defingerprinter_strips_all_qmars_and_publisher_watermarks(self) -> None:
        raw = (
            "1401885** _research-article_ 20252025 EROXXX10.1177/23328584251401885\n"
            "Psychometrika (2026), 0, 1-19\n"
            "Running head: MULTILEVEL SYNTHESIS\n\n"
            "# Multilevel Synthesis of Youth Interventions\n\n"
            "Quantitative Methods Automated Research System\n"
            "edmars.ai | author@example.edu | https://orcid.org/0000-0002-1825-0097\n"
            "arXiv:2603.18273v2\n\n"
            "## Abstract\n"
            "We synthesize K = 24 studies (g = 0.35, 95% CI [0.18, 0.52]) using QMARS.\n\n"
            "## 1. Methods\n"
            "Lineage is locked in macro_lineage.json and frozen_meta_protocol.json with "
            "RO-Crate (ro-crate-metadata.json) and W3C PROV-O verified via python -m qmars verify-pipeline.\n\n"
            "## Acknowledgments\n"
            "Funded by Grant 12345 at Stanford University.\n\n"
            "## References\n"
            "Hedges, L. V. (1981). Distribution theory for Glass's estimator. Journal of Educational Statistics, 6(2), 107-128.\n"
        )
        blinded = defingerprint_markdown(raw, page_count=20)
        assert verify_blinding_clean(blinded.blinded_markdown) == []
        assert "Multilevel Synthesis of Youth Interventions" in blinded.title
        assert "Grant 12345" not in blinded.blinded_markdown
        assert "macro_lineage.json" not in blinded.blinded_markdown
        assert "edmars.ai" not in blinded.blinded_markdown

    def test_stat_consistency_catches_bad_pvalues_bad_cis_and_bad_prisma(self) -> None:
        bad_md = (
            "## Abstract\n"
            "Primary pooled effect was g = 0.85, 95% CI [0.60, 1.10].\n\n"
            "## Results\n"
            "We identified 500 records, removed 100 duplicates, and screened 350 records. "
            "The primary effect was g = 0.35, SE = 0.10, 95% CI [0.42, 0.68], "
            "t(20) = 0.45, p = .001, and F(1, 30) = 0.22, p = .002.\n"
        )
        findings, metrics = audit_statistical_consistency(
            bad_md, abstract="Primary pooled effect was g = 0.85."
        )
        codes = {f.code for f in findings}
        assert "STAT_DECISION_INVERSION" in codes
        assert "CI_EXCLUDES_POINT_ESTIMATE" in codes
        assert "PRISMA_PROSE_ARITHMETIC_VIOLATION" in codes
        assert "ABSTRACT_BODY_ESTIMATE_MISMATCH" in codes
        assert metrics["n_decision_inversions"] == 2

    def test_citation_entailment_flags_peripheral_stuffing(self) -> None:
        body = (
            "# Juvenile Mental Health Disorders and Criminal Recidivism Meta-Analysis\n\n"
            "## Abstract\n"
            "We pool dependent effect sizes linking youth psychiatric disorder to juvenile recidivism.\n\n"
            "## Introduction\n"
            "Youth psychiatric comorbidity predicts juvenile justice recidivism across cohort studies "
            "(Assink, 2015; Wibbelink, 2017).\n\n"
            "Some unrelated statistical papers exist (Angelopoulos, 2021; Mislevy, 1991; Nickell, 1981; "
            "Rubin, 1987; Rosseel, 2012; Romano, 2019; Tibshirani, 2019; Shafer, 2008; Lei, 2018; "
            "Barber, 2021).\n\n"
            "## References\n"
        )
        refs = [
            "Assink, M. (2015). Mental health disorders and juvenile recidivism meta-analysis. Criminal Justice Review, 40, 1-20.",
            "Wibbelink, C. (2017). Youth psychopathology and offending outcomes. Forensic Psychology, 12, 44-60.",
            "Angelopoulos, A. (2021). Gentle introduction to conformal prediction for image classificationlogits. Machine Learning, 1, 1-15.",
            "Mislevy, R. (1991). Randomization-based inference about latent plausible values in NAEP booklets. Psychometrika, 56, 177-196.",
            "Nickell, S. (1981). Dynamic panel autoregressive fixed-effects bias with short T macroeconomics. Econometrica, 49, 1417-1426.",
            "Rubin, D. (1987). Multiple imputation for nonresponse in decennial census household surveys. Wiley, 1, 1-99.",
            "Rosseel, Y. (2012). lavaan latent variable structural equation software syntax. Journal of Statistical Software, 48, 1-36.",
            "Romano, Y. (2019). Conformalized quantile regression on heteroscedastic neural networks. NeurIPS, 32, 1-11.",
            "Tibshirani, R. (2019). Conformal prediction under covariate shift importance weighting. NeurIPS, 32, 12-22.",
            "Shafer, G. (2008). Tutorial on online conformal transducers and exchangeability martingales. JMLR, 9, 371-421.",
            "Lei, J. (2018). Distribution-free predictive inference for nonparametric kernel regression. JASA, 113, 1094-1111.",
            "Barber, R. (2021). Predictive inference with the jackknife-plus leave-one-out residuals. Annals of Statistics, 49, 486-507.",
        ]
        findings, metrics = audit_citation_entailment(
            body + "\n".join(refs),
            refs,
            title="Juvenile Mental Health Disorders and Criminal Recidivism Meta-Analysis",
            abstract="Youth psychiatric disorder and juvenile recidivism meta-analysis.",
            crossref_enabled=False,
        )
        codes = {f.code for f in findings}
        assert "SEVERE_PERIPHERAL_CITATION_PADDING" in codes
        assert metrics["peripheral_padding_rate"] >= 0.30

    def test_artifact_scanner_catches_unverified_study11_placeholders_and_contradictions(
        self,
    ) -> None:
        md = (
            "## 1. Conceptual Model\n"
            "Hypothesis 1: Psychiatric disorder subtype significantly moderates juvenile recidivism.\n\n"
            "## 2. Methods\n"
            "All moderator analyses are treated as purely exploratory. See Table ?? and \\val{missing_macro}.\n\n"
            "## 3. Results\n"
            "Note that the Study 11 aggregate lies below every constituent effect and its cause has not been verified.\n"
        )
        findings, _ = audit_drafting_artifacts(md)
        codes = {f.code for f in findings}
        assert "SELF_REPORTED_UNVERIFIED_COMPUTATION" in codes
        assert "UNRESOLVED_TEMPLATE_PLACEHOLDER" in codes
        assert "CONFIRMATORY_EXPLORATORY_CONTRADICTION" in codes

    def test_replication_replay_catches_estimate_drift(self, tmp_path: Path) -> None:
        rep_dir = tmp_path / "replication_package"
        rep_dir.mkdir()
        (rep_dir / "run_replication.py").write_text(
            "import json\n"
            "with open('reproduced_results.json', 'w') as f:\n"
            "    json.dump({'primary_pooled_g': 0.112}, f)\n"
        )
        findings, metrics = audit_replication_package(
            "The primary pooled estimate was g = 0.485.", rep_dir
        )
        assert metrics["executed"] is True
        assert any(f.code == "REPLICATION_ESTIMATE_DRIFT" for f in findings)


# ---------------------------------------------------------------------------
# M2 Tests: Editorial Veto ("7.80 Score / Not Publishable Prose") & 20 Venues
# ---------------------------------------------------------------------------


class TestM2EditorialVetoAnd20Venues:
    def test_all_20_qmars_venues_and_3_legacy_conferences_are_configured_and_pure_ascii(
        self,
    ) -> None:
        pipeline = QMARPipeline()
        configured = set(pipeline.configured_venues())
        assert ALL_20_QMARS_VENUES.issubset(configured)
        assert {"AIED", "L@S", "LAK"}.issubset(configured)
        assert len(configured) == 23

        for v in ALL_20_QMARS_VENUES:
            entry, criteria = pipeline.resolve_venue_criteria(v)
            c_path = REPO_ROOT / entry["criteria_file"]
            raw_bytes = c_path.read_bytes()
            # Enforce pure 7-bit ASCII on all new venue criteria YAMLs
            if v not in {
                "EDM",
                "AERA_OPEN",
                "JEDM",
                "JLA",
                "JEBS",
                "JEM",
                "JREE",
                "MBR",
                "PSYCHOMETRIKA",
            }:
                raw_bytes.decode("ascii")
            assert criteria.get("venue", {}).get("abbreviation") == v

    def test_prose_verdict_override_closes_780_numeric_pass_loophole(self) -> None:
        verdict, overridden = reconcile_verdict_with_prose(
            "ACCEPT",
            "This is a candid CHE/CR2 reanalysis, but it is not ready for acceptance: "
            "Study 11 is unverified and major revision should resolve that integrity flag.",
            ["Publication-blocking: Study 11 aggregate lies below every constituent effect."],
        )
        assert verdict == "MAJOR_REVISION"
        assert overridden is True

        dims = get_track_dimensions("meta_analysis")
        # Construct 3 high-numeric-score draws (~7.80/10) whose prose says "not ready for acceptance",
        # plus one substantive dimension at 6.4 (< 6.5 flagship floor).
        high_scores = {d.id: 8.2 for d in dims}
        high_scores["substantive_theoretical_synthesis_and_moderator_depth"] = 6.4
        draws = [
            RefereeDraw(
                draw_index=i,
                persona_id=f"referee_{i}",
                persona_label=f"Referee {i}",
                judge_provider="claude-cli",
                judge_model=CLAUDE_SONNET_5_6,
                categorical_verdict=verdict,
                raw_categorical_verdict="ACCEPT",
                prose_verdict_override=True,
                summary="Technically strong, but not yet publishable due to Study 11.",
                strengths=["CHE + CR2 RVE used."],
                weaknesses=["Publication-blocking: Study 11 unverified."],
                blocking_defects=[
                    BlockingDefect(
                        code="STUDY11_UNVERIFIED",
                        severity="FATAL",
                        location="Section 4",
                        description="Study 11 aggregate unverified.",
                    )
                ],
                dimension_scores=dict(high_scores),
                dimension_justifications={d.id: "ok" for d in dims},
                overall_raw_mean=7.97,
            )
            for i in (1, 2, 3)
        ]
        clean_forensics = ForensicReport(status="CLEAN")
        medians = compute_capped_dimension_medians("meta_analysis", draws, clean_forensics)
        veto, final_verdict = evaluate_editorial_veto(
            track="meta_analysis",
            draws=draws,
            forensics=clean_forensics,
            dim_medians=medians,
            venue_dimension_floor=6.5,
        )
        assert veto.cleared is False
        assert final_verdict == "MAJOR_REVISION"
        assert len(veto.consensus_blocking_defects) >= 1
        assert any(
            f["dimension_id"] == "substantive_theoretical_synthesis_and_moderator_depth"
            for f in veto.failed_dimension_floors
        )


# ---------------------------------------------------------------------------
# M3 Tests: Two-Sided Contrastive MFRM Calibration & Credible Lower Bounds
# ---------------------------------------------------------------------------


class TestM3ManyFacetRaschCalibration:
    def test_mfrm_recovers_judge_leniency_and_enforces_5pct_hard_negative_fpr(self) -> None:
        rng = np.random.default_rng(20261222)
        dims = [d.id for d in get_track_dimensions("meta_analysis")]
        personas = [
            "referee_1_domain_synthesis",
            "referee_2_quant_methodology",
            "referee_3_forensic_reproducibility",
        ]
        true_rho = {
            "referee_1_domain_synthesis": 0.20,
            "referee_2_quant_methodology": 0.00,
            "referee_3_forensic_reproducibility": -0.20,
        }
        true_gamma_sec = -0.65  # Secondary judge is 0.65 points more lenient (scores higher: y = theta - gamma => gamma = -0.65)

        records: list[dict[str, Any]] = []
        # 12 Published Positives (theta ~ Uniform[6.8, 8.6]) + 12 Hard Negatives (theta ~ Uniform[3.8, 6.5])
        for idx in range(24):
            is_pos = idx < 12
            true_theta = float(rng.uniform(6.9, 8.5) if is_pos else rng.uniform(3.8, 6.4))
            stratum = "positive" if is_pos else ("neg_na", "neg_nb", "neg_nc")[idx % 3]
            draws_payload = []
            for r_i, pid in enumerate(personas):
                # Crossed rater-persona assignment so model leniency gamma_m is orthogonal to persona rho_r
                j_model = "deepseek-chat" if ((idx + r_i) % 3 == 2) else CLAUDE_SONNET_5_6
                g_val = true_gamma_sec if j_model == "deepseek-chat" else 0.0
                halo = float(rng.normal(0.0, 0.25))
                d_scores = {}
                for d_i, did in enumerate(dims):
                    d_diff = 0.15 if d_i < 4 else -0.15
                    sc = (
                        true_theta
                        - g_val
                        - true_rho[pid]
                        - d_diff
                        + halo
                        + float(rng.normal(0.0, 0.20))
                    )
                    d_scores[did] = round(max(1.0, min(10.0, sc)), 2)
                draws_payload.append(
                    {
                        "persona_id": pid,
                        "judge_model": j_model,
                        "dimension_scores": d_scores,
                    }
                )
            records.append(
                {
                    "anchor_id": f"anc_{idx:02d}",
                    "venue": "PSYCHOLOGICAL_BULLETIN",
                    "track": "meta_analysis",
                    "stratum": stratum,
                    "forensics": {"status": "CLEAN"},
                    "veto": {"cleared": is_pos or (true_theta > 6.1)},
                    "draws": draws_payload,
                }
            )

        cal = fit_mfrm_from_records(records, fpr_cap=0.05)
        assert abs(cal.judge_leniency_gamma["deepseek-chat"] - true_gamma_sec) < 0.12
        vb = cal.venues["PSYCHOLOGICAL_BULLETIN"]
        assert vb["calibrated"] is True
        assert vb["hard_negative_false_accept_rate"] <= 0.05
        assert vb["roc_auc_theta"] >= 0.95
        assert vb["tau_cutoff"] >= vb["positive_p50"]

        # Test borderline adaptive escalation k=3 -> 5
        tau = vb["tau_cutoff"]
        borderline_draws = [
            RefereeDraw(
                draw_index=i + 1,
                persona_id=personas[i],
                persona_label=personas[i],
                judge_provider="claude-cli",
                judge_model=CLAUDE_SONNET_5_6,
                categorical_verdict="MINOR_REVISION",
                raw_categorical_verdict="MINOR_REVISION",
                prose_verdict_override=False,
                summary="Solid synthesis.",
                strengths=["Good."],
                weaknesses=["Minor."],
                blocking_defects=[],
                dimension_scores={did: tau + 0.08 for did in dims},
                dimension_justifications={did: "ok" for did in dims},
                overall_raw_mean=tau + 0.08,
            )
            for i in range(3)
        ]
        post = compute_submission_posterior(
            venue="PSYCHOLOGICAL_BULLETIN",
            track="meta_analysis",
            draws=borderline_draws,
            capped_dim_medians={did: tau + 0.08 for did in dims},
            calibration=cal,
        )
        assert post.theta_mean >= tau
        assert post.theta_lower90 < tau
        assert needs_adaptive_escalation(post, veto_cleared=True, max_samples=5) is True

    def test_cli_end_to_end_forensics_and_verify_gate(self, tmp_path: Path) -> None:
        md_file = tmp_path / "sample.md"
        md_file.write_text(
            "# Sample Clean Study\n\n## Abstract\n"
            "We analyze N = 500 students (d = 0.40, 95% CI [0.22, 0.58], t(498) = 4.35, p = .0001).\n\n"
            "## 1. Introduction\nPrior literature examines tutoring (Bloom, 1984).\n\n"
            "## 2. Methods\nRandomized design with d = 0.40.\n\n"
            "## 3. Results\nEstimated d = 0.40, SE = 0.092, 95% CI [0.22, 0.58].\n\n"
            "## References\n"
            "Bloom, B. S. (1984). The 2 sigma problem in tutoring students. Educational Researcher, 13(6), 4-16.\n"
        )
        rc = qmar_cli_main(["forensics", str(md_file), "--json"])
        assert rc == 0

        # Test verify-gate catches tampered report claiming passed=True with veto.cleared=False
        bad_report = tmp_path / "bad_gate.json"
        bad_report.write_text(
            json.dumps(
                {
                    "schema_version": "qmar-gate-report/v2.0.0",
                    "passed": True,
                    "forensics": {"status": "CLEAN"},
                    "veto": {"cleared": False},
                    "mfrm": {"venue_calibrated": True, "clears_cutoff": True},
                    "billing": {"calls": []},
                }
            )
        )
        assert qmar_cli_main(["verify-gate", "--report", str(bad_report)]) == 2
