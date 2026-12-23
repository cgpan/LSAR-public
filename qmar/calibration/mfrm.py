"""Many-Facet Rasch / Hierarchical Linear Rater Model (`qmar/calibration/mfrm.py`).

Separates latent manuscript quality `theta_i` from:
  - venue severity `beta_v` (via specificity-first venue cutoff `tau_v`)
  - judge-model leniency `gamma_m` (anchored at 0.0 for `claude-sonnet-5-6`)
  - referee-persona severity `rho_r` (sum-to-zero across personas)
  - dimension difficulty `delta_d` (sum-to-zero per track)
  - within-draw halo variance `sigma_halo^2` (accounting for correlated dimension
    ratings within a single referee draw) + item residual variance `sigma_e^2`.

Enforces specificity-first gatekeeping:
  `tau_v = max(P50(Published_v), Q_{1 - alpha}(Unvetoed_Negatives_{v U track}))`
with `alpha = 0.05` (`<= 5%` false-accept rate on hard negatives and AI decoys), and
requires the one-sided 90% posterior credible lower bound
  `theta_{i, lower90} = theta_hat_i - 1.28155 * SE(theta_hat_i) >= tau_v`
(`Pr(theta_i >= tau_v | y_i) >= 0.90`) to certify a submission as venue-grade.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy import stats

from qmar.models import MFRMPosterior, RefereeDraw, TrackType

#: One-sided 90% normal quantile: Pr(Z >= -1.2815515655) = 0.90.
Z_ONE_SIDED_90: float = float(stats.norm.ppf(0.90))
#: Two-sided 90% interval multiplier for display upper bound: Pr(|Z| <= 1.28155) = 0.80,
#: or we report symmetric [theta - 1.2816*sd, theta + 1.2816*sd] where lower90 is exact 10th pct.


@dataclass
class MFRMCalibrationModel:
    """Fitted MFRM parameters and specificity-calibrated per-venue thresholds."""

    schema_version: str = "qmar-mfrm-calibration/v2.0.0"
    reference_judge_model: str = "claude-sonnet-5-6"
    judge_leniency_gamma: dict[str, float] = field(default_factory=dict)
    persona_severity_rho: dict[str, float] = field(default_factory=dict)
    dimension_difficulty_delta: dict[str, dict[str, float]] = field(default_factory=dict)
    sigma_halo: float = 0.42
    sigma_resid: float = 0.55
    venues: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "reference_judge_model": self.reference_judge_model,
            "sigma_halo": round(float(self.sigma_halo), 4),
            "sigma_resid": round(float(self.sigma_resid), 4),
            "judge_leniency_gamma": {
                k: round(float(v), 4) for k, v in sorted(self.judge_leniency_gamma.items())
            },
            "persona_severity_rho": {
                k: round(float(v), 4) for k, v in sorted(self.persona_severity_rho.items())
            },
            "dimension_difficulty_delta": {
                trk: {d: round(float(val), 4) for d, val in sorted(dmap.items())}
                for trk, dmap in sorted(self.dimension_difficulty_delta.items())
            },
            "venues": dict(self.venues),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MFRMCalibrationModel:
        if not isinstance(data, dict):
            return cls()
        return cls(
            schema_version=str(data.get("schema_version") or "qmar-mfrm-calibration/v2.0.0"),
            reference_judge_model=str(data.get("reference_judge_model") or "claude-sonnet-5-6"),
            judge_leniency_gamma={
                str(k): float(v) for k, v in (data.get("judge_leniency_gamma") or {}).items()
            },
            persona_severity_rho={
                str(k): float(v) for k, v in (data.get("persona_severity_rho") or {}).items()
            },
            dimension_difficulty_delta={
                str(trk): {str(d): float(val) for d, val in (dmap or {}).items()}
                for trk, dmap in (data.get("dimension_difficulty_delta") or {}).items()
            },
            sigma_halo=float(data.get("sigma_halo", 0.42)),
            sigma_resid=float(data.get("sigma_resid", 0.55)),
            venues=dict(data.get("venues") or {}),
        )


def load_mfrm_calibration(path: str | Path | None) -> MFRMCalibrationModel:
    """Load `anchors_qmar_v2.yaml` if present; otherwise return uncalibrated default model."""
    if path is None:
        return MFRMCalibrationModel()
    p = Path(path)
    if not p.is_file():
        return MFRMCalibrationModel()
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return MFRMCalibrationModel.from_dict(raw)
    except Exception:  # noqa: BLE001
        return MFRMCalibrationModel()


def _roc_auc(positives: list[float], negatives: list[float]) -> float:
    """Exact Mann-Whitney U / ROC AUC separating positive vs. negative latent scores."""
    if not positives or not negatives:
        return 1.0
    wins = 0.0
    total = float(len(positives) * len(negatives))
    for p in positives:
        for n in negatives:
            if p > n + 1e-9:
                wins += 1.0
            elif abs(p - n) <= 1e-9:
                wins += 0.5
    return round(wins / total, 4)


def fit_mfrm_from_records(
    records: list[dict[str, Any]],
    *,
    reference_model: str = "claude-sonnet-5-6",
    fpr_cap: float = 0.05,
    ridge_lambda: float = 1e-3,
) -> MFRMCalibrationModel:
    """Fit MFRM parameters and specificity-first venue cutoffs from anchor review records.

    Each item in `records` represents one anchor paper review report dict with keys:
      - `anchor_id`, `venue`, `track`, `stratum` ('positive' | 'neg_na' | 'neg_nb' | 'neg_nc')
      - `draws`: list of RefereeDraw dicts (`persona_id`, `judge_model`, `dimension_scores`)
      - `veto`: VetoAssessment dict (`cleared`: bool)
      - `forensics`: ForensicReport dict (`status`: str)
    """
    if not records:
        return MFRMCalibrationModel(reference_judge_model=reference_model)

    # Collect all observations (paper_idx, persona_id, model_id, track, dim_id, score)
    obs: list[tuple[int, str, str, str, str, float]] = []
    paper_ids: list[str] = []
    for p_idx, rec in enumerate(records):
        aid = str(rec.get("anchor_id") or f"paper_{p_idx}")
        paper_ids.append(aid)
        trk = str(rec.get("track") or "empirical")
        for dr in rec.get("draws") or []:
            pid = str(dr.get("persona_id") or "referee_1")
            mid = str(dr.get("judge_model") or reference_model)
            for dim_id, sc in (dr.get("dimension_scores") or {}).items():
                obs.append((p_idx, pid, mid, trk, str(dim_id), float(sc)))

    if not obs:
        return MFRMCalibrationModel(reference_judge_model=reference_model)

    n_papers = len(records)
    personas = sorted({o[1] for o in obs})
    models = sorted({o[2] for o in obs})
    track_dims: dict[str, list[str]] = defaultdict(list)
    for _, _, _, trk, dim_id, _ in obs:
        if dim_id not in track_dims[trk]:
            track_dims[trk].append(dim_id)
    for trk in track_dims:
        track_dims[trk].sort()

    # Build linear design matrix for y = theta_i - gamma_m - rho_r - delta_{trk, d} + err
    # Constraints:
    #   gamma_{reference_model} = 0
    #   sum_r rho_r = 0  (implemented via soft/exact centering post-solve + ridge)
    #   sum_{d in trk} delta_{trk, d} = 0
    persona_idx = {p: i for i, p in enumerate(personas)}
    non_ref_models = [m for m in models if m != reference_model]
    model_idx = {m: i for i, m in enumerate(non_ref_models)}
    td_pairs = [(trk, d) for trk, dlist in sorted(track_dims.items()) for d in dlist]
    td_idx = {pair: i for i, pair in enumerate(td_pairs)}

    col_theta = 0
    col_gamma = col_theta + n_papers
    col_rho = col_gamma + len(non_ref_models)
    col_delta = col_rho + len(personas)
    n_cols = col_delta + len(td_pairs)

    n_obs = len(obs)
    # Augment rows with sum-to-zero constraint rows (heavy weight)
    constraint_rows: list[tuple[list[tuple[int, float]], float]] = []
    w_c = 100.0
    if personas:
        constraint_rows.append(([(col_rho + i, w_c) for i in range(len(personas))], 0.0))
    for trk, dlist in sorted(track_dims.items()):
        constraint_rows.append(([(col_delta + td_idx[(trk, d)], w_c) for d in dlist], 0.0))

    X = np.zeros((n_obs + len(constraint_rows), n_cols), dtype=float)
    y = np.zeros(n_obs + len(constraint_rows), dtype=float)

    for row_i, (p_idx, pid, mid, trk, dim_id, sc) in enumerate(obs):
        X[row_i, col_theta + p_idx] = 1.0
        if mid in model_idx:
            X[row_i, col_gamma + model_idx[mid]] = -1.0
        X[row_i, col_rho + persona_idx[pid]] = -1.0
        X[row_i, col_delta + td_idx[(trk, dim_id)]] = -1.0
        y[row_i] = sc

    for c_i, (entries, rhs) in enumerate(constraint_rows):
        for col_j, coef in entries:
            X[n_obs + c_i, col_j] = coef
        y[n_obs + c_i] = rhs

    # Ridge-stabilized normal equations (only penalize facet shifts slightly, not theta mean)
    XtX = X.T @ X
    reg = np.zeros(n_cols, dtype=float)
    reg[col_gamma:] = ridge_lambda
    reg[:col_gamma] = 1e-6
    XtX += np.diag(reg)
    Xty = X.T @ y
    beta = np.linalg.solve(XtX, Xty)

    theta_hats = beta[col_theta : col_theta + n_papers].copy()
    gamma_map: dict[str, float] = {reference_model: 0.0}
    for m, idx in model_idx.items():
        gamma_map[m] = float(beta[col_gamma + idx])

    rho_raw = {p: float(beta[col_rho + idx]) for p, idx in persona_idx.items()}
    rho_mean = float(np.mean(list(rho_raw.values()))) if rho_raw else 0.0
    rho_map = {p: val - rho_mean for p, val in rho_raw.items()}
    theta_hats -= rho_mean

    delta_map: dict[str, dict[str, float]] = {}
    for trk, dlist in sorted(track_dims.items()):
        raw_d = {d: float(beta[col_delta + td_idx[(trk, d)]]) for d in dlist}
        d_mean = float(np.mean(list(raw_d.values()))) if raw_d else 0.0
        delta_map[trk] = {d: val - d_mean for d, val in raw_d.items()}
        # Shift theta_hats of papers in this track by -d_mean to preserve exact predictions
        for p_idx, rec in enumerate(records):
            if str(rec.get("track") or "empirical") == trk:
                theta_hats[p_idx] -= d_mean

    # For Gate-1 HARD_FAIL papers that short-circuited before LLM referee draws (`draws == []`),
    # assign their deterministic forensic-capped score (`<= 3.0`) rather than unregularized 0.0.
    for p_idx, rec in enumerate(records):
        if not (rec.get("draws") or []):
            fallback_sc = rec.get("overall_weighted_score")
            if fallback_sc is None:
                fallback_sc = (rec.get("scores") or {}).get("overall", 2.5)
            theta_hats[p_idx] = float(fallback_sc)

    # Estimate item residual variance sigma_resid^2 and draw-level halo variance sigma_halo^2
    draw_means_by_paper: dict[int, list[float]] = defaultdict(list)
    item_sq_errors: list[float] = []
    item_dof = 0

    for p_idx, rec in enumerate(records):
        trk = str(rec.get("track") or "empirical")
        d_trk = delta_map.get(trk, {})
        for dr in rec.get("draws") or []:
            pid = str(dr.get("persona_id") or "referee_1")
            mid = str(dr.get("judge_model") or reference_model)
            adj_scores: list[float] = []
            for dim_id, sc in (dr.get("dimension_scores") or {}).items():
                adj = (
                    float(sc)
                    + gamma_map.get(mid, 0.0)
                    + rho_map.get(pid, 0.0)
                    + d_trk.get(str(dim_id), 0.0)
                )
                adj_scores.append(adj)
            if adj_scores:
                d_mean = float(np.mean(adj_scores))
                draw_means_by_paper[p_idx].append(d_mean)
                if len(adj_scores) > 1:
                    for a in adj_scores:
                        item_sq_errors.append((a - d_mean) ** 2)
                    item_dof += len(adj_scores) - 1

    sigma_resid = math.sqrt(sum(item_sq_errors) / max(1, item_dof)) if item_sq_errors else 0.50
    sigma_resid = max(0.15, min(2.0, sigma_resid))

    within_paper_draw_vars: list[float] = []
    mean_D = 8.0
    for p_idx, dmeans in draw_means_by_paper.items():
        if len(dmeans) >= 2:
            within_paper_draw_vars.append(float(np.var(dmeans, ddof=1)))
    raw_between_draw_var = (
        float(np.mean(within_paper_draw_vars)) if within_paper_draw_vars else 0.20
    )
    halo_var = max(0.0225, raw_between_draw_var - (sigma_resid**2) / mean_D)
    sigma_halo = max(0.15, min(1.50, math.sqrt(halo_var)))

    # Compute per-venue specificity-first cutoffs tau_v
    by_venue: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    by_track_neg_unvetoed: dict[str, list[float]] = defaultdict(list)
    by_track_neg_all: dict[str, list[float]] = defaultdict(list)

    for p_idx, rec in enumerate(records):
        v = str(rec.get("venue") or "").upper()
        trk = str(rec.get("track") or "empirical")
        stratum = str(rec.get("stratum") or "positive").lower()
        by_venue[v].append((p_idx, rec))
        if stratum != "positive":
            th = float(theta_hats[p_idx])
            by_track_neg_all[trk].append(th)
            f_ok = (rec.get("forensics") or {}).get("status") != "HARD_FAIL"
            v_ok = bool((rec.get("veto") or {}).get("cleared", False))
            if f_ok and v_ok:
                by_track_neg_unvetoed[trk].append(th)

    venues_summary: dict[str, dict[str, Any]] = {}
    for venue, items in sorted(by_venue.items()):
        trk = str(items[0][1].get("track") or "empirical")
        pos_thetas: list[float] = []
        neg_thetas: list[float] = []
        neg_unvetoed_thetas: list[float] = []
        neg_by_stratum: dict[str, list[float]] = defaultdict(list)

        for p_idx, rec in items:
            th = float(theta_hats[p_idx])
            stratum = str(rec.get("stratum") or "positive").lower()
            if stratum == "positive":
                pos_thetas.append(th)
            else:
                neg_thetas.append(th)
                neg_by_stratum[stratum].append(th)
                f_ok = (rec.get("forensics") or {}).get("status") != "HARD_FAIL"
                v_ok = bool((rec.get("veto") or {}).get("cleared", False))
                if f_ok and v_ok:
                    neg_unvetoed_thetas.append(th)

        p25_pos = float(np.percentile(pos_thetas, 25)) if pos_thetas else 6.0
        p50_pos = float(np.percentile(pos_thetas, 50)) if pos_thetas else 6.5

        # Pool venue + same-track unvetoed hard negatives for stable (1 - fpr_cap) quantile
        unvetoed_pool = list(neg_unvetoed_thetas) + list(by_track_neg_unvetoed.get(trk, []))
        if unvetoed_pool:
            tau_neg_95 = float(np.percentile(unvetoed_pool, 100.0 * (1.0 - fpr_cap)))
        elif neg_thetas:
            # Every single hard negative was already caught by Gate 1 / Gate 4!
            # Use max(neg_thetas) only if reasonable, or 95th pct of raw neg_thetas capped at P75(pos)
            p75_pos = float(np.percentile(pos_thetas, 75)) if pos_thetas else 7.2
            tau_neg_95 = min(p75_pos, float(np.percentile(neg_thetas, 100.0 * (1.0 - fpr_cap))))
        else:
            tau_neg_95 = p50_pos

        tau_v = max(p50_pos, tau_neg_95)

        # Evaluate actual Five-Gate false-accept rate on venue hard negatives at tau_v
        n_neg = len(neg_thetas)
        n_neg_false_accepts = 0
        for p_idx, rec in items:
            stratum = str(rec.get("stratum") or "positive").lower()
            if stratum == "positive":
                continue
            f_ok = (rec.get("forensics") or {}).get("status") != "HARD_FAIL"
            v_ok = bool((rec.get("veto") or {}).get("cleared", False))
            k_draws = max(1, len(rec.get("draws") or []))
            se_i = math.sqrt((sigma_halo**2) / k_draws + (sigma_resid**2) / (k_draws * 8.0))
            lower90_i = float(theta_hats[p_idx]) - Z_ONE_SIDED_90 * se_i
            if f_ok and v_ok and lower90_i >= tau_v:
                n_neg_false_accepts += 1

        n_pos_pass_theta = sum(1 for th in pos_thetas if th >= p50_pos - 1e-9)
        fpr_actual = (n_neg_false_accepts / n_neg) if n_neg > 0 else 0.0
        auc = _roc_auc(pos_thetas, neg_thetas)

        venues_summary[venue] = {
            "calibrated": bool(len(pos_thetas) >= 5 and len(neg_thetas) >= 3),
            "track": trk,
            "n_positive": len(pos_thetas),
            "n_negative": n_neg,
            "n_negative_by_stratum": {k: len(v) for k, v in sorted(neg_by_stratum.items())},
            "positive_p25": round(p25_pos, 3),
            "positive_p50": round(p50_pos, 3),
            "negative_median": round(float(np.median(neg_thetas)), 3) if neg_thetas else None,
            "negative_p95_unvetoed": round(tau_neg_95, 3),
            "tau_cutoff": round(tau_v, 3),
            "roc_auc_theta": auc,
            "hard_negative_false_accept_rate": round(fpr_actual, 4),
            "positive_median_recall_at_p50": round(n_pos_pass_theta / max(1, len(pos_thetas)), 4),
            "positive_thetas": [round(x, 3) for x in sorted(pos_thetas)],
            "negative_thetas": [round(x, 3) for x in sorted(neg_thetas)],
            "pipeline": f"all-referees:claude-cli/{reference_model}",
        }

    return MFRMCalibrationModel(
        reference_judge_model=reference_model,
        judge_leniency_gamma=gamma_map,
        persona_severity_rho=rho_map,
        dimension_difficulty_delta=delta_map,
        sigma_halo=sigma_halo,
        sigma_resid=sigma_resid,
        venues=venues_summary,
    )


def compute_submission_posterior(
    *,
    venue: str,
    track: TrackType,
    draws: list[RefereeDraw],
    capped_dim_medians: dict[str, float],
    calibration: MFRMCalibrationModel,
) -> MFRMPosterior:
    """Compute MFRM facet-adjusted latent quality posterior and credible lower bound."""
    v_key = (venue or "").upper()
    v_block = calibration.venues.get(v_key) or {}
    is_cal = bool(v_block.get("calibrated", False)) and v_block.get("tau_cutoff") is not None
    tau_v = float(v_block["tau_cutoff"]) if is_cal else None

    delta_trk = calibration.dimension_difficulty_delta.get(track) or {}
    gamma_map = calibration.judge_leniency_gamma
    rho_map = calibration.persona_severity_rho

    if not draws:
        return MFRMPosterior(
            theta_mean=0.0,
            theta_sd=1.0,
            theta_lower90=0.0,
            theta_upper90=0.0,
            venue_cutoff_tau=tau_v,
            venue_calibrated=is_cal,
            prob_above_tau=0.0 if tau_v is not None else None,
            clears_cutoff=False,
            n_draws=0,
            n_dimensions=len(capped_dim_medians),
            sigma_halo=calibration.sigma_halo,
            sigma_resid=calibration.sigma_resid,
            calibration_source=(
                f"MFRM two-sided calibration ({v_key}, tau={tau_v:.3f})"
                if is_cal and tau_v is not None
                else f"uncalibrated advisory ({v_key})"
            ),
        )

    draw_estimates: list[float] = []
    n_dims = max(1, len(capped_dim_medians))
    for dr in draws:
        g_m = float(gamma_map.get(dr.judge_model, 0.0))
        r_p = float(rho_map.get(dr.persona_id, 0.0))
        adj_vals: list[float] = []
        for dim_id, raw_val in dr.dimension_scores.items():
            # Respect deterministic forensic caps per dimension
            cap_med = capped_dim_medians.get(dim_id)
            effective_val = float(raw_val)
            if cap_med is not None and effective_val > cap_med + 2.0:
                effective_val = min(effective_val, cap_med + 0.5)
            d_shift = float(delta_trk.get(dim_id, 0.0))
            adj_vals.append(effective_val + g_m + r_p + d_shift)
        if adj_vals:
            draw_estimates.append(float(np.mean(adj_vals)))

    k = len(draw_estimates)
    theta_mean = float(np.mean(draw_estimates)) if draw_estimates else 5.0
    # Combine calibrated halo variance with observed empirical draw spread when k >= 2
    prior_draw_var = (calibration.sigma_halo**2) + (calibration.sigma_resid**2) / n_dims
    if k >= 2:
        obs_draw_var = float(np.var(draw_estimates, ddof=1))
        # Empirical-Bayes blend (weight 3 pseudo-df on calibrated variance + (k-1) observed df)
        blended_draw_var = (3.0 * prior_draw_var + (k - 1) * obs_draw_var) / (3.0 + (k - 1))
    else:
        blended_draw_var = prior_draw_var

    theta_sd = max(0.08, math.sqrt(blended_draw_var / max(1, k)))
    lower90 = max(1.0, theta_mean - Z_ONE_SIDED_90 * theta_sd)
    upper90 = min(10.0, theta_mean + Z_ONE_SIDED_90 * theta_sd)

    if is_cal and tau_v is not None:
        z_stat = (theta_mean - tau_v) / theta_sd
        prob_above = float(stats.norm.cdf(z_stat))
        clears = bool(lower90 >= tau_v - 1e-9)
        src = (
            f"MFRM two-sided calibration ({v_key}: n_pos={v_block.get('n_positive')}, "
            f"n_neg={v_block.get('n_negative')}, tau={tau_v:.3f}, "
            f"FPR={v_block.get('hard_negative_false_accept_rate', 0.0):.3f})"
        )
    else:
        prob_above = None
        clears = False
        src = f"uncalibrated advisory ({v_key}; no two-sided MFRM anchor block yet)"

    return MFRMPosterior(
        theta_mean=theta_mean,
        theta_sd=theta_sd,
        theta_lower90=lower90,
        theta_upper90=upper90,
        venue_cutoff_tau=tau_v,
        venue_calibrated=is_cal,
        prob_above_tau=prob_above,
        clears_cutoff=clears,
        n_draws=k,
        n_dimensions=n_dims,
        sigma_halo=calibration.sigma_halo,
        sigma_resid=calibration.sigma_resid,
        calibration_source=src,
    )


def needs_adaptive_escalation(
    posterior: MFRMPosterior,
    *,
    veto_cleared: bool,
    max_samples: int = 5,
) -> bool:
    """True when `k=3` cleared editorial vetoes and theta_mean >= tau_v, but lower90 < tau_v."""
    if not veto_cleared or not posterior.venue_calibrated or posterior.venue_cutoff_tau is None:
        return False
    if posterior.n_draws >= max_samples:
        return False
    tau = posterior.venue_cutoff_tau
    # Borderline band: point estimate is near/above tau, but 90% credible lower bound has not cleared
    return (posterior.theta_mean >= tau - 0.15) and (posterior.theta_lower90 < tau)
