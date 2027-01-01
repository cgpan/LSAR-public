"""Unified CLI Router for QMAR v2.0.0 (`python -m qmar` / `qmar`).

Subcommands:
  - `qmar review <pdf> --venue <VENUE|auto> [--track ...] [--samples 3] [--json]`
  - `qmar batch-review <dir_or_manifest> --venue <VENUE> [--checkpoint ...] [--resume]`
  - `qmar forensics <pdf> [--bundle-dir ...] [--replication-dir ...] [--json]`
  - `qmar calibrate --records-dir <dir> [--manifest ...] [--fpr-cap 0.05] [--write]`
  - `qmar reanchor --venue <VENUE> --records-dir <dir> [--write]`
  - `qmar verify-gate --report <QMAR_Gate_Report.json>`
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from qmar import SYSTEM_FULL_NAME, SYSTEM_NAME, __version__
from qmar.calibration.mfrm import fit_mfrm_from_records, load_mfrm_calibration
from qmar.claude_cli_backend import ClaudeWorkflowCheckpoint
from qmar.env import get_qmar_root, load_qmar_config, sync_qmar_legacy_env
from qmar.forensics import run_forensic_pregate
from qmar.models import QMARGateReport
from qmar.pipeline import IncompleteRefereeAnswerError, QMARPipeline


def _score_text(rep: QMARGateReport) -> str:
    """The overall score for a status line; `none` if no referee read the manuscript."""
    return f"{rep.overall_weighted_score:.2f}" if rep.draws else "none"


def _cmd_review(args: argparse.Namespace) -> int:
    pdf_path = Path(args.pdf_path)
    if not pdf_path.is_file():
        print(f"Error: PDF not found: {pdf_path}", file=sys.stderr)
        return 1
    pipeline = QMARPipeline(config_path=args.config)
    try:
        _, gate_rep = pipeline.run(
            pdf_path,
            venue=args.venue,
            track=args.track if args.track != "auto" else None,
            output_dir=args.output_dir,
            n_samples=args.samples,
            adaptive_max_samples=args.adaptive_max_samples,
            panel_mode=args.panel,
            bundle_dir=args.bundle_dir,
            replication_dir=args.replication_dir,
        )
    except IncompleteRefereeAnswerError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    payload = gate_rep.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(
            f"[{SYSTEM_NAME} v{__version__}] {pdf_path.name} -> venue={gate_rep.venue} "
            f"track={gate_rep.track} passed={gate_rep.passed} status={gate_rep.gate_status} "
            f"verdict={gate_rep.editorial_recommendation} score={_score_text(gate_rep)} "
            f"theta_lower90={gate_rep.mfrm.theta_lower90:.3f} (tau={gate_rep.mfrm.venue_cutoff_tau}) "
            f"billed=${gate_rep.billing_summary.get('billed_cost_usd', 0.0):.4f}"
        )
    if args.strict_gate and not gate_rep.passed:
        return 2
    return 0


def _cmd_forensics(args: argparse.Namespace) -> int:
    target = Path(args.target_path)
    if not target.is_file():
        print(f"Error: file not found: {target}", file=sys.stderr)
        return 1
    cfg = load_qmar_config(args.config)
    report, blinded = run_forensic_pregate(
        target,
        config=cfg,
        bundle_dir=args.bundle_dir,
        replication_dir=args.replication_dir,
    )
    if args.out_blinded:
        Path(args.out_blinded).write_text(blinded.blinded_markdown, encoding="utf-8")
    out = {
        "paper": blinded.to_metadata_dict(),
        "forensics": report.to_dict(),
    }
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(
            f"[{SYSTEM_NAME} Forensics] {target.name}: status={report.status} "
            f"words={blinded.word_count} refs={len(blinded.references_raw)} "
            f"findings={len(report.findings)}"
        )
        print(f"  Checked: {report.coverage_line()}")
        for f in report.findings:
            print(f"  [{f.severity}] {f.code}: {f.message}")
    return 2 if report.status == "HARD_FAIL" else 0


def _cmd_batch_review(args: argparse.Namespace) -> int:
    inp = Path(args.input)
    pipeline = QMARPipeline(config_path=args.config)
    items: list[dict[str, str]] = []
    if inp.is_dir():
        for p in sorted(inp.glob("*.pdf")):
            items.append(
                {
                    "anchor_id": p.stem,
                    "pdf_path": str(p),
                    "venue": args.venue,
                    "stratum": "positive",
                    "track": args.track,
                }
            )
    elif inp.suffix.lower() in {".yaml", ".yml"}:
        manifest = yaml.safe_load(inp.read_text(encoding="utf-8")) or {}
        for row in manifest.get("anchors") or []:
            items.append(dict(row))
    elif inp.suffix.lower() == ".csv":
        with open(inp, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                items.append(
                    {
                        "anchor_id": row.get("anchor_id") or Path(row["pdf_path"]).stem,
                        "pdf_path": row["pdf_path"],
                        "venue": row.get("venue") or args.venue,
                        "stratum": row.get("stratum") or "positive",
                        "track": row.get("track") or args.track,
                    }
                )
    else:
        print(f"Error: unsupported batch input {inp}", file=sys.stderr)
        return 1

    base_out = (
        Path(args.output_dir) if args.output_dir else (pipeline.root / "outputs" / "qmar_batch")
    )
    base_out.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (base_out / "batch_checkpoint.json")
    ckpt = ClaudeWorkflowCheckpoint(ckpt_path)

    n_ok = 0
    for idx, row in enumerate(items, start=1):
        aid = str(row["anchor_id"])
        if args.resume and ckpt.is_completed(aid):
            print(f"[{idx}/{len(items)}] SKIP (checkpointed): {aid}", flush=True)
            n_ok += 1
            continue
        raw_p = Path(row["pdf_path"])
        p_path = raw_p if raw_p.is_absolute() else (pipeline.root / raw_p)
        if not p_path.is_file():
            print(f"[{idx}/{len(items)}] MISSING: {p_path}", file=sys.stderr, flush=True)
            continue
        item_out = base_out / aid
        try:
            _, rep = pipeline.run(
                p_path,
                venue=row.get("venue") or args.venue,
                track=row.get("track") if row.get("track") not in {None, "", "auto"} else None,
                output_dir=item_out,
                n_samples=args.samples,
                adaptive_max_samples=args.samples,  # fixed k for anchor calibration uniformity
            )
        except IncompleteRefereeAnswerError as exc:
            # Not checkpointed, so `--resume` reviews this paper again.
            print(f"[{idx}/{len(items)}] NO RESULT: {aid}: {exc}", file=sys.stderr, flush=True)
            continue
        rec = rep.to_dict()
        rec["anchor_id"] = aid
        rec["stratum"] = row.get("stratum", "positive")
        (item_out / "anchor_record.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        ckpt.record_completed(
            aid,
            {
                "venue": rep.venue,
                "stratum": row.get("stratum", "positive"),
                "passed": rep.passed,
                "overall_score": rep.overall_weighted_score,
                "verdict": rep.editorial_recommendation,
            },
        )
        n_ok += 1
        print(
            f"[{idx}/{len(items)}] {aid} ({rep.venue}, {row.get('stratum')}): "
            f"status={rep.gate_status} verdict={rep.editorial_recommendation} "
            f"score={_score_text(rep)} calls={rep.billing_summary.get('n_calls', 0)}",
            flush=True,
        )

    print(f"Batch complete: {n_ok}/{len(items)} processed.", flush=True)
    return 0


def _collect_anchor_records(
    records_dir: Path, venue_filter: str | None = None
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for p in sorted(records_dir.rglob("anchor_record.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if venue_filter and str(data.get("venue") or "").upper() != venue_filter.upper():
            continue
        records.append(data)
    return records


def sync_qmar_v2_venue_criteria(
    root: Path,
    model_dict: dict[str, Any],
) -> list[str]:
    """Mirror calibrated two-sided MFRM blocks into `venue_criteria/*_2026.yaml` (`qmar_v2` block)."""
    cfg = load_qmar_config(root / "qmar_config.yaml", load_env_file=False)
    synced: list[str] = []
    venues_cal = model_dict.get("venues") or {}
    for entry in cfg.get("venues") or []:
        v_name = str(entry.get("name") or "").upper()
        c_rel = entry.get("criteria_file")
        if not v_name or not c_rel or v_name not in venues_cal:
            continue
        v_cal = venues_cal[v_name]
        if not v_cal.get("calibrated"):
            continue
        c_path = root / str(c_rel)
        if not c_path.is_file():
            continue
        c_data = yaml.safe_load(c_path.read_text(encoding="utf-8")) or {}
        qblock = dict(c_data.get("qmar_v2") or {})
        qblock["qmar_calibrated"] = True
        qblock["tau_cutoff"] = v_cal["tau_cutoff"]
        qblock["positive_p50"] = v_cal["positive_p50"]
        qblock["n_positive"] = v_cal["n_positive"]
        qblock["n_negative"] = v_cal["n_negative"]
        qblock["hard_negative_false_accept_rate"] = v_cal["hard_negative_false_accept_rate"]
        qblock["roc_auc_theta"] = v_cal["roc_auc_theta"]
        qblock["canonical_source"] = f"calibration/anchors_qmar_v2.yaml -> venues.{v_name}"
        c_data["qmar_v2"] = qblock
        c_path.write_text(
            yaml.safe_dump(c_data, sort_keys=False, allow_unicode=False, width=100),
            encoding="utf-8",
        )
        synced.append(v_name)
    return synced


def _cmd_calibrate(args: argparse.Namespace) -> int:
    root = get_qmar_root()
    records = _collect_anchor_records(Path(args.records_dir))
    if not records:
        print(f"Error: no anchor_record.json files found under {args.records_dir}", file=sys.stderr)
        return 1
    fitted = fit_mfrm_from_records(records, fpr_cap=args.fpr_cap)
    payload = fitted.to_dict()
    print(json.dumps(payload, indent=2))
    if args.write:
        out_path = Path(args.out) if args.out else (root / "calibration" / "anchors_qmar_v2.yaml")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=False, width=100),
            encoding="utf-8",
        )
        synced = sync_qmar_v2_venue_criteria(root, payload)
        print(f"Wrote MFRM calibration to {out_path} (synced venues: {synced})")
    return 0


def _cmd_reanchor(args: argparse.Namespace) -> int:
    root = get_qmar_root()
    out_path = root / "calibration" / "anchors_qmar_v2.yaml"
    existing = load_mfrm_calibration(out_path).to_dict()
    new_records = _collect_anchor_records(Path(args.records_dir), venue_filter=args.venue)
    if not new_records:
        print(f"Error: no anchor records for {args.venue} in {args.records_dir}", file=sys.stderr)
        return 1
    fitted_sub = fit_mfrm_from_records(new_records, fpr_cap=args.fpr_cap).to_dict()
    v_key = args.venue.upper()
    v_new = (fitted_sub.get("venues") or {}).get(v_key)
    if not v_new:
        print(f"Error: MFRM fit produced no block for {v_key}", file=sys.stderr)
        return 1
    print(f"Re-anchor proposal for {v_key}:\n{json.dumps(v_new, indent=2)}")
    if args.write:
        existing.setdefault("venues", {})[v_key] = v_new
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            yaml.safe_dump(existing, sort_keys=False, allow_unicode=False, width=100),
            encoding="utf-8",
        )
        sync_qmar_v2_venue_criteria(root, existing)
        print(f"Updated venues.{v_key} in {out_path}")
    return 0


def _cmd_verify_gate(args: argparse.Namespace) -> int:
    rep_path = Path(args.report)
    if not rep_path.is_file():
        print(f"Error: report not found: {rep_path}", file=sys.stderr)
        return 1
    data = json.loads(rep_path.read_text(encoding="utf-8"))
    errors: list[str] = []

    if data.get("schema_version") != "qmar-gate-report/v2.0.0":
        errors.append(f"Unexpected schema_version: {data.get('schema_version')!r}")
    forensics = data.get("forensics") or {}
    veto = data.get("veto") or {}
    mfrm = data.get("mfrm") or {}
    billing = data.get("billing") or {}
    passed = bool(data.get("passed"))

    if passed:
        if forensics.get("status") == "HARD_FAIL":
            errors.append("Gate claims passed=True despite forensics.status == HARD_FAIL")
        if not veto.get("cleared"):
            errors.append("Gate claims passed=True despite veto.cleared == False")
        if forensics.get("not_checked_codes") and forensics.get("status") == "CLEAN":
            errors.append("Forensics claims CLEAN although some checks could not run")
        if not mfrm.get("venue_calibrated") or not mfrm.get("clears_cutoff"):
            errors.append("Gate claims passed=True without clearing calibrated MFRM cutoff")
    for call in billing.get("calls") or []:
        if (
            call.get("billing_mode") == "subscription_included"
            and float(call.get("billed_cost_usd", 0.0)) != 0.0
        ):
            errors.append("Subscription CLI call recorded non-zero billed_cost_usd")

    res = {"valid": not errors, "report": str(rep_path), "passed": passed, "errors": errors}
    print(json.dumps(res, indent=2))
    return 0 if not errors else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qmar",
        description=f"{SYSTEM_NAME} v{__version__} - {SYSTEM_FULL_NAME}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rev = sub.add_parser("review", help="Run Five-Gate QMAR assessment on a manuscript PDF")
    p_rev.add_argument("pdf_path", help="Path to manuscript PDF")
    p_rev.add_argument("--venue", default="auto", help="Target venue key or 'auto'")
    p_rev.add_argument(
        "--track",
        default="auto",
        choices=["auto", "empirical", "methodology", "meta_analysis"],
    )
    p_rev.add_argument("--config", default=None, help="Optional path to qmar_config.yaml")
    p_rev.add_argument("--output-dir", default=None, help="Output directory")
    p_rev.add_argument(
        "--samples", type=int, default=None, help="Initial referee draws (default 3)"
    )
    p_rev.add_argument(
        "--adaptive-max-samples",
        type=int,
        default=None,
        help="Max adaptive draws on borderline credible intervals (default 5)",
    )
    p_rev.add_argument(
        "--panel",
        default=None,
        choices=["claude_cli", "cross-family"],
        help="Judge panel mode (default: $0.00 subscription claude_cli)",
    )
    p_rev.add_argument(
        "--bundle-dir", default=None, help="Optional run bundle dir for extra forensic checks"
    )
    p_rev.add_argument(
        "--replication-dir", default=None, help="Optional replication_package directory"
    )
    p_rev.add_argument(
        "--strict-gate", action="store_true", help="Exit code 2 when gate does not pass"
    )
    p_rev.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    p_rev.set_defaults(func=_cmd_review)

    p_for = sub.add_parser("forensics", help="Run deterministic $0.00 forensic pre-gate & blinding")
    p_for.add_argument("target_path", help="Path to PDF or Markdown manuscript")
    p_for.add_argument("--config", default=None)
    p_for.add_argument("--bundle-dir", default=None)
    p_for.add_argument("--replication-dir", default=None)
    p_for.add_argument(
        "--out-blinded", default=None, help="Optional output path for blinded Markdown"
    )
    p_for.add_argument("--json", action="store_true")
    p_for.set_defaults(func=_cmd_forensics)

    p_bat = sub.add_parser("batch-review", help="Run sequential resumable batch reviews")
    p_bat.add_argument("input", help="Directory of PDFs, YAML anchor manifest, or CSV")
    p_bat.add_argument("--venue", default="auto")
    p_bat.add_argument("--track", default="auto")
    p_bat.add_argument("--config", default=None)
    p_bat.add_argument("--output-dir", default=None)
    p_bat.add_argument("--samples", type=int, default=3)
    p_bat.add_argument("--checkpoint", default=None)
    p_bat.add_argument("--resume", action="store_true")
    p_bat.set_defaults(func=_cmd_batch_review)

    p_cal = sub.add_parser("calibrate", help="Fit two-sided MFRM parameters & specificity cutoffs")
    p_cal.add_argument(
        "--records-dir", required=True, help="Directory containing anchor_record.json files"
    )
    p_cal.add_argument("--fpr-cap", type=float, default=0.05)
    p_cal.add_argument("--out", default=None)
    p_cal.add_argument("--write", action="store_true")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_rea = sub.add_parser(
        "reanchor", help="Surgically re-anchor a single venue in anchors_qmar_v2.yaml"
    )
    p_rea.add_argument("--venue", required=True)
    p_rea.add_argument("--records-dir", required=True)
    p_rea.add_argument("--fpr-cap", type=float, default=0.05)
    p_rea.add_argument("--write", action="store_true")
    p_rea.set_defaults(func=_cmd_reanchor)

    p_ver = sub.add_parser("verify-gate", help="Verify integrity of a QMAR_Gate_Report.json")
    p_ver.add_argument("--report", required=True)
    p_ver.set_defaults(func=_cmd_verify_gate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    sync_qmar_legacy_env()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))
