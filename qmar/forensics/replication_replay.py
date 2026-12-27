"""Optional `replication_package/` Replay Auditor (`replication_replay.py`).

When a submission is accompanied by a `replication_package/` directory, executes its
entrypoint in a temporary copy of the folder, with proxy variables pointing nowhere, and
verifies that reproduced numeric outputs reconcile with the submitted manuscript text.
This is NOT a security sandbox: the scripts run with your user rights. Replay only packages you trust.
Standalone PDFs without a replication package are NOT penalized unless required by venue.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from qmar.models import ForensicFinding

_CANDIDATE_ENTRYPOINTS: tuple[str, ...] = (
    "run_replication.py",
    "replicate.py",
    "run_all.py",
    "verify_reproduction.py",
)


def audit_replication_package(
    markdown_text: str,
    replication_dir: Path | None,
    *,
    timeout_sec: float = 120.0,
    rel_tol: float = 1e-3,
    execute_code: bool = True,
) -> tuple[list[ForensicFinding], dict[str, Any]]:
    """Inspect and optionally replay `replication_dir` against rendered manuscript numbers."""
    if replication_dir is None or not replication_dir.is_dir():
        return [], {"provided": False}

    findings: list[ForensicFinding] = []
    files = sorted(p.name for p in replication_dir.iterdir() if p.is_file())
    entry = next(
        (name for name in _CANDIDATE_ENTRYPOINTS if (replication_dir / name).is_file()), None
    )

    executed = False
    exit_code: int | None = None
    reconciled_numbers = 0
    mismatched_numbers: list[str] = []

    if execute_code and entry is not None:
        with tempfile.TemporaryDirectory(prefix="qmar_rep_sandbox_") as tmp_root:
            work_copy = Path(tmp_root) / "pkg"
            shutil.copytree(replication_dir, work_copy)
            iso_env = {
                "PATH": os.environ.get("PATH", ""),
                "HOME": tmp_root,
                "TMPDIR": tmp_root,
                "PYTHONDONTWRITEBYTECODE": "1",
                "HTTP_PROXY": "http://127.0.0.1:9",
                "HTTPS_PROXY": "http://127.0.0.1:9",
                "ALL_PROXY": "http://127.0.0.1:9",
            }
            try:
                proc = subprocess.run(
                    [sys.executable, entry],
                    cwd=str(work_copy),
                    env=iso_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    shell=False,
                )
                executed = True
                exit_code = proc.returncode
                if proc.returncode != 0:
                    findings.append(
                        ForensicFinding(
                            code="REPLICATION_EXECUTION_FAILED",
                            module="replication_replay",
                            severity="HARD_FAIL",
                            message=(
                                f"Submitted replication entrypoint `{entry}` exited with "
                                f"code {proc.returncode}."
                            ),
                            evidence=(proc.stderr or proc.stdout)[-240:].strip(),
                            capped_dimension="communication_clarity_and_reproducibility",
                            dimension_cap=3.0,
                        )
                    )
                else:
                    # Check any emitted summary_estimates.json / results.json
                    for out_json_name in (
                        "reproduced_results.json",
                        "summary_estimates.json",
                        "results.json",
                    ):
                        cand_json = work_copy / out_json_name
                        if not cand_json.is_file():
                            continue
                        try:
                            data = json.loads(cand_json.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            continue
                        if isinstance(data, dict):
                            for k, v in list(data.items())[:25]:
                                if isinstance(v, float) and abs(v) >= 0.01:
                                    s3 = f"{v:.3f}"
                                    s2 = f"{v:.2f}"
                                    if s3 in markdown_text or s2 in markdown_text:
                                        reconciled_numbers += 1
                                    elif "primary" in k.lower() or "pooled" in k.lower():
                                        mismatched_numbers.append(f"{k}={v:.4f}")
            except subprocess.TimeoutExpired:
                executed = True
                findings.append(
                    ForensicFinding(
                        code="REPLICATION_TIMEOUT",
                        module="replication_replay",
                        severity="MAJOR_WARNING",
                        message=f"Replication entrypoint `{entry}` exceeded {timeout_sec:.0f}s sandbox timeout.",
                        capped_dimension="communication_clarity_and_reproducibility",
                        dimension_cap=5.0,
                    )
                )

    if mismatched_numbers:
        findings.append(
            ForensicFinding(
                code="REPLICATION_ESTIMATE_DRIFT",
                module="replication_replay",
                severity="HARD_FAIL",
                message=(
                    f"Reproduced primary estimate(s) from `{entry}` did not match numbers "
                    f"printed in the PDF (tol={rel_tol})."
                ),
                evidence=", ".join(mismatched_numbers[:4]),
                capped_dimension="communication_clarity_and_reproducibility",
                dimension_cap=2.5,
            )
        )

    metrics = {
        "provided": True,
        "files_count": len(files),
        "entrypoint_found": entry,
        "executed": executed,
        "exit_code": exit_code,
        "reconciled_numbers": reconciled_numbers,
        "n_mismatched_primary": len(mismatched_numbers),
    }
    return findings, metrics
