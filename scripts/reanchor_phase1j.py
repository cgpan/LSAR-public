#!/usr/bin/env python
"""Phase 1j WP7: re-anchor AERA_OPEN on the all-Sonnet pipeline.

Owner decision 3 (2026-11-06): review AERA Open's 10 published anchors three
times each with every LSAR stage on claude-sonnet-5-5 (about US$7), and let the
resulting thresholds replace the mixed-pipeline ones (review and scoring on
Sonnet, stages 1-3 on deepseek-v4-flash; calibration/anchors_phase1c.yaml and
the AERA_OPEN block of calibration/anchors_edm.yaml).

Four steps, each its own flag. Only --run spends money.

    python scripts/reanchor_phase1j.py            # dry run: plan + estimate, no API call
    python scripts/reanchor_phase1j.py --run      # review until every anchor has 3 valid reviews
    python scripts/reanchor_phase1j.py --record   # aggregate from disk, write the record files
    python scripts/reanchor_phase1j.py --apply    # write the new thresholds where LSAR reads them

The protocol is the Phase 1c one (EDM-ARS scripts/lsar_recalibrate_phase1c.py),
so the old and new thresholds differ only in the pipeline: the median of three
reviews per anchor, P25 across the ten anchor medians with numpy's linear
interpolation, and a percentile bootstrap (4,000 draws, seed 42) for its 95%
interval.

A review counts only if all of these hold, checked from its own files:

* its ledger (token_usage.json) completed, and EVERY call in it was answered
  by anthropic/claude-sonnet-5-5 -- one call off the pin and the review is
  refused, never averaged in;
* the ledger has review and scoring calls;
* scores.json has an overall score and no default or missing dimension (until
  v2.1.1 the scorer filled in 5s when its call failed);
* review.json has at least one strength and one weakness (J1);
* the report's reviewer record says the configuration was on the pin.

The first three valid reviews of each anchor, in launch order, are used; a
later valid review is listed, never swapped in. Spend is the metered ledgers of
every review this script launched, valid or not, priced at list price.
--run stops launching before the projected total would pass --cap-usd
(default US$10.50, the ~US$7 estimate plus 50%: the owner's stop-and-ask line).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lsar.utils.llm_client import (  # noqa: E402
    CALIBRATION_PINNED_MODEL,
    CALIBRATION_PINNED_PROVIDER,
    PINNED_PIPELINE,
    ledger_off_pin_calls,
)

OUTPUTS = ROOT / "outputs"
MANIFEST = ROOT / "calibration" / "journal_anchor_manifest.csv"
PAPERS = ROOT / "docs" / "journal_papers"
CORPUS_FOLDER = "AERA_Open"
VENUE = "AERA_OPEN"
N_ANCHORS = 10
REVIEWS_PER_ANCHOR = 3
PREFIX = "p1j_reanchor_aera_open_"
RUN_LOG = OUTPUTS / "p1j_reanchor_run_log.jsonl"

RECORD_JSON = ROOT / "calibration" / "phase1j_aera_open_reanchor.json"
RECORD_MD = ROOT / "calibration" / "phase1j_aera_open_reanchor.md"
CALIBRATION_YAML = ROOT / "calibration" / "anchors_phase1j.yaml"
ANCHORS_EDM = ROOT / "calibration" / "anchors_edm.yaml"
PHASE1C_YAML = ROOT / "calibration" / "anchors_phase1c.yaml"

ESTIMATE_USD = 7.0
DEFAULT_CAP_USD = round(ESTIMATE_USD * 1.5, 2)
#: Per-review cost assumed before any ledger exists (conservative; the
#: mixed-pipeline anchor ledgers priced all-Sonnet come to ~US$0.18).
DEFAULT_REVIEW_USD = 0.40
#: Launches allowed per anchor before the script gives up on it.
MAX_LAUNCHES_PER_ANCHOR = 5

#: US$ per million tokens. Source: Anthropic's model table (claude-api skill,
#: cached 2026-10-06): Claude Sonnet 5.5 $2.00 input, $0.20 cache read,
#: $10.00 output. The same rates are in PHASE1J_STATE.md and EDM-ARS's
#: scripts/phase1i_lsar.py. A model not listed here is refused, not guessed.
PRICES = {
    "claude-sonnet-5-5": {"input": 2.00, "cached_input": 0.20, "output": 10.00},
}
PRICE_SOURCE = (
    "Anthropic model table (claude-api skill, cached 2026-10-06): "
    "claude-sonnet-5-5 $2.00 input / $0.20 cache read / $10.00 output per M tokens"
)

DIMENSIONS = [
    "Clarity of Communication",
    "Empirical Support / Results",
    "Ethics, Fairness & Equity",
    "Methodological Rigor",
    "Novelty",
    "Relevance",
    "Significance & Impact",
    "Theoretical/Conceptual Grounding",
]
#: Justifications the scorer writes when it did NOT score a dimension.
FALLBACK_JUSTIFICATIONS = ("Default score (scoring failed)", "Score not generated")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> dict:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def git(*args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return proc.stdout.strip()


def rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def slug(pdf_rel: str) -> str:
    stem = Path(pdf_rel).stem.lower()
    return "".join(ch if ch.isalnum() else "_" for ch in stem)[:40]


# ---------------------------------------------------------------------------
# Percentiles: the same definitions as the Phase 1c recalibration
# ---------------------------------------------------------------------------
def pct(values: list[float], q: float) -> float:
    """numpy-compatible linear-interpolation percentile (q in 0..100)."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    if len(ordered) == 1:
        return ordered[0]
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def bootstrap_ci(values: list[float], q: float, n: int = 4000, seed: int = 42) -> list[float]:
    """Percentile-bootstrap 95% interval of the q-th percentile."""
    rng = random.Random(seed)
    samples = []
    for _ in range(n):
        draw = [rng.choice(values) for _ in values]
        samples.append(pct(draw, q))
    return [round(pct(samples, 2.5), 3), round(pct(samples, 97.5), 3)]


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------
def price_call(call: dict) -> float:
    model = str(call.get("model") or "")
    rates = PRICES.get(model)
    if rates is None:
        raise ValueError(f"no list price for model {model!r}; refusing to guess")
    prompt = float(call.get("prompt_tokens") or 0)
    cached = float(call.get("cached_prompt_tokens") or 0)
    completion = float(call.get("completion_tokens") or 0)
    # Anthropic's input_tokens excludes cache reads; LSAR sets no cache
    # breakpoint, so cached is 0 here, and the max() keeps an
    # OpenAI-style row (prompt includes cached) from being double-counted.
    return (
        max(prompt - cached, 0.0) * rates["input"] / 1e6
        + cached * rates["cached_input"] / 1e6
        + completion * rates["output"] / 1e6
    )


def ledger_cost(ledger: dict) -> float:
    return sum(price_call(call) for call in ledger.get("calls") or [])


# ---------------------------------------------------------------------------
# Anchors and their reviews on disk
# ---------------------------------------------------------------------------
def anchor_rows() -> list[dict]:
    rows = [
        row
        for row in csv.DictReader(MANIFEST.open(encoding="utf-8"))
        if row["venue"] == CORPUS_FOLDER
    ]
    if len(rows) != N_ANCHORS:
        raise SystemExit(f"expected {N_ANCHORS} {CORPUS_FOLDER} anchors, manifest has {len(rows)}")
    for row in rows:
        pdf = PAPERS / row["pdf"]
        digest = sha256_file(pdf)
        if digest is None:
            raise SystemExit(f"anchor PDF missing: {pdf}")
        if row.get("sha256") and not digest.startswith(row["sha256"]):
            raise SystemExit(f"anchor PDF changed since the manifest: {pdf}")
        row["pdf_sha256"] = digest
    return rows


def review_dirs(row: dict) -> list[Path]:
    """This anchor's review directories, in launch order."""
    return sorted(p for p in OUTPUTS.glob(PREFIX + slug(row["pdf"]) + "_*") if p.is_dir())


def all_launched_dirs() -> list[Path]:
    return sorted(p for p in OUTPUTS.glob(PREFIX + "*") if p.is_dir())


def review_problems(run_dir: Path) -> list[str]:
    """Why a review cannot be an anchor score; empty when it can."""
    problems: list[str] = []
    ledger = read_json(run_dir / "token_usage.json")
    calls = ledger.get("calls") or []
    if not ledger:
        problems.append("no ledger")
    else:
        if ledger.get("completed") is not True:
            problems.append("ledger says the review did not complete")
        if not calls:
            problems.append("empty ledger")
        off = ledger_off_pin_calls(calls)
        if off:
            problems.append(
                "OFF-PIN LEDGER CALLS: "
                + ", ".join(sorted({f"{c.get('provider')}/{c.get('model')}" for c in off}))
            )
        stages = {c.get("stage") for c in calls}
        for stage in ("review", "scoring"):
            if stage not in stages:
                problems.append(f"no {stage} call in the ledger")

    scores = read_json(run_dir / "scores.json")
    if scores.get("overall_score") is None:
        problems.append("no overall score")
    dims = {d.get("name"): d for d in scores.get("dimensions") or [] if d.get("name")}
    missing = [name for name in DIMENSIONS if name not in dims]
    if scores and missing:
        problems.append("dimensions missing: " + ", ".join(missing))
    fallback = [
        name for name, d in dims.items()
        if str(d.get("justification") or "").strip() in FALLBACK_JUSTIFICATIONS
    ]
    if fallback:
        problems.append("scorer fell back to default scores: " + ", ".join(sorted(fallback)))

    review = read_json(run_dir / "review.json")
    if not (review.get("strengths") or []):
        problems.append("0 strengths (J1)")
    if not (review.get("weaknesses") or []):
        problems.append("0 weaknesses (J1)")
    for name, payload in (("scores", scores), ("review", review)):
        model = payload.get("answer_model")
        if model and model != CALIBRATION_PINNED_MODEL:
            problems.append(f"{name} answered by {model}")

    reviewer = (read_json(run_dir / "LSAR_Review_Report.json").get("reviewer") or {})
    if reviewer.get("pipeline_on_pin") is not True:
        problems.append("reviewer record does not show the pipeline on the pin")
    return problems


def review_summary(run_dir: Path) -> dict:
    """Everything the record keeps about one review."""
    ledger = read_json(run_dir / "token_usage.json")
    scores = read_json(run_dir / "scores.json")
    review = read_json(run_dir / "review.json")
    related = read_json(run_dir / "related_works.json")
    calls = ledger.get("calls") or []
    truncated = [c for c in calls if c.get("stop_reason") in ("max_tokens", "length")]
    by_stage: dict = {}
    for call in calls:
        bucket = by_stage.setdefault(call.get("stage") or "unlabelled", {
            "n_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0,
        })
        bucket["n_calls"] += 1
        bucket["prompt_tokens"] += int(call.get("prompt_tokens") or 0)
        bucket["completion_tokens"] += int(call.get("completion_tokens") or 0)
        bucket["cost_usd"] += price_call(call)
    for bucket in by_stage.values():
        bucket["cost_usd"] = round(bucket["cost_usd"], 6)
    papers = related.get("scored_papers") or []
    summaries = [str(p.get("summary") or "") for p in papers if p.get("summary")]
    return {
        "run_dir": rel(run_dir),
        "overall": scores.get("overall_score"),
        "dimensions": {
            d.get("name"): d.get("score") for d in scores.get("dimensions") or [] if d.get("name")
        },
        "recommendation": scores.get("recommendation"),
        "strengths": len(review.get("strengths") or []),
        "weaknesses": len(review.get("weaknesses") or []),
        "answer_model": scores.get("answer_model") or review.get("answer_model"),
        "ledger": {
            "path": rel(run_dir / "token_usage.json"),
            "sha256": sha256_file(run_dir / "token_usage.json"),
            "completed": ledger.get("completed"),
            "n_calls": len(calls),
            "prompt_tokens": sum(int(c.get("prompt_tokens") or 0) for c in calls),
            "completion_tokens": sum(int(c.get("completion_tokens") or 0) for c in calls),
            "cached_prompt_tokens": sum(int(c.get("cached_prompt_tokens") or 0) for c in calls),
            "truncated_calls": len(truncated),
            "by_stage": by_stage,
            "calls": [
                {key: call.get(key) for key in (
                    "provider", "model", "stage", "prompt_tokens",
                    "completion_tokens", "cached_prompt_tokens", "stop_reason")}
                for call in calls
            ],
        },
        "cost_usd": round(ledger_cost(ledger), 6) if ledger else 0.0,
        "related_work": {
            "n_papers": len(papers),
            "sources": dict(sorted(_count(p.get("paper", {}).get("source") for p in papers).items())),
            "summaries_ok": sum(1 for s in summaries if not s.startswith("[")),
            "summaries_unavailable": sum(1 for s in summaries if s.startswith("[Summary unavailable")),
            "summaries_no_abstract": sum(1 for s in summaries if s.startswith("[No abstract")),
        },
        "problems": review_problems(run_dir),
    }


def _count(items) -> dict:
    out: dict = {}
    for item in items:
        key = str(item or "unknown")
        out[key] = out.get(key, 0) + 1
    return out


def scan() -> dict:
    """Anchors, their reviews, and the spend of everything launched."""
    rows = anchor_rows()
    anchors = []
    for row in rows:
        dirs = review_dirs(row)
        reviews = [review_summary(d) for d in dirs]
        valid = [r for r in reviews if not r["problems"]]
        anchors.append({"row": row, "reviews": reviews, "valid": valid})
    launched = all_launched_dirs()
    ledgers = [read_json(d / "token_usage.json") for d in launched]
    costs = [ledger_cost(lg) for lg in ledgers if lg]
    return {
        "anchors": anchors,
        "launched": launched,
        "n_without_ledger": sum(1 for lg in ledgers if not lg),
        "spend_usd": sum(costs),
        "per_review_costs": [c for c, lg in zip(costs, [x for x in ledgers if x])
                             if lg.get("completed")],
    }


def estimate_review_usd(per_review_costs: list[float]) -> float:
    if not per_review_costs:
        return DEFAULT_REVIEW_USD
    return max(pct(per_review_costs, 75), statistics.median(per_review_costs) * 1.2)


# ---------------------------------------------------------------------------
# --run
# ---------------------------------------------------------------------------
def preflight() -> dict:
    """Refuse to spend unless the code is committed and every stage is pinned."""
    from lsar.utils.file_io import load_config
    from lsar.utils.llm_client import off_pin_stages

    config = load_config(ROOT / "config.yaml")  # also loads .env
    off = off_pin_stages(config)
    if off:
        raise SystemExit(f"REFUSING: stages configured off the pin: {off}")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("REFUSING: ANTHROPIC_API_KEY is not set (.env)")
    dirty = git("status", "--porcelain", "--", "lsar", "config.yaml", "venue_criteria",
                "scripts/run_review.py", "scripts/reanchor_phase1j.py")
    if dirty:
        raise SystemExit("REFUSING: commit the code under test first:\n" + dirty)
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD")}


def review_once(row: dict, timeout_s: int) -> dict:
    """One full review in its own directory; SIGINT on timeout so the ledger is written."""
    run_dir = OUTPUTS / f"{PREFIX}{slug(row['pdf'])}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    started = time.time()
    proc = subprocess.Popen(
        [str(ROOT / ".venv" / "bin" / "python"), "scripts/run_review.py",
         str(PAPERS / row["pdf"]), "--venue", VENUE, "--force",
         "--output-dir", str(run_dir)],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.send_signal(signal.SIGINT)  # KeyboardInterrupt runs the ledger's finally
        try:
            out, err = proc.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
    return {
        "anchor": row["pdf"],
        "run_dir": rel(run_dir),
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "elapsed_s": round(time.time() - started, 1),
        "stdout_tail": (out or "")[-600:],
        "stderr_tail": (err or "")[-1200:],
        "finished_at": now(),
    }


def run(args: argparse.Namespace) -> int:
    meta = preflight()
    print(f"code under test: {meta['branch']} {meta['commit'][:10]}", flush=True)
    state = scan()
    launches = {a["row"]["pdf"]: len(a["reviews"]) for a in state["anchors"]}
    spent = state["spend_usd"]
    print(f"already spent: US${spent:.4f} over {len(state['launched'])} launched review(s)", flush=True)
    if state["n_without_ledger"]:
        print(f"WARNING: {state['n_without_ledger']} launched review(s) have no ledger", flush=True)

    budget_left = args.limit if args.limit else None
    in_flight: dict = {}
    stop_reason = ""
    OUTPUTS.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool, RUN_LOG.open("a", encoding="utf-8") as log:
        while True:
            state = scan()
            spent = state["spend_usd"]
            estimate = estimate_review_usd(state["per_review_costs"])
            # Round-robin over anchors so partial progress covers all of them.
            todo = []
            for slot in range(REVIEWS_PER_ANCHOR):
                for anchor in state["anchors"]:
                    name = anchor["row"]["pdf"]
                    pending = sum(1 for n in in_flight.values() if n == name)
                    if len(anchor["valid"]) + pending <= slot:
                        if launches[name] >= MAX_LAUNCHES_PER_ANCHOR:
                            stop_reason = stop_reason or f"launch limit reached for {name}"
                            continue
                        todo.append(anchor["row"])
            submitted = False
            for row in todo:
                if len(in_flight) >= args.workers:
                    break
                if budget_left is not None and budget_left <= 0:
                    stop_reason = stop_reason or "--limit reached"
                    break
                projected = spent + (len(in_flight) + 1) * estimate
                if projected > args.cap_usd:
                    stop_reason = (
                        f"cap: spent US${spent:.4f} + {len(in_flight) + 1} x US${estimate:.4f} "
                        f"would pass US${args.cap_usd:.2f}"
                    )
                    break
                future = pool.submit(review_once, row, args.timeout)
                in_flight[future] = row["pdf"]
                launches[row["pdf"]] += 1
                if budget_left is not None:
                    budget_left -= 1
                submitted = True
                print(f"[{now()}] launched {row['pdf'][:60]} (spent US${spent:.4f}, "
                      f"est/review US${estimate:.4f})", flush=True)
            if not in_flight:
                if not submitted:
                    break
                continue
            done, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
            for future in done:
                name = in_flight.pop(future)
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001 - one review failure
                    result = {"anchor": name, "error": f"{type(exc).__name__}: {exc}",
                              "finished_at": now()}
                result["commit"] = meta["commit"]
                run_dir = ROOT / str(result.get("run_dir") or "")
                if run_dir.is_dir():
                    result["problems"] = review_problems(run_dir)
                    ledger = read_json(run_dir / "token_usage.json")
                    result["cost_usd"] = round(ledger_cost(ledger), 6) if ledger else None
                log.write(json.dumps(result) + "\n")
                log.flush()
                status = "OK " if result.get("returncode") == 0 and not result.get("problems") else "BAD"
                print(f"[{now()}] {status} {name[:60]} {result.get('elapsed_s')}s "
                      f"US${result.get('cost_usd')} {result.get('problems') or ''}", flush=True)

    final = scan()
    complete = sum(1 for a in final["anchors"] if len(a["valid"]) >= REVIEWS_PER_ANCHOR)
    print(f"anchors with {REVIEWS_PER_ANCHOR} valid reviews: {complete}/{N_ANCHORS}; "
          f"metered spend US${final['spend_usd']:.4f}", flush=True)
    if stop_reason:
        print("stopped: " + stop_reason, flush=True)
    return 0 if complete == N_ANCHORS else 3


# ---------------------------------------------------------------------------
# --record
# ---------------------------------------------------------------------------
def aggregate(anchors: list[dict]) -> dict:
    """Thresholds from anchors with exactly REVIEWS_PER_ANCHOR reviews each.

    Each anchor dict needs `reviews`: [{overall, dimensions}]. Same arithmetic
    as EDM-ARS scripts/lsar_recalibrate_phase1c.py.
    """
    medians = [statistics.median(float(r["overall"]) for r in a["reviews"]) for a in anchors]
    per_dimension = {}
    for dim in DIMENSIONS:
        values = []
        within = []
        for anchor in anchors:
            scores = [float(r["dimensions"][dim]) for r in anchor["reviews"] if dim in r["dimensions"]]
            if len(scores) == len(anchor["reviews"]):
                values.append(statistics.median(scores))
            if len(scores) > 1:
                within.append(statistics.stdev(scores))
        if not values:
            continue
        per_dimension[dim] = {
            "p25": round(pct(values, 25), 3),
            "p25_ci95": bootstrap_ci(values, 25),
            "median": round(pct(values, 50), 3),
            "test_retest_sd": round(statistics.mean(within), 3) if within else None,
            "n_anchors": len(values),
        }
    return {
        "n_anchors": len(anchors),
        "overall_p25": round(pct(medians, 25), 3),
        "overall_p25_ci95": bootstrap_ci(medians, 25),
        "overall_median": round(pct(medians, 50), 3),
        "overall_test_retest_sd": round(
            statistics.mean(statistics.stdev([float(r["overall"]) for r in a["reviews"]])
                            for a in anchors), 3),
        "per_dimension": per_dimension,
        "anchor_medians": [round(m, 3) for m in medians],
    }


#: Everything that decides how a review is produced.
PIPELINE_PATHS = ("lsar", "config.yaml", "venue_criteria", "scripts/run_review.py")


def pipeline_trees(commit: str) -> dict:
    """Git object ids of the review-producing code at a commit."""
    return {path: git("rev-parse", f"{commit}:{path}") for path in PIPELINE_PATHS}


def superseded_blocks() -> list[dict]:
    """The mixed-pipeline AERA_OPEN thresholds this re-anchor replaces."""
    out = []
    if PHASE1C_YAML.exists():
        cal = yaml.safe_load(PHASE1C_YAML.read_text(encoding="utf-8")) or {}
        block = (cal.get("venues") or {}).get(VENUE) or {}
        out.append({
            "source": rel(PHASE1C_YAML) + " -> venues.AERA_OPEN",
            "source_sha256": sha256_file(PHASE1C_YAML),
            "source_tracked_in_git": bool(git("ls-files", rel(PHASE1C_YAML))),
            "pipeline": "review+scoring anthropic/claude-sonnet-5-5; ingestion, "
                        "venue classification and related work deepseek-v4-flash",
            "reviews_per_anchor": cal.get("reviews_per_anchor"),
            "overall_p25": block.get("overall_p25"),
            "overall_p25_ci95": block.get("overall_p25_ci95"),
            "overall_median": block.get("overall_median"),
            "overall_test_retest_sd": block.get("overall_test_retest_sd"),
            "anchor_medians": [a.get("overall_median") for a in block.get("anchors") or []],
            "read_by": "EDM-ARS scripts/phase1i_lsar.py (CALIBRATION_RELATIVE)",
        })
    edm = yaml.safe_load(ANCHORS_EDM.read_text(encoding="utf-8")) or {}
    block = (edm.get("venues") or {}).get(VENUE) or {}
    if block.get("pipeline") == PINNED_PIPELINE:
        # --apply already ran: the replaced block is the last one it superseded.
        block = (block.get("superseded") or [{}])[-1]
    if block:
        out.append({
            "source": rel(ANCHORS_EDM) + " -> venues.AERA_OPEN (before this re-anchor)",
            "pipeline": block.get("pipeline")
            or "review+scoring anthropic/claude-sonnet-5-5; stages 1-3 deepseek-v4-flash",
            "reviews_per_anchor": block.get("reviews_per_anchor", 1),
            "p25": block.get("p25"),
            "median": block.get("median"),
            "n_anchors": block.get("n_anchors"),
            "scores": block.get("scores"),
            "read_by": "LSAR report (venue_criteria/aera_open_2026.yaml mirror)",
        })
    return out


def record(args: argparse.Namespace) -> int:
    state = scan()
    incomplete = [
        (a["row"]["pdf"], len(a["valid"])) for a in state["anchors"]
        if len(a["valid"]) < REVIEWS_PER_ANCHOR
    ]
    if incomplete:
        print("INCOMPLETE ANCHORS (no record written):")
        for name, n in incomplete:
            print(f"  {n}/{REVIEWS_PER_ANCHOR}  {name}")
        return 2

    log_rows = [json.loads(line) for line in RUN_LOG.read_text(encoding="utf-8").splitlines()
                if line.strip()] if RUN_LOG.exists() else []
    commits = sorted({row.get("commit") for row in log_rows if row.get("commit")})
    # The driver may be committed again between launches; what must not move
    # is the code that produces a review. Record its git tree per commit.
    trees = {commit: pipeline_trees(commit) for commit in commits}
    stray = [d for d in state["launched"]
             if d.name not in {Path(str(row.get("run_dir") or "")).name for row in log_rows}]
    anchors_out = []
    for anchor in state["anchors"]:
        used = anchor["valid"][:REVIEWS_PER_ANCHOR]
        used_dirs = {r["run_dir"] for r in used}
        anchors_out.append({
            "paper": Path(anchor["row"]["pdf"]).name,
            "title": anchor["row"]["title"],
            "doi": anchor["row"]["doi"],
            "pdf_sha256": anchor["row"]["pdf_sha256"],
            "reviews": used,
            "overall_scores": [r["overall"] for r in used],
            "overall_median": statistics.median(float(r["overall"]) for r in used),
            # Kept whole (ledger included) so the record's spend total can be
            # recomputed from the record alone.
            "not_used": [
                {**r, "problems": r["problems"] or ["valid, but launched after the first three"]}
                for r in anchor["reviews"] if r["run_dir"] not in used_dirs
            ],
        })
    thresholds = aggregate(anchors_out)

    all_reviews = [r for a in state["anchors"] for r in a["reviews"]]
    off_pin = [r["run_dir"] for r in all_reviews
               if any(p.startswith("OFF-PIN") for p in r["problems"])]
    by_stage: dict = {}
    for review in all_reviews:
        for stage, bucket in review["ledger"]["by_stage"].items():
            total = by_stage.setdefault(stage, {"n_calls": 0, "prompt_tokens": 0,
                                                "completion_tokens": 0, "cost_usd": 0.0})
            for key in ("n_calls", "prompt_tokens", "completion_tokens"):
                total[key] += bucket[key]
            total["cost_usd"] += bucket["cost_usd"]
    for total in by_stage.values():
        total["cost_usd"] = round(total["cost_usd"], 4)
    used_costs = [r["cost_usd"] for a in anchors_out for r in a["reviews"]]
    spend = {
        "metered_usd_all_launched": round(state["spend_usd"], 4),
        "metered_usd_used_reviews": round(sum(used_costs), 4),
        "n_launched": len(state["launched"]),
        "n_used": len(used_costs),
        "n_launched_without_ledger": state["n_without_ledger"],
        "per_used_review_usd": {
            "min": round(min(used_costs), 4),
            "median": round(statistics.median(used_costs), 4),
            "max": round(max(used_costs), 4),
        },
        "tokens_all_launched": {
            key: sum(r["ledger"][key] for r in all_reviews)
            for key in ("prompt_tokens", "completion_tokens", "cached_prompt_tokens")
        },
        "truncated_calls_all_launched": sum(r["ledger"]["truncated_calls"] for r in all_reviews),
        "by_stage_all_launched": by_stage,
        "estimate_usd": ESTIMATE_USD,
        "stop_and_ask_usd": DEFAULT_CAP_USD,
        "price_source": PRICE_SOURCE,
        "basis": "list price x each ledger's metered tokens; every review launched "
                 "by this script, used or not, is included",
    }
    created = now()
    payload = {
        "schema": "lsar_reanchor_record_phase1j_v1",
        "created": created,
        "venue": VENUE,
        "decision": "owner decision 3, 2026-11-06: re-anchor AERA Open on all-Sonnet, "
                    "10 anchors x 3 reviews; the new thresholds replace the mixed-pipeline ones",
        "pipeline": PINNED_PIPELINE,
        "reviewer_model": CALIBRATION_PINNED_MODEL,
        "provider": CALIBRATION_PINNED_PROVIDER,
        "lsar_commits_used": commits,
        "pipeline_trees_by_commit": trees,
        "pipeline_code_identical_across_commits": len(
            {json.dumps(tree, sort_keys=True) for tree in trees.values()}) <= 1,
        "launched_dirs_missing_from_run_log": [rel(d) for d in stray],
        "generator": "scripts/reanchor_phase1j.py --record",
        "protocol": {
            "reviews_per_anchor": REVIEWS_PER_ANCHOR,
            "aggregation": "median of 3 reviews per anchor; P25 across anchor medians "
                           "(numpy linear interpolation)",
            "bootstrap": {"n": 4000, "seed": 42, "interval": "percentile 95%"},
            "selection": "first three valid reviews per anchor in launch order",
            "validity": [
                "ledger completed, non-empty, every call anthropic/claude-sonnet-5-5",
                "review and scoring calls present in the ledger",
                "overall score present; all 8 dimensions scored; no scorer fallback",
                ">=1 strength and >=1 weakness (J1)",
                "reviewer record: pipeline_on_pin true",
            ],
            "same_as": "EDM-ARS scripts/lsar_recalibrate_phase1c.py (Phase 1c protocol)",
        },
        "thresholds": thresholds,
        "replaces": superseded_blocks(),
        "spend": spend,
        "off_pin_reviews": off_pin,
        "anchors": anchors_out,
    }
    RECORD_JSON.write_text(json.dumps(payload, indent=1, default=str) + "\n", encoding="utf-8")

    calibration = {
        "schema": "lsar_calibration_phase1j_v1",
        "created": created,
        "reviewer_model": CALIBRATION_PINNED_MODEL,
        "pipeline": PINNED_PIPELINE,
        "reviews_per_anchor": REVIEWS_PER_ANCHOR,
        "aggregation": "median of 3 reviews per anchor; P25 across anchor medians",
        "bootstrap": {"n": 4000, "seed": 42, "interval": "percentile 95%"},
        "status": "owner-approved re-anchor (decision 3, 2026-11-06); replaces the "
                  "mixed-pipeline AERA_OPEN thresholds (anchors_phase1c.yaml, anchors_edm.yaml)",
        "record": rel(RECORD_JSON),
        "venues": {
            VENUE: {
                **{k: v for k, v in thresholds.items() if k != "anchor_medians"},
                "anchors": [
                    {"paper": a["paper"], "doi": a["doi"],
                     "overall_median": round(a["overall_median"], 3),
                     "reviews": [r["run_dir"] for r in a["reviews"]]}
                    for a in anchors_out
                ],
            }
        },
    }
    CALIBRATION_YAML.write_text(
        yaml.safe_dump(calibration, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    RECORD_MD.write_text(markdown(payload), encoding="utf-8")
    print(f"wrote {rel(RECORD_JSON)}, {rel(CALIBRATION_YAML)}, {rel(RECORD_MD)}")
    print(f"AERA_OPEN p25 {thresholds['overall_p25']} {thresholds['overall_p25_ci95']}, "
          f"median {thresholds['overall_median']}; metered spend US${spend['metered_usd_all_launched']}")
    return 0 if not off_pin else 4


def markdown(payload: dict) -> str:
    t = payload["thresholds"]
    s = payload["spend"]
    lines = [
        "# AERA Open re-anchor on the all-Sonnet pipeline (Phase 1j WP7)",
        "",
        f"Generated by `{payload['generator']}` on {payload['created']}. Do not edit by hand; "
        f"the full record is `{rel(RECORD_JSON)}`.",
        "",
        f"- **Decision:** {payload['decision']}.",
        f"- **Pipeline:** `{payload['pipeline']}`: ingestion, venue classification, related "
        "work, review and scoring all on claude-sonnet-5-5.",
        f"- **LSAR commit(s) under test:** {', '.join(c[:10] for c in payload['lsar_commits_used']) or 'not logged'}"
        + ("; the review-producing code (`lsar/`, `config.yaml`, `venue_criteria/`, "
           "`scripts/run_review.py`) is identical across them."
           if payload["pipeline_code_identical_across_commits"]
           else "; WARNING: the review-producing code differs between them."),
        f"- **Protocol:** {payload['protocol']['aggregation']}; bootstrap "
        f"{payload['protocol']['bootstrap']['n']} draws, seed {payload['protocol']['bootstrap']['seed']}; "
        f"{payload['protocol']['selection']}.",
        "",
        "## Thresholds",
        "",
        "| | P25 | P25 95% CI | median | test-retest SD | reviews per anchor |",
        "|---|---:|---|---:|---:|---:|",
        f"| **new: all-Sonnet** | **{t['overall_p25']}** | {t['overall_p25_ci95']} | "
        f"{t['overall_median']} | {t['overall_test_retest_sd']} | 3 |",
    ]
    for old in payload["replaces"]:
        if "overall_p25" in old:
            lines.append(
                f"| replaced: {old['source']} | {old['overall_p25']} | {old['overall_p25_ci95']} | "
                f"{old['overall_median']} | {old['overall_test_retest_sd']} | {old['reviews_per_anchor']} |"
            )
        else:
            lines.append(
                f"| replaced: {old['source']} | {old['p25']} | - | {old['median']} | - | "
                f"{old['reviews_per_anchor']} |"
            )
    lines += [
        "",
        "The replaced thresholds came from the mixed pipeline: review and scoring on "
        "claude-sonnet-5-5, stages 1-3 on deepseek-v4-flash.",
        "",
        "## Anchor scores (overall, first three valid reviews)",
        "",
        "| # | anchor | review 1 | review 2 | review 3 | median | cost US$ |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for i, a in enumerate(payload["anchors"], 1):
        scores = [f"{x:.1f}" for x in a["overall_scores"]]
        cost = sum(r["cost_usd"] for r in a["reviews"])
        lines.append(f"| {i} | {a['title'][:70]} | " + " | ".join(scores)
                     + f" | **{a['overall_median']:.1f}** | {cost:.4f} |")
    lines += [
        "",
        "## Per-dimension thresholds (P25 of anchor medians)",
        "",
        "| dimension | P25 | 95% CI | median | test-retest SD |",
        "|---|---:|---|---:|---:|",
    ]
    for dim, d in t["per_dimension"].items():
        lines.append(f"| {dim} | {d['p25']} | {d['p25_ci95']} | {d['median']} | {d['test_retest_sd']} |")
    lines += [
        "",
        "## Real cost",
        "",
        f"Metered from each review's ledger (`token_usage.json`) at list price ({s['price_source']}).",
        "",
        f"- **Total, every review launched:** US${s['metered_usd_all_launched']:.4f} "
        f"({s['n_launched']} launched, {s['n_used']} used; estimate US${s['estimate_usd']:.2f}, "
        f"stop-and-ask line US${s['stop_and_ask_usd']:.2f}).",
        f"- **The 30 reviews used:** US${s['metered_usd_used_reviews']:.4f}; per review "
        f"min {s['per_used_review_usd']['min']:.4f}, median {s['per_used_review_usd']['median']:.4f}, "
        f"max {s['per_used_review_usd']['max']:.4f}.",
        f"- **Tokens:** {s['tokens_all_launched']['prompt_tokens']:,} prompt, "
        f"{s['tokens_all_launched']['completion_tokens']:,} completion, "
        f"{s['tokens_all_launched']['cached_prompt_tokens']:,} cached.",
        f"- **Calls cut off at their token cap (billed, metered, retried):** "
        f"{s['truncated_calls_all_launched']}.",
        f"- **Launched reviews with no ledger:** {s['n_launched_without_ledger']}.",
        "",
        "| stage | calls | prompt tokens | completion tokens | US$ |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage, b in s["by_stage_all_launched"].items():
        lines.append(f"| {stage} | {b['n_calls']} | {b['prompt_tokens']:,} | "
                     f"{b['completion_tokens']:,} | {b['cost_usd']:.4f} |")
    unused = [(a["paper"], u) for a in payload["anchors"] for u in a["not_used"]]
    lines += ["", "## Reviews not used", ""]
    if unused:
        for paper, u in unused:
            lines.append(f"- `{u['run_dir']}` ({paper[:50]}): {'; '.join(u['problems'])}; "
                         f"cost US${u['cost_usd']}")
    else:
        lines.append("None: every launched review was valid and used.")
    lines += [
        "",
        "## Ledger check",
        "",
        ("Every call in every ledger above was answered by anthropic/claude-sonnet-5-5."
         if not payload["off_pin_reviews"]
         else "OFF-PIN CALLS FOUND in: " + ", ".join(payload["off_pin_reviews"])),
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# --apply
# ---------------------------------------------------------------------------
def apply(args: argparse.Namespace) -> int:
    if not CALIBRATION_YAML.exists():
        print("no calibration/anchors_phase1j.yaml: run --record first", file=sys.stderr)
        return 1
    new = yaml.safe_load(CALIBRATION_YAML.read_text(encoding="utf-8"))["venues"][VENUE]
    anchors = yaml.safe_load(ANCHORS_EDM.read_text(encoding="utf-8")) or {}
    old = dict((anchors.get("venues") or {}).get(VENUE) or {})
    history = list(old.pop("superseded", None) or [])
    history.append({
        **{k: old.get(k) for k in ("p25", "median", "n_anchors", "scores", "reviewer",
                                     "anchor_source", "reason", "weights_version")},
        "pipeline": "review+scoring anthropic/claude-sonnet-5-5; stages 1-3 deepseek-v4-flash",
        "reviews_per_anchor": 1,
        "why_superseded": "Phase 1j WP7 (owner decision 3, 2026-11-06): re-anchored with every "
                          "stage on claude-sonnet-5-5, median of 3 reviews per anchor",
    })
    anchors.setdefault("venues", {})[VENUE] = {
        "p25": new["overall_p25"],
        "median": new["overall_median"],
        "n_anchors": new["n_anchors"],
        "scores": sorted(a["overall_median"] for a in new["anchors"]),
        "p25_ci95": new["overall_p25_ci95"],
        "reviews_per_anchor": REVIEWS_PER_ANCHOR,
        "aggregation": "median of 3 reviews per anchor; P25 across anchor medians",
        "pipeline": PINNED_PIPELINE,
        "anchor_source": "docs/journal_papers (owner-supplied corpus, 2026-10-31)",
        "reason": "Phase 1j WP7 re-anchor, every stage on claude-sonnet-5-5 (owner decision 3, "
                  "2026-11-06); record calibration/phase1j_aera_open_reanchor.json",
        "reviewer": CALIBRATION_PINNED_MODEL,
        "weights_version": old.get("weights_version") or f"VENUE_WEIGHTS {VENUE} 2026-10-31",
        "superseded": history,
    }
    ANCHORS_EDM.write_text(yaml.safe_dump(anchors, sort_keys=False), encoding="utf-8")
    print(f"wrote {rel(ANCHORS_EDM)} venues.{VENUE}: p25 {new['overall_p25']}, "
          f"median {new['overall_median']}")
    sys.path.insert(0, str(ROOT / "scripts"))
    from sync_venue_calibration import main as sync_main

    return sync_main([VENUE, "--write"])


# ---------------------------------------------------------------------------
def dry_run(args: argparse.Namespace) -> int:
    state = scan()
    estimate = estimate_review_usd(state["per_review_costs"])
    need = 0
    for anchor in state["anchors"]:
        missing = max(0, REVIEWS_PER_ANCHOR - len(anchor["valid"]))
        need += missing
        print(f"  {len(anchor['valid'])}/{REVIEWS_PER_ANCHOR} valid, {len(anchor['reviews'])} launched"
              f"  {anchor['row']['pdf'][:70]}")
    print(f"reviews still needed: {need}; metered spend so far US${state['spend_usd']:.4f}; "
          f"estimate per review US${estimate:.4f}; projected total "
          f"US${state['spend_usd'] + need * estimate:.2f} (cap US${args.cap_usd:.2f})")
    print("dry run: nothing launched, nothing spent; --run to spend")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="launch reviews (spends money)")
    mode.add_argument("--record", action="store_true", help="write the record files")
    mode.add_argument("--apply", action="store_true", help="write the new thresholds")
    parser.add_argument("--cap-usd", type=float, default=DEFAULT_CAP_USD)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=2400)
    parser.add_argument("--limit", type=int, default=0, help="launch at most N reviews")
    args = parser.parse_args(argv)
    if args.run:
        return run(args)
    if args.record:
        return record(args)
    if args.apply:
        return apply(args)
    return dry_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
