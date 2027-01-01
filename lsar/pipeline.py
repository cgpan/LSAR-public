"""LSAR Pipeline Orchestrator.

Runs the 6-stage review pipeline sequentially, with support for
re-running individual stages from cached intermediate outputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from lsar.models import (
    PaperMetadata,
    RelatedWork,
    ReviewOutput,
    ReviewScores,
    VenueClassification,
)
from lsar.utils.file_io import (
    ensure_output_dir,
    generate_paper_id,
    load_config,
    read_json,
    read_markdown,
    write_json,
)
from lsar.utils.llm_client import (
    CALIBRATION_PINNED_MODEL,
    CALIBRATION_PINNED_PROVIDER,
    CALIBRATION_PINNED_STAGES,
    PINNED_PIPELINE,
    check_calibration_pin,
    create_llm_client,
    ledger_off_pin_calls,
    off_pin_stages,
    resolve_stage_model,
    resolve_stage_provider,
    set_meter_stage,
)
from lsar.utils.logger import get_logger
from lsar.utils.search_client import UnifiedSearchClient

logger = get_logger("lsar.pipeline")


def reviewer_record(
    config: dict,
    ledger_calls: Optional[list] = None,
    venue: Optional[str] = None,
    venue_calibration: Optional[dict] = None,
) -> dict:
    """Which models produced this review, and whether the threshold applies.

    Pure, so the record can be tested without running six stages. A threshold
    calibrated on one pipeline's reviews is not valid for another's, and the
    brief requires the reviewer model ID in every scores file.

    `thresholds_valid` is true only when all three hold:

    * the configuration routes every stage to the pinned model and provider;
    * this review's own ledger (`ledger_calls`, the rows written to
      token_usage.json) is non-empty and every call in it was answered by the
      pinned model -- the ledger records the model that actually answered,
      so a server-side fallback cannot pass as the pinned model;
    * the venue's calibration block says its anchors were reviewed on the
      same pipeline (`pipeline: PINNED_PIPELINE`).

    Otherwise the record carries `advisory: true` and every reason.
    """
    off_config = off_pin_stages(config)
    reasons: list[str] = []
    if off_config:
        reasons.append(
            "configured off the pin: "
            + ", ".join(
                f"{stage}={entry['provider']}/{entry['model']}"
                for stage, entry in off_config.items()
            )
        )
    record: dict = {
        "review_model": resolve_stage_model(config, "review"),
        "scoring_model": resolve_stage_model(config, "scoring"),
        "review_provider": resolve_stage_provider(config, "review"),
        "scoring_provider": resolve_stage_provider(config, "scoring"),
        "stage_models": {
            stage: {
                "provider": resolve_stage_provider(config, stage),
                "model": resolve_stage_model(config, stage),
            }
            for stage in CALIBRATION_PINNED_STAGES
        },
        "calibration_pin": CALIBRATION_PINNED_MODEL,
        "calibration_pin_provider": CALIBRATION_PINNED_PROVIDER,
        "calibration_pin_stages": list(CALIBRATION_PINNED_STAGES),
        "pipeline_on_pin": not off_config,
    }

    if ledger_calls is None:
        reasons.append("no ledger was checked")
    else:
        off_calls = ledger_off_pin_calls(ledger_calls)
        record["ledger_calls"] = len(ledger_calls)
        record["ledger_models"] = sorted(
            {f"{c.get('provider')}/{c.get('model')}" for c in ledger_calls}
        )
        record["ledger_off_pin_calls"] = len(off_calls)
        if not ledger_calls:
            reasons.append("the ledger is empty, so no call proves the model")
        elif off_calls:
            reasons.append(
                f"{len(off_calls)} of {len(ledger_calls)} ledger call(s) were "
                "answered off the pin: "
                + ", ".join(sorted({f"{c.get('provider')}/{c.get('model')}" for c in off_calls}))
            )

    threshold_pipeline = (venue_calibration or {}).get("pipeline")
    record["venue"] = venue
    record["threshold_pipeline"] = threshold_pipeline
    if threshold_pipeline != PINNED_PIPELINE:
        reasons.append(
            f"the {venue or 'venue'} threshold was not computed on {PINNED_PIPELINE}"
            + (f" (it records {threshold_pipeline})" if threshold_pipeline else "")
        )

    record["thresholds_valid"] = not reasons
    if reasons:
        record["advisory"] = True
        record["advisory_reasons"] = reasons
        record["note"] = (
            "Scores are ADVISORY: " + "; ".join(reasons) + "."
        )
    return record


def venue_calibration_block(config: dict, venue: Optional[str]) -> dict:
    """The `calibration` block of a venue's criteria file, or {}.

    Uses the criteria file the config's `venues` block names, the same file
    stage 2 loads. Never raises: an unreadable file means "no calibration",
    which can only make a review advisory, never valid.
    """
    if not venue:
        return {}
    try:
        from lsar.utils.file_io import get_project_root, read_yaml

        for entry in config.get("venues") or []:
            if isinstance(entry, dict) and str(entry.get("name", "")).upper() == venue.upper():
                path = get_project_root() / str(entry.get("criteria_file", ""))
                block = (read_yaml(path) or {}).get("calibration") or {}
                return block if isinstance(block, dict) else {}
    except Exception as exc:  # noqa: BLE001 - advisory fallback
        logger.warning("Could not read the calibration block for %s: %s", venue, exc)
    return {}


class LSARPipeline:
    """Orchestrates the 6-stage LSAR review pipeline."""

    def __init__(self, config_path: Optional[Path] = None):
        """Initialize the pipeline with configuration.

        Args:
            config_path: Path to config.yaml. Auto-detected if None.
        """
        self.config = load_config(config_path)
        self.llm_client = create_llm_client(self.config)
        # Per-stage client cache for model tiering (llm.stage_models):
        # keyed by resolved model string so stages sharing a model share
        # one client. The default client above covers unlisted stages.
        self._stage_clients: dict[tuple[str, str], object] = {
            (
                resolve_stage_provider(self.config, None),
                resolve_stage_model(self.config, None),
            ): self.llm_client
        }
        self.search_client = UnifiedSearchClient(self.config)
        logger.info("LSAR Pipeline initialized")

    def _stage_client(self, stage: str):
        """Return the LLM client for a pipeline stage, and label its ledger rows.

        Stages run one after another and each fetches its client just before
        it starts, so the ledger rows that follow belong to this stage.
        """
        model = resolve_stage_model(self.config, stage)
        provider = resolve_stage_provider(self.config, stage)
        check_calibration_pin(stage, model, provider)
        set_meter_stage(stage)
        # Keyed by provider AND model: two stages configured with the same
        # model name on different providers are different clients.
        key = (provider, model)
        if key not in self._stage_clients:
            self._stage_clients[key] = create_llm_client(
                self.config, stage=stage
            )
        return self._stage_clients[key]

    def run(
        self,
        pdf_path: Path,
        venue: Optional[str] = None,
        force: bool = False,
        output_dir: Optional[Path] = None,
    ) -> tuple[str, dict]:
        """Run the full 6-stage pipeline.

        Args:
            pdf_path: Path to the input PDF file.
            venue: User-specified venue, or None for auto-detection.
            force: If True, re-run all stages ignoring cached outputs.
            output_dir: Custom output directory. Auto-generated if None.

        Returns:
            Tuple of (report_markdown, report_json).

        Raises:
            ScoringFailedError: Stage 5 gave no complete set of scores.
                There is no report; scoring_failed.json in the output
                directory says why.
        """
        paper_id = generate_paper_id(pdf_path)
        if output_dir is None:
            output_dir = ensure_output_dir(paper_id)
        else:
            output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("=" * 60)
        logger.info("LSAR Review Pipeline — %s", pdf_path.name)
        logger.info("Paper ID: %s", paper_id)
        logger.info("Output: %s", output_dir)
        logger.info("=" * 60)

        # K1: start a fresh token-measurement window for this review.
        from lsar.utils.llm_client import reset_usage_log

        reset_usage_log()

        # The ledger is written whether or not the stages finish: a review
        # that dies in stage 4 has already been billed for stages 1-3, and an
        # unwritten ledger is spend nobody can see.
        completed = False
        try:
            # Stage 1: Ingestion
            logger.info("Stage 1: PDF Ingestion")
            markdown_text, metadata = self._run_or_load_stage1(pdf_path, output_dir, force)

            # Stage 2: Venue Classification
            logger.info("Stage 2: Venue Classification")
            venue_result = self._run_or_load_stage2(
                markdown_text, metadata, venue, output_dir, force
            )

            # Stage 3: Related Work
            logger.info("Stage 3: Related Work Retrieval")
            related_work = self._run_or_load_stage3(markdown_text, metadata, output_dir, force)

            # Stage 4: Review Generation
            logger.info("Stage 4: Review Generation")
            review, review_md = self._run_or_load_stage4(
                markdown_text, metadata, venue_result, related_work, output_dir, force
            )

            # Stage 5: Scoring
            logger.info("Stage 5: Dimensional Scoring")
            scores = self._run_or_load_stage5(
                markdown_text, metadata, venue_result, review, output_dir, force
            )

            # Stage 6: Report Assembly (no model call)
            logger.info("Stage 6: Report Assembly")
            set_meter_stage("report")
            report_md, report_json = self._run_stage6(
                metadata, venue_result, related_work, review, scores, output_dir
            )
            completed = True
        finally:
            ledger_calls = self._write_review_cost(output_dir, completed=completed)

        # Record WHICH model produced this review, checked against its own
        # ledger, and whether the venue's threshold applies to it (brief
        # section 5; Phase 1j WP7).
        try:
            report_json["reviewer"] = reviewer_record(
                self.config,
                ledger_calls=ledger_calls,
                venue=venue_result.venue,
                venue_calibration=venue_calibration_block(self.config, venue_result.venue),
            )
            (Path(output_dir) / "LSAR_Review_Report.json").write_text(
                json.dumps(report_json, indent=2, default=str), encoding="utf-8"
            )
        except Exception as exc:  # noqa: BLE001 - never lose the report
            logger.warning("Could not record the reviewer model: %s", exc)

        logger.info("=" * 60)
        logger.info("Review complete!")
        logger.info("Report: %s", output_dir / "LSAR_Review_Report.md")
        logger.info("=" * 60)

        return report_md, report_json

    def _write_review_cost(self, output_dir: Path, completed: bool = True) -> list:
        """Write measured token usage for this review (K1), and return it.

        Reviewing is a real share of the cost of producing a paper — the
        gate can run up to 3 sampled reviews per cycle — and none of it
        was previously measured. Counts are raw; pricing is applied by
        the consumer so a rate change re-prices history.

        `completed` is false when a stage raised: the ledger of a review
        that did not finish is still written, because its calls were billed.
        A run with no model call (every stage loaded from cache) writes
        nothing, so it cannot overwrite the ledger of the run that produced
        the cached outputs.
        """
        calls: list = []
        try:
            import json as _json

            from lsar.utils.llm_client import drain_usage_log

            calls = drain_usage_log()
            if not calls:
                return calls
            payload = {
                "n_calls": len(calls),
                "prompt_tokens": sum(c.get("prompt_tokens", 0) for c in calls),
                "completion_tokens": sum(c.get("completion_tokens", 0) for c in calls),
                "cached_prompt_tokens": sum(
                    c.get("cached_prompt_tokens", 0) for c in calls
                ),
                "cache_read_input_tokens": sum(
                    c.get("cache_read_input_tokens", c.get("cached_prompt_tokens", 0))
                    for c in calls
                ),
                "cache_creation_input_tokens": sum(
                    c.get("cache_creation_input_tokens", 0) for c in calls
                ),
                "completed": bool(completed),
                "by_model": {},
                "by_stage": {},
                "calls": calls,
                "note": (
                    "MEASURED provider usage for one LSAR review. Prompt and "
                    "completion are separate because they price differently. "
                    "Every billed call is recorded, including truncated, "
                    "empty and refused answers and their retries."
                ),
            }
            for c in calls:
                cache_read = c.get(
                    "cache_read_input_tokens", c.get("cached_prompt_tokens", 0)
                )
                cache_write = c.get("cache_creation_input_tokens", 0)
                m = payload["by_model"].setdefault(
                    c["model"],
                    {
                        "n_calls": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "cached_prompt_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                )
                m["n_calls"] += 1
                m["prompt_tokens"] += c.get("prompt_tokens", 0)
                m["completion_tokens"] += c.get("completion_tokens", 0)
                m["cached_prompt_tokens"] += c.get("cached_prompt_tokens", 0)
                m["cache_read_input_tokens"] += cache_read
                m["cache_creation_input_tokens"] += cache_write
                s = payload["by_stage"].setdefault(
                    c.get("stage") or "unlabelled",
                    {
                        "n_calls": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "cached_prompt_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                )
                s["n_calls"] += 1
                s["prompt_tokens"] += c.get("prompt_tokens", 0)
                s["completion_tokens"] += c.get("completion_tokens", 0)
                s["cached_prompt_tokens"] += c.get("cached_prompt_tokens", 0)
                s["cache_read_input_tokens"] += cache_read
                s["cache_creation_input_tokens"] += cache_write
            (output_dir / "token_usage.json").write_text(
                _json.dumps(payload, indent=2), encoding="utf-8"
            )
            logger.info(
                "Token usage: %d calls, %d in / %d out (%d cached)%s",
                payload["n_calls"], payload["prompt_tokens"],
                payload["completion_tokens"], payload["cached_prompt_tokens"],
                "" if completed else " -- review did NOT complete",
            )
        except Exception as exc:  # noqa: BLE001 — accounting is never fatal
            logger.warning("Token usage not recorded: %s", exc)
        return calls

    # --- Stage runners with caching ---

    def _run_or_load_stage1(
        self, pdf_path: Path, output_dir: Path, force: bool
    ) -> tuple[str, PaperMetadata]:
        """Run Stage 1 or load from cached outputs."""
        md_path = output_dir / "paper.md"
        meta_path = output_dir / "metadata.json"

        if not force and md_path.exists() and meta_path.exists():
            logger.info("Stage 1: Loading cached outputs")
            return read_markdown(md_path), PaperMetadata.from_dict(read_json(meta_path))

        from lsar.stage1_ingestion import run_stage1

        return run_stage1(
            pdf_path, output_dir, self.config, self._stage_client("ingestion")
        )

    def _run_or_load_stage2(
        self,
        markdown_text: str,
        metadata: PaperMetadata,
        user_venue: Optional[str],
        output_dir: Path,
        force: bool,
    ) -> VenueClassification:
        """Run Stage 2 or load from cached outputs."""
        vc_path = output_dir / "venue_classification.json"

        if not force and vc_path.exists():
            logger.info("Stage 2: Loading cached outputs")
            return VenueClassification.from_dict(read_json(vc_path))

        from lsar.stage2_venue_classifier import run_stage2

        return run_stage2(
            markdown_text,
            metadata,
            output_dir,
            self.config,
            self._stage_client("venue_classification"),
            user_venue,
        )

    def _run_or_load_stage3(
        self,
        markdown_text: str,
        metadata: PaperMetadata,
        output_dir: Path,
        force: bool,
    ) -> RelatedWork:
        """Run Stage 3 or load from cached outputs."""
        rw_path = output_dir / "related_works.json"

        if not force and rw_path.exists():
            logger.info("Stage 3: Loading cached outputs")
            return RelatedWork.from_dict(read_json(rw_path))

        try:
            from lsar.stage3_related_work import run_stage3

            return run_stage3(
                markdown_text,
                metadata,
                output_dir,
                self.config,
                self._stage_client("related_work"),
                self.search_client,
            )
        except Exception as e:
            logger.error("Stage 3 failed: %s. Continuing with empty related work.", e)
            return RelatedWork()

    def _run_or_load_stage4(
        self,
        markdown_text: str,
        metadata: PaperMetadata,
        venue: VenueClassification,
        related_work: RelatedWork,
        output_dir: Path,
        force: bool,
    ) -> tuple[ReviewOutput, str]:
        """Run Stage 4 or load from cached outputs."""
        review_json_path = output_dir / "review.json"
        review_md_path = output_dir / "review.md"

        if not force and review_json_path.exists() and review_md_path.exists():
            logger.info("Stage 4: Loading cached outputs")
            return (
                ReviewOutput.from_dict(read_json(review_json_path)),
                read_markdown(review_md_path),
            )

        from lsar.stage4_review_generation import run_stage4

        return run_stage4(
            markdown_text,
            metadata,
            venue,
            related_work,
            output_dir,
            self.config,
            self._stage_client("review"),
        )

    def _run_or_load_stage5(
        self,
        markdown_text: str,
        metadata: PaperMetadata,
        venue: VenueClassification,
        review: ReviewOutput,
        output_dir: Path,
        force: bool,
    ) -> ReviewScores:
        """Run Stage 5 or load from cached outputs."""
        scores_path = output_dir / "scores.json"

        if not force and scores_path.exists():
            logger.info("Stage 5: Loading cached outputs")
            return ReviewScores.from_dict(read_json(scores_path))

        from lsar.stage5_scoring import ScoringFailedError, run_stage5

        try:
            scores = run_stage5(
                markdown_text,
                metadata,
                venue,
                review,
                output_dir,
                self.config,
                self._stage_client("scoring"),
            )
        except Exception as e:
            # This used to put a 5 on every dimension and carry on, also when
            # the J1 guard had refused to score half a review.
            logger.error("Stage 5 failed: %s. This review has no score.", e)
            self._record_scoring_failure(output_dir, e)
            raise ScoringFailedError(
                f"No score for this review: {e}. Its text is in {output_dir / 'review.md'}. "
                f"To repeat only the scoring, run scripts/run_review.py with --output-dir {output_dir}"
            ) from e

        # A marker left by an earlier, failed run of this directory is out of date.
        (output_dir / "scoring_failed.json").unlink(missing_ok=True)
        return scores

    @staticmethod
    def _record_scoring_failure(output_dir: Path, exc: Exception) -> None:
        """Write scoring_failed.json where scores.json would have been.

        Scores and reports from an earlier run of the same directory belong to
        an older review. They are renamed, because a reader or a later cached
        run would take them for the result of this one.
        """
        from datetime import datetime, timezone

        try:
            reports = [f"LSAR_Review_Report.{kind}" for kind in ("json", "md", "pdf")]
            for name in ("scores.json", *reports):
                if (output_dir / name).exists():
                    (output_dir / name).replace(output_dir / f"older_{name}")
            write_json(
                output_dir / "scoring_failed.json",
                {
                    "failed": True,
                    "reason": str(exc) or type(exc).__name__,
                    "error_type": type(exc).__name__,
                    "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                },
            )
        except OSError as write_error:  # the error raised next matters more
            logger.warning("Could not record the scoring failure: %s", write_error)

    def _run_stage6(
        self,
        metadata: PaperMetadata,
        venue: VenueClassification,
        related_work: RelatedWork,
        review: ReviewOutput,
        scores: ReviewScores,
        output_dir: Path,
    ) -> tuple[str, dict]:
        """Run Stage 6 (always runs, never cached)."""
        from lsar.stage6_report import run_stage6

        return run_stage6(metadata, venue, related_work, review, scores, output_dir, self.config)


def main() -> None:
    """Entry point for the lsar console script."""
    import sys

    if len(sys.argv) < 2:
        print("Usage: lsar <paper.pdf> [--venue VENUE]")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    venue = None
    if "--venue" in sys.argv:
        idx = sys.argv.index("--venue")
        if idx + 1 < len(sys.argv):
            venue = sys.argv[idx + 1]

    from lsar.stage5_scoring import ScoringFailedError

    pipeline = LSARPipeline()
    try:
        pipeline.run(pdf_path, venue=venue)
    except ScoringFailedError as e:
        print(f"lsar: {e}", file=sys.stderr)
        sys.exit(1)
