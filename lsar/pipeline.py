"""LSAR Pipeline Orchestrator.

Runs the 6-stage review pipeline sequentially, with support for
re-running individual stages from cached intermediate outputs.
"""

from __future__ import annotations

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
)
from lsar.utils.llm_client import (
    check_calibration_pin,
    create_llm_client,
    is_input_stage,
    metering_stage,
    resolve_stage_model,
)
from lsar.utils.logger import get_logger
from lsar.utils.search_client import UnifiedSearchClient

logger = get_logger("lsar.pipeline")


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
        # keyed by (resolved model, is an input stage), so stages sharing
        # a model share one client, but an input stage (1-3) never shares
        # the review/scoring client: input stages send DeepSeek's
        # thinking switch and the calibration-pinned stages must not.
        # The default client above covers the pinned and unlisted stages.
        self._stage_clients: dict[tuple[str, bool], object] = {
            (resolve_stage_model(self.config, None), False): self.llm_client
        }
        self.search_client = UnifiedSearchClient(self.config)
        logger.info("LSAR Pipeline initialized")

    def _stage_client(self, stage: str):
        """Return the LLM client for a pipeline stage (tier-aware)."""
        model = resolve_stage_model(self.config, stage)
        check_calibration_pin(stage, model)
        key = (model, is_input_stage(stage))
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
            ScoringFailedError: No score exists for this review: Stage 4
                returned a review that was cut off or had no weaknesses,
                or Stage 5 could not score it. scoring_failed.json is
                left in the output directory.
        """
        paper_id = generate_paper_id(pdf_path)
        if output_dir is None:
            output_dir = ensure_output_dir(paper_id)
        else:
            output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("=" * 60)
        logger.info("LSAR Review Pipeline - %s", pdf_path.name)
        logger.info("Paper ID: %s", paper_id)
        logger.info("Output: %s", output_dir)
        logger.info("=" * 60)

        # K1: start a fresh token-measurement window for this review.
        from lsar.utils.llm_client import reset_usage_log

        reset_usage_log()

        # token_usage.json is written however the review ends: a call the
        # provider answered was billed whether or not the review finished.
        try:
            # Each stage runs under metering_stage(<its llm.stage_models key>),
            # so every row of token_usage.json says which stage made the call.

            # Stage 1: Ingestion
            logger.info("Stage 1: PDF Ingestion")
            with metering_stage("ingestion"):
                markdown_text, metadata = self._run_or_load_stage1(pdf_path, output_dir, force)

            # Stage 2: Venue Classification
            logger.info("Stage 2: Venue Classification")
            with metering_stage("venue_classification"):
                venue_result = self._run_or_load_stage2(
                    markdown_text, metadata, venue, output_dir, force
                )

            # Stage 3: Related Work
            logger.info("Stage 3: Related Work Retrieval")
            with metering_stage("related_work"):
                related_work = self._run_or_load_stage3(markdown_text, metadata, output_dir, force)

            # Stage 4: Review Generation
            logger.info("Stage 4: Review Generation")
            with metering_stage("review"):
                review, review_md = self._run_or_load_stage4(
                    markdown_text, metadata, venue_result, related_work, output_dir, force
                )

            # Stage 5: Scoring
            logger.info("Stage 5: Dimensional Scoring")
            with metering_stage("scoring"):
                scores = self._run_or_load_stage5(
                    markdown_text, metadata, venue_result, review, output_dir, force
                )

            # Stage 6: Report Assembly
            logger.info("Stage 6: Report Assembly")
            report_md, report_json = self._run_stage6(
                metadata, venue_result, related_work, review, scores, output_dir
            )
        finally:
            self._write_review_cost(output_dir)

        logger.info("=" * 60)
        logger.info("Review complete!")
        logger.info("Report: %s", output_dir / "LSAR_Review_Report.md")
        logger.info("=" * 60)

        return report_md, report_json

    def _write_review_cost(self, output_dir: Path) -> None:
        """Write measured token usage for this review (K1).

        Reviewing is a real share of the cost of producing a paper — the
        gate can run up to 3 sampled reviews per cycle — and none of it
        was previously measured. Counts are raw; pricing is applied by
        the consumer so a rate change re-prices history.

        ``calls`` holds one row per LLM call, in call order, with the UTC
        time its answer arrived (``timestamp``), ``model``, ``stage`` and
        its prompt, completion, cached-prompt and reasoning tokens, so a
        host can price each call at the rate in force when it was made.
        The top-level totals are kept for hosts that read only those.
        """
        try:
            import json as _json

            from lsar.utils.llm_client import drain_usage_log

            calls = drain_usage_log()
            if not calls:
                return
            payload = {
                "n_calls": len(calls),
                "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
                "completion_tokens": sum(c["completion_tokens"] for c in calls),
                "cached_prompt_tokens": sum(
                    c["cached_prompt_tokens"] for c in calls
                ),
                "by_model": {},
                "by_stage": {},
                # "empty" and "truncated" calls were refused by the J1
                # guard but still billed, so they are in every total.
                "by_outcome": {},
                "calls": calls,
                "note": (
                    "MEASURED provider usage for one LSAR review. Prompt and "
                    "completion are separate because they price differently. "
                    "Each row of 'calls' is one call; its 'timestamp' is the "
                    "UTC time the answer arrived, for time-of-day pricing."
                ),
            }
            for c in calls:
                for key, group in (("by_model", c["model"]),
                                   ("by_stage", c.get("stage") or "unlabelled")):
                    m = payload[key].setdefault(
                        group, {"n_calls": 0, "prompt_tokens": 0,
                                "completion_tokens": 0}
                    )
                    m["n_calls"] += 1
                    m["prompt_tokens"] += c["prompt_tokens"]
                    m["completion_tokens"] += c["completion_tokens"]
                outcome = c.get("outcome", "ok")
                payload["by_outcome"][outcome] = payload["by_outcome"].get(outcome, 0) + 1
            (output_dir / "token_usage.json").write_text(
                _json.dumps(payload, indent=2), encoding="utf-8"
            )
            logger.info(
                "Token usage: %d calls, %d in / %d out (%d cached)",
                payload["n_calls"], payload["prompt_tokens"],
                payload["completion_tokens"], payload["cached_prompt_tokens"],
            )
        except Exception as exc:  # noqa: BLE001 — accounting is never fatal
            logger.warning("Token usage not recorded: %s", exc)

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
        from lsar.stage4_review_generation.reviewer import IncompleteReviewError
        from lsar.stage5_scoring import ScoringFailedError
        from lsar.utils.retry import TruncatedResponseError

        try:
            return run_stage4(
                markdown_text,
                metadata,
                venue,
                related_work,
                output_dir,
                self.config,
                self._stage_client("review"),
            )
        except (IncompleteReviewError, TruncatedResponseError) as e:
            # J1's guards refuse a review that was cut off or has no
            # weaknesses. There is then nothing to score -- the same
            # outcome as a Stage 5 failure -- so a host sees the same
            # ScoringFailedError and scoring_failed.json, not a
            # different exception for each place a review can be lost.
            reason = str(e) or type(e).__name__
            logger.error(
                "Stage 4 produced no usable review: %s. No score was produced; "
                "this review cannot be used for a gate or a calibration.",
                reason,
            )
            self._record_scoring_failure(output_dir, e, reason, None, stage="review")
            raise ScoringFailedError(
                f"Stage 4 produced no usable review ({reason}). No score was "
                "produced, so this review is unusable for a gate or a calibration.",
            ) from e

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
            # This used to substitute a 5 on every dimension, calibrate it
            # and carry on -- including when the J1 guard refused to score
            # half a review -- so a failure came out as an ordinary report
            # scoring 5.0, which a gate then used as a real sample. There
            # is no score to report, so none is reported.
            reason = str(e) or type(e).__name__
            code = getattr(e, "code", None)
            code = code if isinstance(code, str) else None  # e.g. HTTPError.code is an int
            logger.error(
                "Stage 5 failed: %s. No score was produced; this review cannot "
                "be used for a gate or a calibration.",
                reason,
            )
            self._record_scoring_failure(output_dir, e, reason, code)
            raise ScoringFailedError(
                f"Stage 5 scoring failed ({reason}). No score was produced, so "
                "this review is unusable for a gate or a calibration; its text "
                f"is in {output_dir / 'review.md'}.",
                code=code,
            ) from e

        # A failure marker from an earlier run of this directory no longer
        # describes it.
        try:
            (output_dir / "scoring_failed.json").unlink(missing_ok=True)
        except OSError:
            pass
        return scores

    @staticmethod
    def _record_scoring_failure(
        output_dir: Path,
        exc: Exception,
        reason: str,
        code: Optional[str],
        stage: str = "scoring",
    ) -> None:
        """Leave a record of the failure where scores.json would have been.

        A scores.json from an earlier run of the same directory is
        removed: it scores a different review, and a later cached run
        would pair it with this one.
        """
        import json as _json
        from datetime import datetime, timezone

        stale = output_dir / "scores.json"
        try:
            if stale.exists():
                stale.unlink()
            (output_dir / "scoring_failed.json").write_text(
                _json.dumps(
                    {
                        "failed": True,
                        "stage": stage,
                        "reason": reason,
                        "error_type": type(exc).__name__,
                        "code": code,
                        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError as write_error:  # the raise that follows matters more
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


def main(argv: Optional[list[str]] = None) -> None:
    """Entry point for the lsar console script: ``lsar <paper.pdf> [--venue VENUE]``.

    The arguments are parsed before anything else happens, so ``--help``
    answers without a checkout or an API key.
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="lsar",
        description=(
            "Review one paper with LSAR and print its overall score and "
            "recommendation. Outputs go to outputs/<paper id>/ in the LSAR "
            "checkout. For --config, --output-dir or --force, use "
            "scripts/run_review.py in the checkout."
        ),
    )
    parser.add_argument("pdf", type=Path, help="the paper to review (PDF)")
    parser.add_argument(
        "--venue",
        default=None,
        help="venue key such as EDM, JEDM, JLA or AERA_OPEN, or 'auto' to "
        "detect it (default: auto)",
    )
    args = parser.parse_args(argv)
    pdf_path = args.pdf
    venue = args.venue

    from lsar.stage4_review_generation.reviewer import IncompleteReviewError
    from lsar.stage5_scoring import ScoringFailedError
    from lsar.utils.retry import ProviderRequestError, TruncatedResponseError

    # The console script is what a `pip install` user runs first, and its
    # likeliest failures (no checkout found, no key, a refused key, a
    # review that could not be scored or came back cut off) all carry a
    # message that says what to do. Print that, not a traceback.
    try:
        pipeline = LSARPipeline()
        _, report_json = pipeline.run(pdf_path, venue=venue)
    except (
        FileNotFoundError,
        ValueError,
        ProviderRequestError,
        ScoringFailedError,
        IncompleteReviewError,
        TruncatedResponseError,
    ) as exc:
        print(f"lsar: {exc}", file=sys.stderr)
        sys.exit(1)

    scores = report_json.get("scores", {})
    print(f"Overall score: {scores.get('overall_score', 'N/A')}")
    print(f"Recommendation: {scores.get('recommendation', 'N/A')}")
