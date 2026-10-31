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
)
from lsar.utils.llm_client import (
    CALIBRATION_PINNED_MODEL,
    check_calibration_pin,
    create_llm_client,
    resolve_stage_model,
    resolve_stage_provider,
)
from lsar.utils.logger import get_logger
from lsar.utils.search_client import UnifiedSearchClient

logger = get_logger("lsar.pipeline")


def reviewer_record(config: dict) -> dict:
    """Which models produced this review, and whether the threshold applies.

    Pure, so the record can be tested without running six stages. A threshold
    calibrated on one model's reviews is not valid for another model's, and the
    brief requires the reviewer model ID in every scores file.
    """
    review_model = resolve_stage_model(config, "review")
    scoring_model = resolve_stage_model(config, "scoring")
    valid = (
        review_model == CALIBRATION_PINNED_MODEL
        and scoring_model == CALIBRATION_PINNED_MODEL
    )
    record = {
        "review_model": review_model,
        "scoring_model": scoring_model,
        "review_provider": resolve_stage_provider(config, "review"),
        "scoring_provider": resolve_stage_provider(config, "scoring"),
        "calibration_pin": CALIBRATION_PINNED_MODEL,
        "thresholds_valid": valid,
    }
    if not valid:
        record["advisory"] = True
        record["note"] = (
            "The venue threshold was calibrated on "
            + CALIBRATION_PINNED_MODEL
            + "; this review used "
            + review_model
            + " / "
            + scoring_model
            + ". Scores are ADVISORY until the anchor corpora are re-reviewed "
            "with the new model."
        )
    return record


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
        """Return the LLM client for a pipeline stage (tier-aware)."""
        model = resolve_stage_model(self.config, stage)
        provider = resolve_stage_provider(self.config, stage)
        check_calibration_pin(stage, model)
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

        # Stage 1: Ingestion
        logger.info("Stage 1: PDF Ingestion")
        markdown_text, metadata = self._run_or_load_stage1(pdf_path, output_dir, force)

        # Stage 2: Venue Classification
        logger.info("Stage 2: Venue Classification")
        venue_result = self._run_or_load_stage2(markdown_text, metadata, venue, output_dir, force)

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

        # Stage 6: Report Assembly
        logger.info("Stage 6: Report Assembly")
        report_md, report_json = self._run_stage6(
            metadata, venue_result, related_work, review, scores, output_dir
        )

        # Record WHICH model produced this review and whether the venue's
        # threshold still applies to it (brief section 5).
        try:
            report_json["reviewer"] = reviewer_record(self.config)
            (Path(output_dir) / "LSAR_Review_Report.json").write_text(
                json.dumps(report_json, indent=2, default=str), encoding="utf-8"
            )
        except Exception as exc:  # noqa: BLE001 - never lose the report
            logger.warning("Could not record the reviewer model: %s", exc)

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
                "calls": calls,
                "note": (
                    "MEASURED provider usage for one LSAR review. Prompt and "
                    "completion are separate because they price differently."
                ),
            }
            for c in calls:
                m = payload["by_model"].setdefault(
                    c["model"], {"n_calls": 0, "prompt_tokens": 0,
                                 "completion_tokens": 0}
                )
                m["n_calls"] += 1
                m["prompt_tokens"] += c["prompt_tokens"]
                m["completion_tokens"] += c["completion_tokens"]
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

        try:
            from lsar.stage5_scoring import run_stage5

            return run_stage5(
                markdown_text,
                metadata,
                venue,
                review,
                output_dir,
                self.config,
                self._stage_client("scoring"),
            )
        except Exception as e:
            logger.error("Stage 5 failed: %s. Using default scores.", e)
            from lsar.stage5_scoring.dimensional_scorer import DimensionalScorer

            scorer = DimensionalScorer(self._stage_client("scoring"), self.config)
            default_dims = scorer._default_scores()
            from lsar.stage5_scoring.score_calibrator import ScoreCalibrator

            calibrator = ScoreCalibrator(self.config)
            return calibrator.calibrate(default_dims, venue.venue)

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

    pipeline = LSARPipeline()
    pipeline.run(pdf_path, venue=venue)
