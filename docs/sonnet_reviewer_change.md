# Reviewer independence: LSAR on Claude Sonnet 5.5 (change note)

**Status:** client compliance lands first; routing and recalibration follow.

## Why

The same model family wrote the paper and reviewed it (DeepSeek as Writer, as
Critic, and as LSAR's reviewer). Scores run lenient under that condition, and
every calibrated threshold in `calibration/anchors_edm.yaml` was computed from
reviews generated and scored by `deepseek-v4-pro`.

Changing the reviewer model invalidates those thresholds — LSAR's own README
says so, and `check_calibration_pin` warns about it — so this is a separate,
documented change that keeps the old thresholds in place and labels results
advisory until the anchor corpora are re-reviewed.

## What changed here (2026-10-31)

`lsar/utils/llm_client.py`:

* **No sampling temperature is sent to the current Anthropic generation.**
  Sonnet 5.5 rejects a non-default temperature, and API version 2026-10-21
  rejects the field outright, so `AnthropicClient.generate` omits
  `temperature` for the `claude-sonnet-5` / `claude-opus-5` /
  `claude-fable-5` / `claude-haiku-5` families and keeps sending it
  elsewhere. `rejects_temperature(model)` is the predicate.
* **A refusal is not a review.** `stop_reason == "refusal"` logs at ERROR and
  returns empty text, which the reviewer's own health check already treats as
  a broken review rather than a score.
* **The answering model is recorded.** `last_response_model` carries
  `response.model`; a server-side fallback logs a warning and the usage row is
  priced against the model that actually answered, so a fallback cannot be
  attributed to the configured model.
* Truncation (`max_tokens`) and empty answers still raise
  `TruncatedResponseError` (the J1 fix), checked after the refusal path.

Tests: `tests/test_llm_client_compliance.py` (20 tests).

## What is NOT done, and why

1. **Routing review + scoring to Sonnet.** `create_llm_client` resolves a
   *model* per stage but the *provider* is global (`llm.provider`). Keeping
   ingestion / venue classification / related work on DeepSeek while the
   review and scoring stages run on Anthropic needs per-stage provider
   resolution — the next commit, and a small one.
2. **Recalibration.** Re-score the settled anchors (EDM 15, AERA_OPEN 11,
   JEDM 10, JLA 9) median-of-3 on Sonnet and recompute P25, keeping the old
   thresholds beside the new. **Blocked:** the public mirror ships the anchor
   scores but not the anchor PDFs.
3. **Structured outputs.** The JSON path currently instructs the model and
   parses; `output_config.format` is the better mechanism and is not used yet.

## Until then

Every score produced under a non-pinned model is **advisory**. No threshold in
`calibration/` has been changed.

## Cost (not yet spent)

≈$0.35–0.40 per review-plus-score at $2/$10 per Mtok (~45k in / ~15k out);
median-of-3 ≈$1 per paper; the 45-anchor re-anchor ≈$50 (≈$25 via Batches).


## Update (2026-10-31, second commit): per-stage provider routing

\`create_llm_client\` resolved a *model* per stage but the *provider* was global,
so switching the review stage to Claude also switched ingestion, venue
classification and related work — the cheap stages the brief says may stay on
DeepSeek.

\`resolve_stage_provider(config, stage)\` reads \`llm.stage_providers[<stage>]\` and
falls back to \`llm.provider\`. The pipeline's per-stage client cache is now keyed
by \`(provider, model)\` rather than model alone: two stages configured with the
same model string on different providers were silently sharing one client.

\`config.yaml\` documents the switch as a commented example and keeps the
shipped behaviour unchanged. The calibration pin still warns, and its warning
is the point: routing review or scoring off \`deepseek-v4-pro\` invalidates every
threshold until the anchors are re-reviewed.

Tests: \`tests/test_stage_provider.py\` (9). LSAR suite: 285 passed.

## Update (2026-10-31, third commit): the reviewer model is recorded

The brief requires the reviewer model ID in every scores file. \`reviewer_record(config)\`
(pure, in \`lsar/pipeline.py\`) records the review and scoring models, their
providers, the calibration pin, and \`thresholds_valid\` — false as soon as either
stage runs off \`deepseek-v4-pro\`. When it is false the report also carries
\`advisory: true\` and a note saying the scores are advisory until the anchors are
re-reviewed.

The report is rewritten to \`LSAR_Review_Report.json\` with that block, so the
consumer (EDM-ARS's gate) and any audit of a score can see which model produced
it without reading a log.

Tests: \`tests/test_reviewer_record.py\` (5). Suite: 290 passed.

## Update (2026-10-31, fourth commit): the methods-paper rubric

Brief section 8: "The current MBR, JEBS and Psychometrika criteria are
uncalibrated. Build a methods-paper rubric covering correctness of theory,
identification, simulation design, neutrality of comparisons, practical guidance
and reproducibility. Write a calibration plan that includes negative anchors and
human ratings."

\`venue_criteria/methods_paper_rubric.yaml\` is that rubric — six weighted
dimensions, three anchor bands each, and a \`fail_if\` list per dimension (a
theorem without a proof, an identification argument that never touches the
estimand, a protocol edited after the first result, a comparison that omits the
condition where the baseline wins, a recommendation that requires the truth, a
simulation that cannot be re-run).

It is deliberately **separate** from the eight generic dimensions: a methods
paper is judged on whether the result is correct and the comparison is fair, not
on whether it reads as an exciting applied finding.

It declares itself \`status: uncalibrated\` and its plan \`status: not_started\`,
and the plan refuses two things explicitly: reusing the DeepSeek-calibrated P25
thresholds, and tuning EDM-ARS prompts against the rubric. It requires positive
**and negative** anchors and at least two human raters with agreement reported,
because an anchor set of accepted papers only cannot tell a good methods paper
from a bad one that happened to be published.

Tests: \`tests/test_methods_rubric.py\` (10). Suite: 300 passed.

## 2026-10-31: the switch is ON, and here is what one anchor costs

Brief section 5 requires the reviewer and the scorer to run on a different model
family from the generator. EDM-ARS generates on DeepSeek; LSAR therefore reviews
and scores on Claude. The code for this landed earlier (per-stage provider,
refusal handling, answering-model record); today it was switched on:

    llm:
      stage_models:
        review: "claude-sonnet-5-5"
        scoring: "claude-sonnet-5-5"
      stage_providers:
        review: "anthropic"
        scoring: "anthropic"

**Every calibrated threshold in calibration/ is now invalid** and every score is
ADVISORY until the anchors are re-reviewed under these conditions. That is the
intended consequence, not an accident: a threshold is only meaningful against
anchors reviewed by the same reviewer.

### Measured cost of one anchor

First anchor through the switched pipeline
(JEDM/01 Generalizability and Transferability of Course Workload Models):

| | |
|---|---|
| review + scoring calls | 2, on claude-sonnet-5-5 |
| tokens | 24,628 prompt / 10,160 completion |
| **cost** | **~$0.23** |
| **wall clock** | **~5 minutes** |
| overall score | 6.1 |
| cheap stages | 9 calls on deepseek-v4-flash, unchanged |

So the 30 anchors needed for JEDM + JLA + AERA_OPEN cost about **$7** and 2.5
hours; all 80 cost about **$18** and 6.5 hours.

### A gap this exposed

    [WARNING] stage4.prompt_builder: No review template for venue JEDM;
    falling back to edm_template.md

JEDM (and, by inspection, the other journal venues) has no review template.
Reviewing JEDM anchors through the EDM conference template measures the wrong
thing: a methods journal expects depth over novelty, and the EDM template asks
for neither. Re-anchoring JEDM before writing that template would bake the
mismatch into a threshold. Templates first, then anchors.
