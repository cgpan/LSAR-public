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
