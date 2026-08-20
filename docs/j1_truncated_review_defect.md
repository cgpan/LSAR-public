# J1 — empty and truncated reviews were scored as Accept

**Found 2026-08-07** by adversarial review of the I4 AERA_OPEN template
bundle, while re-anchoring that venue. Not found by any test: the suite
was green throughout, and one existing test actively asserted the
defective behavior.

## The defect

`DimensionalScorer` builds its scoring prompt from
`review.strengths[:5]` and `review.weaknesses[:5]` **and nothing else**.
A review that lost its weaknesses is therefore scored on its praise
alone. Four things had to line up, and did:

1. **Every LLM client swallowed partial responses.** `OpenAIClient.generate`
   returned `response.choices[0].message.content or ""`; `finish_reason`
   was never inspected. The Anthropic and MiniMax clients likewise never
   checked `stop_reason`. An empty response and a token-capped response
   were both returned as valid review text.
2. **`llm.max_tokens` was 4096** — below what the review templates ask
   for (the EDM template requests "200-500 words of detailed feedback
   per dimension" across 8 dimensions), and a reasoning model spends
   part of that budget before emitting any review.
3. **`OUTPUT_FORMAT` orders Strengths (section 3) before Weaknesses
   (section 4).** So truncation did not remove a random slice — it
   removed the critical half, every time.
4. **Nothing validated the parsed review** before it was scored.

## Measured impact

Across all 57 historical LSAR runs with scores on disk:

- **12 runs (21%) are degenerate** — zero strengths or zero weaknesses.
- Degenerate runs average **7.11** vs **6.28** for healthy runs:
  **+0.83**.

Confirmed shapes (not a parser bug — the reviews genuinely stop):

| run | review size | parsed | score |
|---|---|---|---|
| `aera_open_ej1494592_20260807` | 0 B | 0 strengths, 0 weaknesses | **7.4 "Accept"** |
| `jla_8725_20260710` | 0 B | 0 / 0 | 6.1 |
| `jla_9141_20260710` | 3,473 B, ends inside `## 3. Strengths` | 2 / 0 | 7.7 |
| `jedm_1008_20260710` | 3,431 B, same cut point | 1 / 0 | 6.5 |

### Where it reached

- **JLA anchors: 5 of 9** scored runs degenerate.
- **JEDM anchors: 1 of 13.**
- **AERA_OPEN anchors: 1 of 12.**
- **`cycle_102` of the audited routed run** — the exact sample whose
  7.5 the review gate took as its median — had 0 strengths and
  0 weaknesses. That is an independent third reason the run's gate pass
  was invalid, on top of the fabricated numbers and the missing
  UNVERIFIED block.

### What it did NOT do

Recomputing each venue's gate with degenerate runs removed:

| venue | published P25 | healthy-only P25 | shift |
|---|---|---|---|
| JEDM | 5.00 | 4.92 | −0.08 |
| JLA | 5.40 | 5.28 | −0.12 |
| AERA_OPEN | 7.40 | 7.40 | 0.00 |

**The published thresholds are approximately unharmed.** Degenerate
reviews score high, and P25 is a lower-tail statistic, so inflated
scores sit above the gate and drop out almost without moving it. The
damage is per-decision, not aggregate: any individual paper could pass
on an empty review, and one did.

## The fix (five independent layers)

1. `lsar/utils/llm_client.py` — `_guard_response()` raises
   `TruncatedResponseError` on empty text or on a truncating
   stop/finish reason, for **all three** clients (OpenAI-compatible,
   Anthropic, MiniMax).
2. `lsar/utils/retry.py` — `TruncatedResponseError` is in the default
   retryable set, so a transient cut-off retries before failing.
3. `config.yaml` — `llm.max_tokens` 4096 → 16384.
4. `lsar/stage4_review_generation/reviewer.py` — `IncompleteReviewError`
   when a parsed review has no strengths, no weaknesses, or no text.
5. `lsar/stage5_scoring/dimensional_scorer.py` — refuses to score a
   review missing either list (backstop for any other caller).

Plus `scripts/calibration_reanchor_venue.py::review_health_problem()`:
a degenerate run can no longer enter an anchor set, since an anchor set
is a measuring instrument and one bad review moves the gate for every
future paper.

## Lesson

The existing test `test_score_clamps_values` passed a bare
`ReviewOutput()` — it asserted that scoring an **empty review** works.
The defect was encoded in the suite as the contract. A green suite said
nothing about whether the reviewer was reviewing anything.
