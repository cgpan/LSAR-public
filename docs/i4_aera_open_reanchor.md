# I4 — AERA Open review template, and the re-anchor it forced

**2026-08-07.** AERA Open's calibrated gate moves **P25 7.3 → 6.6**
(median 7.9 → 7.0), computed from the same 11 anchors re-reviewed under
corrected conditions.

## Why a template change required a re-anchor

`prompt_builder._get_template_name` had no AERA_OPEN entry, so stage 4
fell back to `edm_template.md` and assessed venue fit against the **EDM
conference call for papers**. `_get_scoring_anchors` fell back the same
way, so manuscripts were scored against "SCORING ANCHORS FOR EDM". The
symptom in the artifacts: anchor reviews mentioned EDM 23 times and AERA
3 times, and the routed live run's review said the paper would "align
well with EDM's topics of interest" — about a submission to a SAGE
education-policy journal.

The 11-anchor calibration had been computed under that same fallback, so
it was internally consistent, which is exactly why nothing failed
loudly. A calibrated threshold is only comparable to scores produced
under the same prompt. Fixing the template without re-anchoring would
have left a 7.3 bar measured on one instrument applied to scores from
another.

## What actually shipped in the bundle

1. `templates/aera_open_template.md` — journal framing: identification
   assumptions stated/defended/probed, depth over novelty-salesmanship,
   robustness expected not optional, claims sized to evidence, the "so
   what" test for a policy readership, complex-sample handling.
2. `_get_scoring_anchors["AERA_OPEN"]` — venue score bands.
3. A **per-venue** calibration note. The first draft swapped the note
   for every journal, which would have silently invalidated JEDM (5.15)
   and JLA (5.4) — venues that are NOT being re-anchored. It is now
   `NEUTRAL_NOTE_VENUES = {AERA_OPEN}`, everything else keeps the legacy
   string byte-identical.
4. The neutral note is also deliberately **non-circular**. An earlier
   wording told the reviewer to "calibrate to what a published {venue}
   paper actually looks like" — circular when the papers being scored
   ARE that venue's published anchors, inflating the very distribution
   the batch measures. It now says nothing about thresholds at all.
5. `_get_template_name` logs a WARNING on every fallback, so this class
   of defect cannot hide again.

## The confound that had to be fixed first

The first re-anchor batch was aborted after 4 papers: 3 of 4 reviews
came back degenerate (one 0 bytes, scored 7.4 "Accept"). That was
**J1** — see `j1_truncated_review_defect.md`. Reviews were being cut off
at the Strengths/Weaknesses boundary and scored on praise alone.

So the corrected batch changed **two** things at once versus the 2026-07
baseline: venue-appropriate framing AND complete reviews (max_tokens
4096 → 16384, truncation now raises). The delta below is the joint
effect, and is reported as such. That is the correct basis for a gate:
it must be measured under the conditions manuscripts will actually face.

## Result (11 paired anchors, all healthy in the new batch)

| paper | old | new | delta | old s/w/KB | new s/w/KB |
|---|---|---|---|---|---|
| EJ1494590 | 6.8 | 6.8 | +0.0 | 5/5 9K | 5/5 15K |
| EJ1494592 | 7.7 | 6.1 | −1.6 | 5/5 16K | 5/5 17K |
| EJ1494702 | 8.1 | 7.1 | −1.0 | 4/4 12K | 5/4 15K |
| EJ1494732 | 7.9 | 7.7 | −0.2 | 5/**1** 4K | 5/4 18K |
| EJ1494738 | 7.1 | 6.7 | −0.4 | 4/5 13K | 5/5 16K |
| EJ1494742 | 8.5 | 6.5 | −2.0 | 4/5 13K | 5/5 17K |
| EJ1494743 | 8.6 | 7.8 | −0.8 | 4/3 9K | 5/4 20K |
| EJ1494745 | 7.9 | 7.3 | −0.6 | 5/4 13K | 5/5 17K |
| EJ1494747 | 7.5 | 7.1 | — | **0/0 0K** | 5/5 20K |
| EJ1494748 | 8.2 | 7.0 | −1.2 | 5/4 6K | 5/5 15K |
| EJ1494749 | 7.0 | 5.8 | −1.2 | 4/5 14K | 4/5 17K |

- **paired mean −0.90**, median −0.90
- **direction 0 up / 9 down / 1 unchanged** — not one paper scored
  higher
- **mean/se −4.54**, far past the ~2.2 that separates a systematic shift
  from the reviewer's known test-retest noise (MAD 1.9)
- EJ1494747 excluded from the statistics: its old review was the
  468-byte degenerate one. Averaging it in would measure J1, not I4.
- EJ1494732 flagged THIN (one weakness in 4.4 KB). Sensitivity excluding
  it: **−0.98 (n=9)**. Reported both ways; the exclusion rule was fixed
  before the batch ran.
- **No discrimination collapse**: new sd 0.64 vs old 0.63, zero tied
  scores vs one. The distribution shifted down, it did not compress.

Recommendation labels moved with the scores: Strong Accept → Weak
Accept, Accept → Weak Accept, Weak Accept → Borderline.

## Reading the new number honestly

**6.6 is not a lowered standard.** The anchors and any submitted
manuscript are now scored on the same corrected instrument, so "looks
like a published AERA Open paper" means what it always meant. The old
7.3 was reading high because truncated reviews discarded their
criticism before scoring.

One consequence worth stating: at 6.6, AERA Open sits only marginally
above EDM's 6.3 rather than a full point clear of it. It is no longer
dramatically the strictest gate in the system. That is a fairer picture
of the venue, but it does soften the "hardest target" framing that sat
behind the Option C dual-target routing decision.

## Integrity of the write

`scripts/calibration_reanchor_venue.py` replaces ONE `venues.<VENUE>`
block (`calibration_analyze.py` rewrites the whole file and is
EDM-conference-specific). Verified after the write: EDM 6.3, JEDM 5.15,
JLA 5.4 unchanged; the prior 7.3 preserved in a `superseded` history
entry with its rationale; the excluded corrupt anchor (EJ1494736) still
recorded. EDM-ARS resolves the venue-anchored threshold as 6.6 with
advisory mode off.

## Still open

`I4b`: **JEDM and JLA have the same template defect** — both are
calibrated on the EDM-conference fallback. Fixing either template
requires re-reviewing that venue's 10 anchors and recomputing its P25.
User-gated on cost. Do not fix a template alone.
