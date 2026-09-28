# LSAR — Learning Science Auto-Reviewer

An automated, agentic paper reviewer for learning science venues. LSAR ingests an
academic PDF, identifies the target venue, retrieves related work, and produces a
structured, venue-specific review with dimensional scoring — and, where a
calibrated anchor corpus exists, an accept/reject threshold derived from papers
that venue actually published.

> **Version 0.4.** Twelve venues across conferences and journals, calibrated
> accept thresholds for four of them, and a set of deterministic guards added
> after a defect that had been silently inflating scores (see
> [Known issues](#known-issues-read-this-if-you-have-older-scores)).

## Supported venues

| Abbrev. | Full name | Type | Calibrated gate |
|---|---|---|---|
| **AIED** | International Conference on Artificial Intelligence in Education | Conference | — |
| **EDM** | International Conference on Educational Data Mining | Conference | **6.3** (P25, n=15) |
| **L@S** | ACM Conference on Learning at Scale | Conference | — |
| **LAK** | International Conference on Learning Analytics & Knowledge | Conference | — |
| **AERA Open** | AERA Open | Journal | **6.6** (P25, n=11) |
| **JEDM** | Journal of Educational Data Mining | Journal | **5.15** (P25, n=10) |
| **JLA** | Journal of Learning Analytics | Journal | **5.4** (P25, n=9) |
| **JEBS** | Journal of Educational and Behavioral Statistics | Journal | — |
| **JEM** | Journal of Educational Measurement | Journal | — |
| **JREE** | Journal of Research on Educational Effectiveness | Journal | — |
| **MBR** | Multivariate Behavioral Research | Journal | — |
| **Psychometrika** | Psychometrika | Journal | — |

## What a calibrated gate is, and what it is not

A raw LLM review score means very little on its own — nothing anchors "6.5" to
any real standard. LSAR calibrates by reviewing papers a venue **actually
published** and taking the 25th percentile of their scores. A submission scoring
below that sits below the weakest quartile of what that venue accepted.

The thresholds live in [`calibration/anchors_edm.yaml`](calibration/anchors_edm.yaml),
along with per-dimension cutoffs, the full score distributions, and the venue
weight vectors used. Three things to be honest about:

- **Single reviews are noisy.** Measured test–retest MAD is **1.9** across 4
  repeated pairs. For a borderline verdict, sample several reviews and take the
  median rather than trusting one draw.
- **The anchor corpora are small** (9–15 papers per venue). These are working
  thresholds, not population parameters.
- **A gate is not a verdict.** It says where a paper falls relative to a small
  sample of published work under one reviewer configuration. It is a triage
  signal for authors, not a decision.

Re-anchoring a journal that already has a block under `venues:` in
`anchors_edm.yaml` (JEDM, JLA, AERA Open) is three steps:

```bash
# 1. Fetch published papers from an OJS journal into Papers/anchors_jla/
python scripts/calibration_fetch_ojs.py \
    --base https://jla.example.org/index.php/JLA --slug jla --max 12

# 2. Review them; each writes outputs/jla_<id>_<timestamp>/scores.json
python scripts/batch_review.py Papers/anchors_jla/ --venue JLA

# 3. Compare the new P25 with the current one; add --write to apply it
python scripts/calibration_reanchor_venue.py JLA --since 20260925 \
    --reason "what changed since the last anchoring"
```

`calibration_reanchor_venue.py` uses the runs whose folder name starts with
the venue key in lower case (`jla`, `aera_open`) and is stamped on or after
`--since`, skips any review with no strengths or no weaknesses, and with
`--write` replaces `venues.<VENUE>` alone, keeping the old numbers under
`superseded:`. `--expect N` refuses a batch that does not have N anchors. It
refuses a venue with no block yet: calibrating a new venue is not scripted.
`calibration_fetch_jedm.py` and `calibration_fetch_aera_open.py` (ERIC) fetch
the JEDM and AERA Open corpora into `Papers/anchors_jedm/` and
`Papers/anchors_aera_open/`; `calibration_reanchor_venue.py` is also how the
AERA Open threshold was corrected after its review template changed.

The EDM conference gate is the file's top level and has its own loop:

```bash
# Papers/calibration_anchors/{full,short}/*.pdf plus manifest.csv
python scripts/calibration_fetch_anchors.py
python scripts/batch_review.py Papers/calibration_anchors/manifest.csv
python scripts/calibration_analyze.py
```

`calibration_analyze.py` takes no arguments. It reads
`Papers/calibration_anchors/manifest.csv` (columns `pdf_path` and `stratum`,
which is `full` or `short`; the P25 comes from the `full` rows), matches each
PDF to the `scores.json` under `outputs/` whose folder name contains the PDF's
file name without `.pdf`, and replaces the top-level EDM gate in
`anchors_edm.yaml`. The `venues:` block is kept as it was. The file is
tracked, so `git diff calibration/` shows what a run changed.

## Architecture

Six sequential stages; each writes to `outputs/{paper_id}/`, so a single stage can
be re-run without repeating the pipeline.

```
PDF ─► [1] Ingestion ─► [2] Venue ID ─► [3] Related Work ─► [4] Review ─► [5] Scoring ─► [6] Assembly ─► Report
        PDF→Markdown      classify        search+rank        generate      8 dimensions   MD+JSON+PDF
```

**Model tiering.** Stages differ in how much reasoning they need, and cost
follows. Ingestion, venue classification and related-work search default to a
cheap tier; **review generation and scoring are pinned to the stronger tier
because the calibration was measured with it** — changing those two invalidates
the thresholds above, and `config.yaml` logs a warning if you do.

## Setup

Requires Python >= 3.10.

```bash
pip install -r requirements.txt
cp .env.example .env          # then put your keys in .env, NOT in .env.example
```

`.env.example` is tracked by git; `.env` is not. Keep real keys in `.env`.

`pymupdf4llm` is pinned to 1.27.2.2, the PDF converter every calibration
anchor was reviewed with. The extracted text is what a review is built from,
so another converter version can shift scores relative to the calibrated gates.

LSAR runs from a clone: `config.yaml`, `venue_criteria/` and `calibration/`
live in the checkout, not in the Python package. For the `lsar` command as
well, install the clone in editable mode with `pip install -e .`. A regular
install (`pip install .` or `pip install git+https://github.com/cgpan/LSAR-public`)
copies only the code into site-packages, so it also needs `LSAR_HOME` set to
a clone:

```bash
export LSAR_HOME=/path/to/LSAR-public          # bash / zsh
```

```powershell
$env:LSAR_HOME = "C:\path\to\LSAR-public"     # PowerShell; setx LSAR_HOME ... keeps it
```

With the shipped `config.yaml`, `DEEPSEEK_API_KEY` is required: every stage
runs on DeepSeek, and review and scoring are pinned to `deepseek-v4-pro`
because the calibration was measured with it. Leave the keys you do not have
empty in `.env`; a service rejects a placeholder like any other bad key, and
LSAR treats a leftover `your-key-here` as unset. When the key is already in
the environment (for example, EDM-ARS loads its own `.env` and runs LSAR
in-process), LSAR needs no `.env` of its own.

| Variable | Used for |
|---|---|
| `DEEPSEEK_API_KEY` | **required** with the shipped config (provider `deepseek`) |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` | only if you change `llm.provider`, which also means changing every `llm.stage_models` entry and re-anchoring the calibration |
| `MINIMAX_API_KEY` | the MiniMax client; MiniMax was retired as LSAR's provider on 2026-07-03 |
| `TAVILY_API_KEY` | web search for related work (optional) |
| `SEMANTIC_SCHOLAR_API_KEY` | higher S2 rate limits (optional) |
| `LSAR_CONTACT` | contact string the AERA Open calibration fetcher sends to ERIC (optional) |

SerpAPI is not implemented: `search.web_search.provider: "serpapi"` skips web
search.

Edit `config.yaml` for provider, per-stage models, search settings, scoring
weights and output formats.

## Usage

```bash
# Single paper
python scripts/run_review.py paper.pdf --venue EDM

# Auto-detect the venue
python scripts/run_review.py paper.pdf --venue auto

# Every PDF in a directory
python scripts/batch_review.py ./papers/ --venue auto

# From a CSV manifest of `pdf_path,venue` rows
python scripts/batch_review.py manifest.csv

# After `pip install -e .`, the single-paper review as a command
lsar paper.pdf --venue EDM
```

Options for `run_review.py`: `--venue`, `--config`, `--output-dir`, `--force`
(ignore cached stage outputs), `-v/--verbose`. The `lsar` command takes only
the PDF and `--venue` (default `auto`), writes to `outputs/` in the checkout
like `run_review.py`, and prints the overall score and recommendation;
`lsar --help` shows this.

**Logging.** Progress goes to stdout at INFO. `LSAR_QUIET=1` keeps only
warnings and errors; `LSAR_LOG_LEVEL` (DEBUG, INFO, WARNING, ERROR) sets the
level outright and wins over everything else. `logging.file` in `config.yaml`
adds a log file; `logging.level` there is the weakest setting, used only when
neither variable is set and no host has chosen a level. A program that imports LSAR can
quiet or redirect all of it at once, since every LSAR logger hangs off one
`lsar` logger: `logging.getLogger("lsar").setLevel(logging.WARNING)`, or
`lsar.utils.logger.configure_logging(level="WARNING", console=False,
log_file=path)`.

## Output

Written to `outputs/{paper_id}/`:

| File | Contents |
|---|---|
| `paper.md` | the PDF converted to Markdown |
| `metadata.json` | title, authors, abstract as extracted |
| `venue_classification.json` | detected venue and confidence |
| `related_works.json` | retrieved papers with relevance scores, and `summary_health`: how many of the top papers got a real summary (`degraded` counts the failed and abstract-less ones) |
| `review.md` / `review.json` | the structured review |
| `scores.json` | per-dimension scores and overall recommendation |
| `scoring_failed.json` | instead of `scores.json` when no score could be produced |
| `LSAR_Review_Report.md` / `.json` | assembled report |
| `token_usage.json` | one row per LLM call: `timestamp` (UTC, when the answer arrived), `model`, `stage`, prompt / completion / cached / reasoning tokens and `outcome`, plus totals by model, stage and outcome. Written however the review ends; answers refused as empty or cut off are counted, because they were billed |

`outputs/` is gitignored. Reviewed papers and their extracted text stay on your
machine — do not commit them, since the extraction is a copy of someone else's
copyrighted work.

## Review dimensions

| # | Dimension | Weighted up for |
|---|---|---|
| 1 | Relevance | LAK |
| 2 | Novelty | AIED, EDM, JEDM |
| 3 | Theoretical / Conceptual Grounding | LAK, AIED Track 2 |
| 4 | Methodological Rigor | EDM, L@S, JEDM |
| 5 | Empirical Support / Results | EDM, L@S, JEDM |
| 6 | Significance & Impact | L@S, LAK |
| 7 | Ethics, Fairness & Equity | AIED Track 3, LAK, EDM |
| 8 | Clarity of Communication | all venues |

Journal venues use their own weight vectors; see `venue_criteria/*.yaml`.

## Known issues — read this if you have older scores

**J1 (fixed in 0.4.0): truncated reviews were scored as strong accepts.**
Roughly **21% of reviews** generated before this fix were cut off at the
Strengths/Weaknesses boundary, and the scorer read the missing critique as
nothing-to-criticise — inflating those scores by about **+0.83**. If you have
LSAR scores from v0.3.0 or earlier, check the review body for completeness before
relying on them; a suspiciously high score on a short review is the signature.
Write-up: [`docs/j1_truncated_review_defect.md`](docs/j1_truncated_review_defect.md).

Now guarded three ways: the LLM client raises on a truncated or empty response,
the reviewer rejects a review missing required sections, and the scorer refuses to
score one.

**Scoring failures became 5.0 reviews (fixed in 0.4.1).** When Stage 5
failed, including when the scorer refused a half review, the pipeline filled in
a 5 on every dimension and reported an ordinary-looking 5.0. Now nothing is
scored: `LSARPipeline.run` raises `ScoringFailedError`, and `scoring_failed.json`
sits where `scores.json` would be. A review that Stage 4 refuses, because it was
cut off or has no weaknesses, ends the same way. A stored score whose dimensions all read
"Default score (scoring failed)" is one of these and carries no information.

**Related-work summaries mostly failed on DeepSeek (fixed in 0.4.1).** Stages 1-3
ran with DeepSeek's thinking on, and the reasoning spent the summarizer's 512-token
budget before it answered: in six gate reviews from August, 18 of 30 summary slots
came back empty or cut off, and the review prompt got the error text in their place.
Stages 1-3 now run with thinking off, the summarizer has 1024 tokens, and
`related_works.json` and the report's `related_work.summary_health` say how many
summaries were real. The review and scoring requests are unchanged.

**I4: the AERA Open threshold moved from 7.3 to 6.6** once anchors were reviewed
under a venue-appropriate template instead of the conference one. Any AERA Open
gate result from before that re-anchor used the wrong threshold.
Write-up: [`docs/i4_aera_open_reanchor.md`](docs/i4_aera_open_reanchor.md).

## Development

```bash
pip install -r requirements-dev.txt     # runtime deps + pytest, ruff
pytest tests/ -q
ruff check lsar/ tests/
python scripts/audit_public_paths.py    # pre-publication hygiene gate
```

`audit_public_paths.py` scans tracked files for credentials, machine-specific
paths and personal identifiers, and exits non-zero on a finding. `--history`
scans every blob in git history, because sanitising a file at HEAD does not
unpublish what an older commit still serves. Run it before any push.

## Companion project

[EDM-ARS](https://github.com/cgpan/edm-ars-public) generates educational data
mining papers end to end. LSAR reviews them, which closes a generate-then-review
loop: EDM-ARS can gate its own output on an LSAR score before a human ever reads
it. The two are independent — neither requires the other.

To use LSAR as EDM-ARS's review gate, EDM-ARS imports it in-process from a
clone, so LSAR's dependencies must be installed into EDM-ARS's environment:

```bash
git clone https://github.com/cgpan/LSAR-public
pip install -r LSAR-public/requirements.txt     # inside EDM-ARS's venv
export LSAR_HOME="$PWD/LSAR-public"            # PowerShell: $env:LSAR_HOME = "$PWD\LSAR-public"
```

The `DEEPSEEK_API_KEY` that EDM-ARS loads is shared, so LSAR needs no `.env`
of its own. EDM-ARS (its `fix/released-issues` branch and later) writes LSAR's
progress lines to `lsar_review/cycle_N/lsar.log` in the run's output folder
and keeps only LSAR's warnings and errors on its console. `LSAR_QUIET=1` is
for an older EDM-ARS that prints everything: it raises the level of LSAR's
loggers, not of the console, so under a newer EDM-ARS it also empties that
`lsar.log` of everything but warnings and errors.

When a review comes back cut off or without weaknesses, or cannot be scored,
the pipeline raises `ScoringFailedError` rather than returning a report, and
the gate receives no result for that review.

## Disclaimer

LSAR gives authors rapid, structured feedback. It is **not** a substitute for
human peer review, and it should not be used to make acceptance decisions. Its
scores carry real measurement noise (MAD 1.9), its calibration rests on small
anchor samples, and it has had at least one defect that silently inflated scores
for months. Treat its output as a fast second opinion.

## Credits and citation

Developed **in collaboration with [Claude Code](https://claude.com/claude-code)**,
Anthropic's agentic coding tool, which contributed to the architecture,
implementation, calibration tooling and verification layers.

For methodology and system design, see the technical report:

> **EDM-ARS: An Automated Research System for Educational Data Mining.**
> <https://arxiv.org/pdf/2603.18273>

## License

MIT — see [LICENSE](LICENSE).
