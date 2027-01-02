# QMAR — Quantitative Methods Auto-Reviewer (`v2.1.2`)

**QMAR (`v2.1.2`)** — upgraded and rebranded from **LSAR (`v0.4`, Learning Science Auto-Reviewer)** — is a strict, non-Goodhartable, specificity-calibrated external gatekeeper for **both human-authored and AI-generated quantitative research papers** across **3 tracks** (`empirical`, `methodology`, `meta_analysis`) and **20 target journals** (+ 3 legacy conferences = **23 venues total**).

> **Backwards compatibility preserved:** All legacy `lsar` Python imports (`from lsar.pipeline import LSARPipeline`), `lsar` CLI scripts, `config.yaml`, `calibration/anchors_edm.yaml`, and `QMAR_HOME -> QMARS_LSAR_HOME -> LSAR_HOME` environment variables continue working without modification. One thing changed in `v2.1.1`: if scoring fails, the `lsar` pipeline raises `ScoringFailedError` and writes `scoring_failed.json`. Before, it reported 5 out of 10 on every dimension.

---

## Five-Gate Non-Compensatory Architecture

Raw numeric LLM review averages are vulnerable to compensatory averaging (where fluent prose masks fatal methodological flaws, unverified displayed numbers, or citation stuffing). QMAR `v2.1.2` replaces one-sided numeric averaging with a **fail-closed Five-Gate pipeline**:

```
PDF ─► [Gate 1] $0.00 Forensic Pre-Gate ─► [Gate 2] Blind De-Fingerprinter ─► [Gate 3] Sequential Multi-Persona Panel ─► [Gate 4] Non-Compensatory Editorial Veto ─► [Gate 5] Two-Sided MFRM Credible Lower Bound ─► QMAR_Gate_Report.{json,md}
```

1. **Gate 1 — `$0.00` Deterministic Anti-AI-Slop Forensic Pre-Gate (`qmar/forensics/`):**
   - *Internal Statistical & Arithmetic Consistency (`stat_consistency.py`):* Recalculates the $t$, $F$, $z$ and $\chi^2$ tests and 95% confidence intervals written out in the text, and checks PRISMA 2020 stage conservation and Abstract-vs-Body headline estimate drift. Numbers spread over table columns aren't recalculated. A confidence interval that excludes its own estimate rejects the paper if it stands in the abstract or if there are several. Everything before the introduction counts as the abstract, or the first 5,000 characters if there is no such heading. A single one elsewhere is a warning for the referees, because published articles have such misprints too.
   - *Citation Existence, Entailment & Anti-Padding (`citation_entailment.py`):* Looks up as many as 15 DOIs per paper in Crossref and the global `doi.org` Handle Registry (supporting DataCite/OSF/Zenodo/CRAN/arXiv DOIs), compares each registered title with the reference, and checks for retractions. If a DOI doesn't exist, it searches Crossref for the work. A work with the same title and first author means that the DOI is misprinted, which is only a warning. A paper counts as having invented references if at least two works can't be found either way and they make up at least 20% of a sample of four or more DOIs. If Crossref refuses the search, the report says so and the paper isn't rejected for it. The module also scores paragraph-to-bibliography topical entailment to catch peripheral citation stuffing, and it warns about lists with many uncited works (a meta-analysis may list studies that it doesn't cite). References without a DOI are not looked up.
   - *Drafting Artifact & Redundancy Scanner (`artifact_scanner.py`):* Detects cross-section 6-gram boilerplate repetition in the main text (appendices, captions and the notes under tables may repeat it), unresolved placeholders, duplicate LaTeX labels, confirmatory-vs-exploratory self-contradictions, and self-reported unverified computations.
   - *Optional Replication Replay (`replication_replay.py`):* Re-runs `replication_package/` scripts in a temporary copy of the folder when provided and diffs reproduced estimates against manuscript prose/tables. This is not a security sandbox: the scripts run with your user rights, so only replay packages you trust.
   - *Status:* `CLEAN` means the checks ran and found nothing. If the references can't be read, print no DOIs, or can't be looked up, or if most reported statistics can't be recalculated, the status is `INCOMPLETE` and the report names what was not checked. `INCOMPLETE` does not block a pass by itself, but the pass is labelled.
2. **Gate 2 — Blind Format-De-Fingerprinting Normalizer (`defingerprinter.py`):**
   - Strips generator watermarks, institutional repository cover sheets, publisher mastheads, running heads, emails, ORCIDs, and funding disclosures, and gives human published papers, preprints, and AI-generated manuscripts the same Markdown format before Gate 3 (`MAX_BLINDED_CHARS = 280,000`).
   - Blinding is best effort. Author names, the paper's own DOI, and journal names can remain in the text, and a referee model may recognise a published paper.
3. **Gate 3 — Sequential Multi-Persona Adversarial Referee Panel (`qmar/panel.py`, `qmar/rubrics.py`):**
   - Defaults to `$0.00` subscription-authenticated **Claude Code CLI** (`CLAUDE_BACKEND=cli`, exact `claude-sonnet-5-6` primary judge and `claude-haiku-5-5` auxiliary classifier, `CLAUDE_CLI_MAX_CONCURRENCY=1`, `CLAUDE_ALLOW_PAID_FALLBACK=false`) with `k=3` orthogonal referee personas (adaptive escalation to `k=5` in borderline intervals). Opt-in `--panel cross-family` gives the third referee to a second provider (DeepSeek by default); it needs that provider's API key, is billed, and was not part of the calibration.
   - If a referee's answer lacks the verdict, the summary, the strengths, the weaknesses, the list of blocking defects, or any of the eight scores, QMAR asks once more. If the second answer is incomplete too, the review ends without a report. Nothing is filled in. An earlier report in the same folder is renamed to `older_…`.
   - A paper stopped at Gate 1 gets no score, because no referee reads it. The JSON report then says `"scored_by_referees": false`, and its `overall_score` is only a placeholder.
4. **Gate 4 — Fail-Closed Non-Compensatory Editorial Veto (`qmar/veto.py`):**
   - Requires `forensics.status != "HARD_FAIL"`, prose-reconciled categorical verdicts with `>= 2/3` `ACCEPT` or `MINOR_REVISION`, **zero** consensus `FATAL` blocking defects, and every non-compensatory core dimension median clearing the venue floor (`6.5` on flagship journals, `6.0` on specialty journals, `5.5` on conferences).
5. **Gate 5 — Two-Sided Contrastive Many-Facet Rasch (`MFRM`) Calibration (`qmar/calibration/mfrm.py`):**
   - Separates latent paper quality $\theta_i$ from judge leniency $\gamma_m$, referee persona severity $\rho_r$, and track dimension difficulty $\delta_d$, requiring the **one-sided 90% posterior credible lower bound** $\theta_{i,\text{lower90}} \ge \tau_v = \max(P_{50}(\text{Published}_v),\; \tau_{\text{FPR}\le 0.05}(\text{Negatives}_v))$.

---

## Supported Venues (20 QMARS Journals + 3 Legacy Conferences)

Wave-1 two-sided MFRM empirical calibration (`60` anchors = `6` published OA positives + `4` contrast manuscripts per venue: `N-A` one unpublished manuscript, identity withheld; `N-B` two published papers with planted fatal flaws; `N-C` one generated decoy; [`calibration/anchors_qmar_v2.yaml`](calibration/anchors_qmar_v2.yaml)). In the table, "Hard-Neg FPR" is the share of those four that cleared the cutoff:

| Venue Key | Full Journal / Conference Name | Default Track | Tier / Floor | QMAR v2 Two-Sided MFRM Gate (`tau_v`) | ROC AUC | Hard-Neg FPR |
|---|---|---|---|---|---|---|
| `PSYCHOLOGICAL_BULLETIN` | *Psychological Bulletin* | `meta_analysis` | Flagship (`6.5`) | **`5.483`** (`n=6+4`) | `0.9583` | `0.0%` |
| `REVIEW_OF_EDUCATIONAL_RESEARCH` | *Review of Educational Research* | `meta_analysis` | Flagship (`6.5`) | **`5.162`** (`n=6+4`) | `1.0000` | `0.0%` |
| `RESEARCH_SYNTHESIS_METHODS` | *Research Synthesis Methods* | `methodology` / `meta_analysis` | Flagship (`6.5`) | **`5.077`** (`n=6+4`) | `0.9167` | `0.0%` |
| `PSYCHOLOGICAL_METHODS` | *Psychological Methods* | `methodology` | Flagship (`6.5`) | **`5.446`** (`n=6+4`) | `1.0000` | `0.0%` |
| `JEBS` | *Journal of Educational and Behavioral Statistics* | `methodology` / `empirical` | Flagship (`6.5`) | **`4.733`** (`n=6+4`) | `1.0000` | `0.0%` |
| `AERA_OPEN` | *AERA Open* | `empirical` | Specialty (`6.0`) | **`5.665`** (`n=6+4`) | `1.0000` | `0.0%` |
| `PSYCHOMETRIKA` | *Psychometrika* | `methodology` | Flagship (`6.5`) | Advisory (Wave-2 pending) | — | — |
| `STATISTICS_IN_MEDICINE` | *Statistics in Medicine* | `methodology` | Flagship (`6.5`) | Advisory (Wave-2 pending) | — | — |
| `MBR` | *Multivariate Behavioral Research* | `methodology` | Specialty (`6.0`) | Advisory (Wave-2 pending) | — | — |
| `BRM` | *Behavior Research Methods* | `methodology` / `empirical` | Specialty (`6.0`) | Advisory (Wave-2 pending) | — | — |
| `BIOMETRICAL_JOURNAL` | *Biometrical Journal* | `methodology` | Specialty (`6.0`) | Advisory (Wave-2 pending) | — | — |
| `JEM` | *Journal of Educational Measurement* | `methodology` / `empirical` | Specialty (`6.0`) | Advisory (Wave-2 pending) | — | — |
| `JASA_APPLICATIONS` | *JASA (Applications and Case Studies)* | `empirical` / `methodology` | Flagship (`6.5`) | Advisory (Wave-2 pending) | — | — |
| `AJE_EPIDEMIOLOGY` | *American Journal of Epidemiology* | `empirical` | Flagship (`6.5`) | Advisory (Wave-2 pending) | — | — |
| `PSYCHOLOGICAL_SCIENCE` | *Psychological Science* | `empirical` | Flagship (`6.5`) | Advisory (Wave-2 pending) | — | — |
| `SMR_SOCIOLOGY` | *Sociological Methods & Research* | `empirical` / `methodology` | Flagship (`6.5`) | Advisory (Wave-2 pending) | — | — |
| `JREE` | *Journal of Research on Educational Effectiveness* | `empirical` | Specialty (`6.0`) | Advisory (Wave-2 pending) | — | — |
| `JEDM` | *Journal of Educational Data Mining* | `empirical` | Specialty (`6.0`) | Legacy P25 `5.15` (`anchors_edm.yaml`) | — | — |
| `JLA` | *Journal of Learning Analytics* | `empirical` | Specialty (`6.0`) | Legacy P25 `5.40` (`anchors_edm.yaml`) | — | — |
| `EDM` | *Int. Conf. on Educational Data Mining* | `empirical` | Conference (`5.5`) | Legacy P25 `6.30` (`anchors_edm.yaml`) | — | — |
| `LAK` / `AIED` / `L@S` | Legacy Learning Science Conferences | `empirical` | Conference (`5.5`) | Advisory | — | — |

**How to read these numbers**

- Each calibrated row rests on 10 papers, and the same 10 set the cutoff and produced the AUC and false-positive rate. Expect weaker performance on new papers.
- QMAR scores harshly. None of the 36 published articles in the calibration set would pass all five gates, because their scores fall below the dimension floors. A `FAIL` is a list of issues to check, not proof that a paper is unpublishable.
- Venues marked Advisory or Legacy have no v2 cutoff, so the gate never returns a pass for them. Use those reports as feedback only.

---

## Setup & Subscription `CLAUDE_BACKEND=cli` Safeguards

Requires Python >= 3.11 and an authenticated local [Claude Code CLI](https://claude.com/claude-code) (`claude >= 2.1.284`, `claude auth login`) for `$0.00` subscription operation (or explicit `CLAUDE_BACKEND=api` when paid API usage is desired).

```bash
pip install -r requirements.txt
pip install -e .
cp .env.example .env
```

Billing and generator-judge firewall safeguards enforced by `qmar/claude_cli_backend.py`:
- **`CLAUDE_BACKEND=cli` default (`$0.00` billed):** Strips all 18 conflicting paid-API/gateway/model-override env vars in child `claude -p` processes without mutating `.env`, verifies `claude auth status`, enforces `CLAUDE_CLI_MAX_CONCURRENCY=1` and `CLAUDE_ALLOW_PAID_FALLBACK=false`, rejects floating model aliases (`sonnet`, `haiku`), and records `billed_cost_usd: 0.0` separately from `estimated_api_equivalent_cost_usd`.
- **Sealed Generator–Judge Firewall:** QMAR has zero imports from generator repositories (`QMARS` / `EDM-ARS`) and exposes only standard author-facing `QMAR_Gate_Report.{json,md}` outputs.

---

## CLI Usage (`python -m qmar` / `qmar`)

```bash
# 1. Five-Gate manuscript review
python -m qmar review paper.pdf --venue PSYCHOLOGICAL_BULLETIN --track meta_analysis --samples 3

# 2. Deterministic $0.00 forensic pre-gate & origin blinding only
python -m qmar forensics paper.pdf --out-blinded outputs/blinded.md --json

# 3. Sequential resumable batch review over an anchor manifest or folder
python -m qmar batch-review calibration/wave1_flagship_anchors_manifest.yaml \
    --samples 3 --output-dir outputs/qmar_v2_wave1_calibration --resume

# 4. Fit two-sided MFRM parameters & specificity cutoffs (FPR <= 0.05)
python -m qmar calibrate --records-dir outputs/qmar_v2_wave1_calibration --fpr-cap 0.05 --write

# 5. Surgically re-anchor a single venue
python -m qmar reanchor --venue JEBS --records-dir outputs/jebs_reanchor --write

# 6. Check that a gate report is internally consistent (does not prove who produced it)
python -m qmar verify-gate --report outputs/run_01/QMAR_Gate_Report.json
```

---

## Development & Public-Repo Hygiene

```bash
pytest tests/ -q                        # 726 unit tests (459 legacy LSAR + 267 QMAR v2)
ruff check qmar/ tests/
python scripts/audit_public_paths.py    # pre-publication hygiene gate (0 findings required)
```

`outputs/`, `docs/journal_papers/**/*.pdf`, `calibration/corpus_pdfs/`, and `calibration/negative_strata/raw_pdfs/` are gitignored so copyrighted anchor PDFs and extracted manuscript texts never enter version control (while DOIs, access links, and SHA-256 digests remain tracked in `calibration/` and `docs/journal_papers/manifest.json`).

## License

MIT — see [LICENSE](LICENSE).
