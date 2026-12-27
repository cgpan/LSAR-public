# QMAR `v2.0.0` Architecture, Two-Sided MFRM Calibration & V12 Gatekeeper Trial Report

- **Package & Version:** `qmar` `v2.0.0` (*Quantitative Methods Auto-Reviewer*, upgraded from `lsar` `v0.4.0`, full backwards-compatible `lsar` import/CLI shims preserved)
- **Branch:** `v2/qmar-strict-gatekeeper`
- **Judge Backend & Billing:** Subscription-authenticated Claude Code CLI (`CLAUDE_BACKEND=cli`, exact `claude-sonnet-5-6` primary judge and `claude-haiku-5-5` auxiliary classifier, `CLAUDE_CLI_MAX_CONCURRENCY=1`, `CLAUDE_ALLOW_PAID_FALLBACK=false`, **`$0.00` total billed cost** across all smoke, calibration, and flagship trial calls)
- **Venue Coverage:** **20 QMARS target journals** across all **3 tracks** (`empirical`, `methodology`, `meta_analysis`) + **3 legacy learning-science conferences** (**23 venues total**)

---

## 1. Architectural Summary (`M0`–`M4`)

### `M0` — Rebrand `LSAR -> QMAR v2.0.0` & Subscription `CLAUDE_BACKEND=cli`
- Created the standalone `qmar/` package (`python -m qmar` / `qmar` CLI supporting `review`, `batch-review`, `forensics`, `calibrate`, `reanchor`, `verify-gate`) while keeping legacy `lsar/` frozen (preserving all SHA-256-pinned legacy regression tests).
- Implemented three-way environment resolution (`QMAR_HOME -> QMARS_LSAR_HOME -> LSAR_HOME`) in both `qmar/env.py` and `qmars/env.py`.
- Integrated `qmar/claude_cli_backend.py`:
  - Invokes only the official `claude` binary (`shell=False`) inside an isolated temporary working directory with tools, MCP servers, session persistence, and slash commands disabled.
  - Strips all 18 conflicting paid-API, cloud-gateway, and model-override environment variables from child CLI processes without mutating `os.environ` or `.env`.
  - Verifies subscription OAuth login via `claude auth status`, enforces `CLAUDE_CLI_MAX_CONCURRENCY=1` and `CLAUDE_ALLOW_PAID_FALLBACK=false`, rejects floating model aliases (`sonnet`, `haiku`), refuses server-side model substitution via `modelUsage`, and records `billed_cost_usd: 0.0` separately from `estimated_api_equivalent_cost_usd`.

### `M1` — `$0.00` Deterministic Anti-AI-Slop Forensic Pre-Gate & Blind De-Fingerprinter
- **Statistical & Arithmetic Consistency (`qmar/forensics/stat_consistency.py`):** Recomputes two-tailed $p$-values for reported $(t, F, z, \chi^2, df)$ tuples, verifies point-estimate containment inside confidence intervals, audits PRISMA 2020 stage conservation, and checks Abstract-vs-Body headline estimate consistency.
- **Citation Existence, Entailment & Anti-Padding (`qmar/forensics/citation_entailment.py`):** Extracts PDF hyperlink target URIs and stitches two-column line-wrapped DOIs, performs stratified DOI existence/retraction checks against Crossref with global `doi.org/api/handles/` fallback (supporting DataCite, OSF, Zenodo, CRAN, and arXiv DOIs), and scores lexical/subword topical entailment between bibliography entries and citing paragraphs to flag peripheral citation stuffing.
- **Drafting Artifact & Redundancy Scanner (`qmar/forensics/artifact_scanner.py`):** Flags cross-section 6-gram boilerplate repetition, duplicate LaTeX labels, leaked editorial comments, unresolved placeholders, confirmatory-vs-exploratory self-contradictions, and self-reported unverified numbers.
- **Optional Replication Replay (`qmar/forensics/replication_replay.py`):** Runs accompanying `replication_package/` scripts in a temporary copy of the folder when present and diffs reproduced estimates against manuscript prose/tables. This is not a security sandbox.
- **Blind De-Fingerprinter (`qmar/forensics/defingerprinter.py`):** Strips generator bylines/domains/lineage filenames, Green-OA institutional repository cover pages, publisher mastheads, odd/even-page running heads, emails, ORCIDs, and funding blocks (`MAX_BLINDED_CHARS = 280,000`).

### `M2` — Non-Compensatory Editorial Veto & 23-Venue Tri-Track Criteria
- Closed the compensatory-averaging loophole in `qmar/veto.py`: a manuscript passes **only** if:
  1. `forensics.status != "HARD_FAIL"`
  2. Prose-consistent categorical verdicts achieve `>= 2/3` `ACCEPT` or `MINOR_REVISION` (blocking prose such as *"not ready for publication"* or *"requires major revision"* overrides optimistic categorical labels fail-closed)
  3. Zero consensus `FATAL` blocking defects across the referee panel
  4. Every non-compensatory core dimension median clears the venue floor (`6.5` on flagship journals, `6.0` on specialty journals, `5.5` on conferences), including universal anti-slop dimensions `substantive_necessity_and_nontriviality` and `citation_entailment_and_literature_focus`.
- Expanded `venue_criteria/*_2026.yaml` and `qmar_config.yaml` to all **20 QMARS target venues** (+ 3 legacy conferences = 23 total) in pure 7-bit ASCII.

### `M3` — Two-Sided Contrastive Anchor Corpus & Many-Facet Rasch (`MFRM`) Calibration
- Replaced one-sided $P_{25}$-of-accepted calibration with a **60-anchor two-sided Wave-1 contrastive corpus** (`calibration/wave1_flagship_anchors_manifest.yaml`) across **6 priority flagship venues** spanning all 3 tracks (`10` anchors/venue = `6` open-access published positives + `1 N-A` unpublished manuscript, identity withheld + `2 N-B` controlled fatal-flaw perturbations + `1 N-C` generated decoy).
- Fitted the regularized Many-Facet Rasch / Hierarchical Linear Rater Model (`qmar/calibration/mfrm.py`, written to `calibration/anchors_qmar_v2.yaml` and mirrored into `qmar_v2` blocks in `venue_criteria/*_2026.yaml`):
  - Reference judge model: `claude-sonnet-5-6` ($\gamma_{\text{claude-sonnet-5-6}} = 0.0$)
  - Within-draw halo SD: $\hat{\sigma}_{\text{halo}} = 0.1500$; item residual SD: $\hat{\sigma}_{\text{resid}} = 0.6871$
  - Referee persona severity $\hat{\rho}_r$: `referee_1_domain_synthesis = +0.0605`, `referee_2_quant_methodology = -0.0208`, `referee_3_forensic_reproducibility = -0.0397`
  - Hardest track dimensions ($\hat{\delta}_d$):
    - `meta_analysis`: `heterogeneity_pi_and_bias_triangulation` (`+1.0757`), `dependence_modeling_and_small_sample_inference` (`+0.5646`)
    - `methodology`: `ademp_simulation_and_mcse_rigor` (`+1.0830`), `boulesteix_neutrality_and_competitor_parity` (`+0.7028`)
    - `empirical`: `measurement_missingness_and_uncertainty` (`+0.7588`), `identification_and_estimand_clarity` (`+0.4921`)

| Venue | Track | Positives ($n$) | Negatives ($n$) | Published $P_{25}$ | Published $P_{50}$ | Hard-Neg Median | Cutoff $\tau_v$ | ROC AUC ($\theta$) | Hard-Neg FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `PSYCHOLOGICAL_BULLETIN` | `meta_analysis` | 6 | 4 (`1 NA, 2 NB, 1 NC`) | `5.445` | `5.483` | `2.104` | **`5.483`** | **`0.9583`** | **`0.0%`** |
| `REVIEW_OF_EDUCATIONAL_RESEARCH` | `meta_analysis` | 6 | 4 (`1 NA, 2 NB, 1 NC`) | `4.722` | `5.162` | `1.829` | **`5.162`** | **`1.0000`** | **`0.0%`** |
| `RESEARCH_SYNTHESIS_METHODS` | `methodology` | 6 | 4 (`1 NA, 2 NB, 1 NC`) | `4.479` | `5.077` | `1.852` | **`5.077`** | **`0.9167`** | **`0.0%`** |
| `PSYCHOLOGICAL_METHODS` | `methodology` | 6 | 4 (`1 NA, 2 NB, 1 NC`) | `5.202` | `5.446` | `2.021` | **`5.446`** | **`1.0000`** | **`0.0%`** |
| `JEBS` | `methodology` | 6 | 4 (`1 NA, 2 NB, 1 NC`) | `4.348` | `4.733` | `2.015` | **`4.733`** | **`1.0000`** | **`0.0%`** |
| `AERA_OPEN` | `empirical` | 6 | 4 (`1 NA, 2 NB, 1 NC`) | `5.092` | `5.665` | `2.042` | **`5.665`** | **`1.0000`** | **`0.0%`** |
| **Wave-1 Total / Mean** | **All 3 Tracks** | **36** | **24** | — | — | — | — | **`0.9792`** | **`0.0%`** |

*Limits of this calibration:* AUC and false-positive rate come from the same 10 papers per venue that set each cutoff, so they are optimistic. No held-out papers have been scored yet.

*Psychometric Note on Judge Severity:* Under QMAR `v2.0.0`'s adversarial first-round review rubric, `claude-sonnet-5-6` scores real peer-reviewed published articles across these 6 journals at $P_{50}(\theta) \in [4.733, 5.665]$ (often because published syntheses omit `95%` prediction intervals or full cell-level MCSE tables). None of the 36 published articles would pass all five gates, since their dimension medians fall below the `6.0`/`6.5` floors. It scores the contrast manuscripts (`N-A`, `N-B`, `N-C`) at medians of `1.829–2.104` (`6/6` `N-C` decoys rejected deterministically at Gate 1 with `0` LLM calls; `12/12` `N-B` perturbations assigned `DESK_REJECT`).

---

## 2. Honest Gatekeeper Trial on Held QMARS `v12.0.0` Flagships (`M4`)

Both held QMARS `v12.0.0` flagship manuscripts were evaluated blindly through the sealed black-box subprocess CLI (`python -m qmars gate-review`, `blinding_clean: true`, `verify-gate: valid=true`). Neither manuscript passed QMAR `v2.0.0`, closing the exact compensatory-averaging loophole identified in the V12 diagnostic audit:

| Held V12 Flagship | Target Venue (`Track`) | Internal V12 7-D Gate | QMAR `v2.0.0` Status & Editorial Verdict | Overall Score | MFRM $\theta_{\text{mean}}$ ($\theta_{\text{lower90}}$ vs. $\tau_v$) | Panel Verdicts |
|---|---|---:|---|---:|---:|---|
| `MA_V12_PSYCH_BULL_ASSINK` | `PSYCHOLOGICAL_BULLETIN` (`meta_analysis`) | `7.800` (False Pass) | **`VETOED_EDITORIAL` (`DESK_REJECT`, `passed=false`)** | `4.772` | `4.725` (`4.542 < 5.483`) | `0 ACCEPT`, `0 MINOR`, `2 MAJOR`, `1 DESK_REJECT` |
| `M_V12_RSM_BENCHMARK` | `RESEARCH_SYNTHESIS_METHODS` (`methodology`) | `7.186` (False Pass) | **`VETOED_EDITORIAL` (`DESK_REJECT`, `passed=false`)** | `4.761` | `4.762` (`4.469 < 5.077`) | `0 ACCEPT`, `0 MINOR`, `1 MAJOR`, `2 DESK_REJECT` |

### Actionable Substantive Findings on `MA_V12_PSYCH_BULL_ASSINK`
1. **Strengths Confirmed by Blind Panel:** CHE working model (` dependence_modeling = 7.5`) with CR2/Satterthwaite small-sample inference, $\rho \in [0.00, 0.80]$ sensitivity sweep, prominent `95%` prediction interval `[-0.69, 1.43]` (`heterogeneity_pi_and_bias_triangulation = 7.0`), and candid non-causal framing.
2. **Blocking Defects Preventing Flagship Certification:**
   - **Missing Source Benchmark Comparison (`substantive_necessity = 4.0`):** Re-analyzes the 17-study Assink & Wibbelink (2016) `metadat` tutorial table without citing or tabulating Assink et al. (2015) / Assink & Wibbelink (2016) estimates side-by-side to show what CHE-CR2 substantively changes.
   - **Self-Declared Unverified Study 11 Aggregate (`communication_clarity = 3.8`):** Manuscript prints an explicit warning that the Study 11 aggregate lies below every constituent effect and has not been verified against negative GLS weights vs. computation error.
   - **Unreconciled Delinquency Subtype Reversal & Omitted Reference Category (`theoretical_synthesis = 3.8`):** Joint model (`Table 3`) implies `general = 0.42 > overt = 0.16`, whereas separate subgroup fits (`Table 1`) give `overt = 0.54 > general = 0.41`; the negative covert-delinquency reference category (`-0.29 [-0.51, -0.07], df = 4.20`) is omitted from Table 1, Abstract, and General Discussion, and moderators are simultaneously labeled confirmatory (`Hypotheses 3–5`) and exploratory.
   - **Peripheral Citation Stuffing & Uncited Domain Theories (`citation_entailment = 2.5`):** Invokes Agnew, Andrews & Bonta, and Moffitt without bibliography entries while citing unused conformal-prediction, `lavaan`, dynamic-panel, multiple-imputation, and COVID-19 EMA papers.
   - **Pseudo-Screening PRISMA Flow & LaTeX Hygiene (`prisma_mars = 3.8`, Gate-1 `MAJOR_WARNING`):** Figure 1 depicts screening/deduplication stages with zero exclusions when no search occurred, lacks a 17-row primary-study characteristics table, and `paper.tex` contains duplicate labels (`eq:cr2`, `eq:pi`) plus an unresolved `% Editor note:` comment.

### Actionable Substantive Findings on `M_V12_RSM_BENCHMARK`
1. **Strengths Confirmed by Blind Panel:** Clear pre-selection population mean estimand (`substantive_necessity = 6.0`), algebraically valid design-effect and truncated-normal identities, matched (`c = 1.96`) vs. shifted (`c = 1.645`) cutpoint comparison exposing `3PSM` fragility (`0.896 -> 0.230` coverage), and honest reporting of unfavorable regimes.
2. **Blocking Defects Preventing Flagship Certification:**
   - **Uninspected Custom Estimator Code Without Reference-Package Parity (`mathematical_correctness = 4.5`, Consensus `FATAL`):** All 4 arms (`CHE-CR2`, `3-level REML`, `3PSM`, `PET-PEESE`) ran in custom `NumPy/SciPy` code without `metafor` (`rma.mv`, `selmodel`) or `clubSandwich` parity verification, and Section 3 states the prose was written *"without inspection of the executed source"*.
   - **Invoked Paired Contrasts Never Displayed (`ademp_simulation = 4.0`, `FATAL`):** Section 4 bases arm ordering on paired `B-A`, `C-A`, `D-A`, `D-C` contrasts and `2x paired MCSE` tie thresholds, but no table or figure displays any paired contrast, paired MCSE, or cell leader.
   - **Incomplete 40-Cell ADEMP Grid (`communication_clarity = 3.5`):** Appendix Table 3 omits cell-level MCSEs, per-arm convergence counts, model SEs, and interval widths.
   - **Asymmetric Selection Comparator & Arm D Specification Drift (`boulesteix_neutrality = 5.0`):** `3PSM` uses naive independence inference (`0.726–0.805` coverage even under *zero* selection) with no cluster-robust/bootstrap selection variant; Arm D is labeled `precision-variance` in Tables 1/3, defined with $\sqrt{2/n}$ in simulation text, and run with variance in the empirical illustration.
   - **Missing Empirical Source Citations (`citation_entailment = 5.0`):** `Cooper et al. (2003)` and `Konstantopoulos (2011)` are named as the empirical dataset sources without bibliography entries, and leave-one-district-out sensitivity claims lack a supporting table.

---

## 3. Subscription Claude CLI Billing Ledger (`$0.00` Billed)

| Campaign Phase | CLI Calls (`claude -p`) | Models Used | Billed Cost (USD) | Estimated API-Equivalent (USD) |
|---|---:|---|---:|---:|
| Live CLI Smoke Verification | 2 | `claude-sonnet-5-6`, `claude-haiku-5-5` | `$0.00` | `$0.0078` |
| Wave-1 6-Venue Two-Sided Calibration (`60` anchors) | 162 | `claude-sonnet-5-6` (`6/6` `N-C` decoys caught at Gate 1 in `0` calls) | `$0.00` | `$23.7395` |
| Held QMARS `v12.0.0` Flagship Trial (`2` papers) | 6 | `claude-sonnet-5-6` | `$0.00` | `$1.1703` |
| **Total** | **170** | **Exact pinned CLI models (`concurrency=1`)** | **`$0.00`** | **`$24.9176`** |
