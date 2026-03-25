# LSAR — Learning Science Auto-Reviewer

An automated, agentic paper reviewer for learning science conferences. LSAR ingests academic PDFs, identifies the target venue, retrieves related work, and produces structured, venue-specific reviews with dimensional scoring.

## Supported Venues

| Abbreviation | Full Name | Publisher |
|---|---|---|
| **AIED** | Artificial Intelligence in Education | Springer LNAI/LNCS |
| **EDM** | Educational Data Mining | IEDMS / Zenodo |
| **L@S** | ACM Learning at Scale | ACM Digital Library |
| **LAK** | Learning Analytics & Knowledge | ACM Digital Library |

## Architecture

LSAR implements a 6-stage sequential pipeline:

```
PDF ──► [Stage 1] ──► [Stage 2] ──► [Stage 3] ──► [Stage 4] ──► [Stage 5] ──► [Stage 6] ──► Report
        Ingestion     Venue ID      Related       Review        Scoring       Assembly
        PDF→MD        Classify      Work Search   Generation    8 Dimensions  MD+JSON+PDF
```

Each stage saves intermediate outputs to `outputs/{paper_id}/`, enabling re-runs of individual stages without re-executing the full pipeline.

## Setup

**Requires Python >= 3.10**

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
# Edit .env with your API keys
```

Required keys (at least one LLM provider):
- `ANTHROPIC_API_KEY` — for Claude models
- `OPENAI_API_KEY` — for GPT models
- `MINIMAX_API_KEY` — for MiniMax models (default provider in `config.yaml`)

Optional keys:
- `TAVILY_API_KEY` — for web search
- `SERPAPI_API_KEY` — alternative web search
- `SEMANTIC_SCHOLAR_API_KEY` — for higher rate limits

### 3. Configuration

Edit `config.yaml` to adjust LLM provider, search settings, scoring weights, and output formats.

## Usage

### Single Paper Review

```bash
python scripts/run_review.py paper.pdf --venue EDM
```

Options:
- `--venue {AIED,EDM,L@S,LAK,auto}` — Target venue (default: `auto` for auto-detection)
- `--config path/to/config.yaml` — Custom config file
- `--output-dir path/to/output/` — Custom output directory
- `--force` — Re-run all stages (ignore cached outputs)
- `-v` / `--verbose` — Enable debug logging

### Batch Review

```bash
# Review all PDFs in a directory
python scripts/batch_review.py ./papers/ --venue auto

# Review from a CSV manifest
python scripts/batch_review.py manifest.csv
```

CSV format: `pdf_path,venue` (one paper per row).

## Output

Reviews are saved to `outputs/{paper_id}/` and include:

- `paper.md` — Converted paper in Markdown
- `metadata.json` — Extracted paper metadata
- `venue_classification.json` — Venue detection results
- `related_works.json` — Retrieved related papers with relevance scores
- `review.md` / `review.json` — Structured review
- `scores.json` — Dimensional scores and overall recommendation
- `LSAR_Review_Report.md` — Final assembled report
- `LSAR_Review_Report.json` — Machine-readable report

## Integration with EDM-ARS

[EDM-ARS](https://github.com/cgpan/edm-ars-public) (Educational Data Mining Auto-Research System) is a companion tool that automatically generates research papers for EDM venues. LSAR can review EDM-ARS output to provide rapid feedback on generated drafts.

### Workflow

1. Generate a paper draft with EDM-ARS (produces a PDF).
2. Run LSAR to review the generated paper:
   ```bash
   python scripts/run_review.py edm_ars_output.pdf --venue EDM
   ```
3. Use LSAR's review feedback to iteratively improve the EDM-ARS generation prompts or paper content.

This creates a generate-then-review loop that helps identify structural, methodological, or presentation weaknesses in auto-generated research drafts before human review.

## Review Dimensions

| # | Dimension | Extra Weight For |
|---|---|---|
| 1 | Relevance | LAK |
| 2 | Novelty | AIED, EDM |
| 3 | Theoretical/Conceptual Grounding | LAK, AIED Track 2 |
| 4 | Methodological Rigor | EDM, L@S |
| 5 | Empirical Support / Results | EDM, L@S |
| 6 | Significance & Impact | L@S, LAK |
| 7 | Ethics, Fairness & Equity | AIED Track 3, LAK, EDM |
| 8 | Clarity of Communication | All |

## Disclaimer

This tool is intended to provide rapid, constructive feedback to help authors improve their work. It should **not** be used as a substitute for human peer review. See the full disclaimer in generated reports.

## Future Work

- Multi-agent review with diverse reviewer personas
- Fine-tuned scoring model trained on historical review data
- Web UI for interactive review exploration
- Integration with conference submission systems
- Support for additional venues and disciplines

## License

MIT — see [LICENSE](LICENSE) for details.
