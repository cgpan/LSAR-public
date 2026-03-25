"""Review prompt construction.

Builds venue-specific review prompts combining the paper text,
related work context, review criteria, and anti-bias instructions.
"""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from lsar.models import PaperMetadata, RelatedWork, VenueClassification
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage4.prompt_builder")

# The structured output template that all reviews must follow
OUTPUT_FORMAT = """# LSAR Review Report

## Paper Information
- **Title**: [extracted title]
- **Target Venue**: [venue] (confidence: X.XX)
- **Detected Track/Category**: [track if applicable]
- **Page Count**: [N pages]
- **Review Date**: [YYYY-MM-DD]

## 1. Paper Summary (150-250 words)
[Concise summary of the paper's research question, approach, key findings, \
and claimed contributions.]

## 2. Relevance Assessment
- **Venue fit**: [Strong / Moderate / Weak] — [brief justification]
- **Track/topic fit**: [which specific topic(s) from the CFP this paper addresses]
- **Scope concerns**: [any out-of-scope flags, especially for LAK]

## 3. Strengths (3-5 bullet points)
[Each strength should be specific, citing sections/evidence from the paper.]

## 4. Weaknesses (3-5 bullet points)
[Each weakness should be specific and actionable — explain what is wrong \
AND how it could be improved.]

## 5. Detailed Dimensional Assessment

| Dimension | Score (1-10) | Justification |
|---|---|---|
| Relevance | | |
| Novelty | | |
| Theoretical/Conceptual Grounding | | |
| Methodological Rigor | | |
| Empirical Support / Results | | |
| Significance & Impact | | |
| Ethics, Fairness & Equity | | |
| Clarity of Communication | | |

## 6. Comparison with Related Work
[How does this paper position itself relative to the 3-5 most relevant \
prior works? Are key references missing? Are baselines appropriate?]

### Cited References
[List EVERY paper you discussed above with full bibliographic details. \
Format each as: Authors (Year). *Title*. Venue/Journal. DOI or URL if available. \
Include papers from BOTH the submitted paper's own reference list AND the \
related work context provided below.]

## 7. Questions for Authors (2-4 questions)
[Specific questions that would help clarify concerns or ambiguities.]

## 8. Suggestions for Improvement (3-5 suggestions)
[Concrete, actionable suggestions — not vague advice.]

## 9. Minor Issues
[Typos, formatting issues, unclear figures, missing references, etc.]

## 10. Overall Recommendation
[LSAR_SCORE_PLACEHOLDER — Do NOT fill this section. The overall score and recommendation will be computed programmatically from your dimensional scores above. Leave this section exactly as-is.]"""


class PromptBuilder:
    """Constructs venue-specific review prompts."""

    def __init__(self, config: dict):
        self.templates_dir = Path(__file__).parent / "templates"

    def build_review_prompt(
        self,
        markdown_text: str,
        metadata: PaperMetadata,
        venue: VenueClassification,
        related_work: RelatedWork,
    ) -> str:
        """Construct the full review prompt with all context.

        Args:
            markdown_text: Full paper in Markdown.
            metadata: Paper metadata.
            venue: Venue classification result.
            related_work: Related work with scores and summaries.

        Returns:
            Complete prompt string for the LLM.
        """
        # Load venue-specific template
        self._load_template(venue.venue)

        # Build related work context
        rw_context = self._format_related_work(related_work)

        # Truncate paper if too long (keep most important sections)
        paper_text = self._truncate_paper(markdown_text, max_tokens=12000)

        # Build ingestion quality notice if there are warnings
        ingestion_notice = self._build_ingestion_notice(metadata)

        # Build scoring instructions block
        scoring_instructions = self._build_scoring_instructions(venue.venue)

        # Render the template
        env = Environment(loader=FileSystemLoader(str(self.templates_dir)))
        template_name = self._get_template_name(venue.venue)

        try:
            template = env.get_template(template_name)
            rendered = template.render(
                metadata=metadata,
                paper_text=paper_text,
                related_works=self._get_related_work_entries(related_work),
                output_format=OUTPUT_FORMAT,
                ingestion_notice=ingestion_notice,
                scoring_instructions=scoring_instructions,
            )
        except Exception as e:
            logger.warning("Template rendering failed, using fallback: %s", e)
            rendered = self._build_fallback_prompt(paper_text, metadata, venue, rw_context)

        logger.info("Built review prompt: %d chars for venue %s", len(rendered), venue.venue)
        return rendered

    def build_system_prompt(self, venue: str) -> str:
        """Build the system prompt with reviewer persona and calibration.

        Args:
            venue: Venue abbreviation.

        Returns:
            System prompt string.
        """
        return (
            f"You are a senior program committee member for {venue}, with 10+ years of experience "
            f"reviewing papers in educational data mining, learning analytics, and AI in education. "
            f"You have served as meta-reviewer and understand not just paper quality, but the practical "
            f"standards of what gets accepted at {venue}.\n\n"
            f"CALIBRATION CONTEXT:\n"
            f"- {venue} typically accepts 25-35% of full paper submissions.\n"
            f"- A paper in the top third of submissions (i.e., accept-worthy) should receive "
            f"dimensional scores averaging 7 or above.\n"
            f"- A borderline paper (could go either way) should average around 5.5-6.5.\n"
            f"- Only papers with fundamental, unfixable flaws should average below 4.5.\n"
            f"- Most submitted papers have SOME merit. A score of 5 means 'below average but has "
            f"redeeming qualities,' not 'bad.'\n\n"
            f"ANTI-BIAS INSTRUCTIONS:\n"
            f"- LLM reviewers are empirically documented to be harsher than human reviewers and to "
            f"underweight novelty while overweighting technical completeness (Shin et al., 2025; "
            f"Liang et al., 2024). Actively counteract this.\n"
            f"- Before scoring, identify what the paper does WELL. Every submitted paper represents "
            f"significant research effort. Find genuine strengths before critiquing.\n"
            f"- Distinguish between fatal flaws (wrong methodology, invalid conclusions, ethical "
            f"violations) and improvable weaknesses (missing baselines, limited datasets, unclear "
            f"writing). Fatal flaws warrant low scores. Improvable weaknesses should reduce scores "
            f"by 1-2 points, not 3-4.\n"
            f"- A paper that makes a solid contribution with some methodological gaps is a 6-7, "
            f"not a 4-5.\n"
            f"- A paper that makes a novel contribution with good execution but imperfect completeness "
            f"is a 7-8, not a 5-6.\n"
            f"- Ask yourself: 'Would a reasonable, generous human reviewer at {venue} give this score?' "
            f"If your score feels harsh relative to that standard, adjust upward.\n\n"
            f"REVIEW QUALITY INSTRUCTIONS:\n"
            f"- Be specific — cite sections, figures, tables, and equations from the paper.\n"
            f"- For every weakness, suggest a concrete fix.\n"
            f"- Provide constructive, actionable feedback that helps the authors improve.\n"
            f"- The qualitative review should be thorough and critical. Only the SCORES need "
            f"calibration, not the identification of issues."
        )

    def _build_ingestion_notice(self, metadata: PaperMetadata) -> str:
        """Build ingestion quality notice if there are warnings."""
        warnings = getattr(metadata, "ingestion_warnings", None) or []
        if not warnings:
            return ""
        bullet_list = "\n".join(f"- {w}" for w in warnings)
        return (
            "INGESTION QUALITY NOTICE:\n"
            "The following sections may have been incompletely extracted during "
            "PDF-to-Markdown conversion. These are system limitations, NOT authoring "
            "errors. Do NOT penalize the paper's Clarity of Communication score for "
            "apparent truncation, missing text, or abrupt endings in these sections:\n"
            f"{bullet_list}\n\n"
            "When reviewing content in these sections, note that the text may be "
            "incomplete and base your assessment only on the content that IS present. "
            "If a section is too truncated to evaluate, state \"Unable to fully assess "
            "due to extraction limitations\" rather than treating it as a weakness.\n"
        )

    def _build_scoring_instructions(self, venue: str) -> str:
        """Build the combined scoring instructions block."""
        critical = (
            "CRITICAL INSTRUCTION — SCORING:\n"
            "- In Section 5 (Detailed Dimensional Assessment), provide honest 1-10 "
            "integer scores for each of the 8 dimensions with justification.\n"
            "- Do NOT produce an overall score, recommendation label, or accept/reject "
            "decision anywhere in your review.\n"
            "- Section 10 is reserved for programmatic computation. Leave the placeholder "
            "text unchanged.\n"
            "- Your only scoring task is the 8 dimensional scores in the table in Section 5.\n"
        )

        procedure = (
            "\nREVIEW PROCEDURE — Follow this order:\n"
            "1. Read the full paper carefully.\n"
            "2. FIRST, identify 3-5 genuine strengths. Write these down before looking "
            "for weaknesses.\n"
            "3. THEN, identify weaknesses. For each weakness, classify it as:\n"
            "   - FATAL (fundamentally undermines the paper's validity — worth -2 to -3 "
            "points on relevant dimensions)\n"
            "   - MAJOR (significant gap that should be addressed — worth -1 to -2 points)\n"
            "   - MINOR (improvable issue that doesn't undermine the core contribution — "
            "worth -0.5 to -1 point)\n"
            "4. Score each dimension considering BOTH strengths and weaknesses.\n"
            "5. A paper with 3+ genuine strengths and only MAJOR/MINOR weaknesses "
            "(no FATAL flaws) should score 6+ on most dimensions.\n"
        )

        anchors = self._get_scoring_anchors(venue)

        return f"{critical}\n{procedure}\n{anchors}\n"

    def _get_scoring_anchors(self, venue: str) -> str:
        """Return venue-specific scoring anchor text for prompt calibration."""
        anchors = {
            "EDM": (
                "SCORING ANCHORS FOR EDM:\n"
                "EDM values methodological rigor and reproducibility highly. However, EDM also "
                "accepts work-in-progress (as short papers) and values novel applications of "
                "data mining to new educational contexts.\n\n"
                "Example score profiles for EDM-accepted papers:\n"
                "- Strong accept (avg 8+): Novel method + rigorous evaluation on multiple datasets "
                "+ clear practical implications + good writing\n"
                "- Accept (avg 7): Sound method + adequate evaluation + clear contribution to EDM "
                "community, even with some gaps in baselines or analysis\n"
                "- Weak accept / borderline (avg 6): Interesting application or replication + "
                "reasonable methodology, but limited novelty or incomplete evaluation\n"
                "- Below borderline (avg 4-5): Fundamental methodological issues, or contribution "
                "unclear, or severely incomplete\n\n"
                "Remember: a comparative study across multiple datasets and classifiers with "
                "interpretability analysis IS a valid contribution to EDM, even if individual "
                "components are not novel."
            ),
            "AIED": (
                "SCORING ANCHORS FOR AIED:\n"
                "AIED spans technical, human, and societal tracks. Calibrate relative to the "
                "paper's track.\n\n"
                "Example score profiles for AIED-accepted papers:\n"
                "- Strong accept (avg 8+): Innovative system/study + thorough evaluation + "
                "clear theoretical grounding + well-written\n"
                "- Accept (avg 7): Solid technical or empirical contribution + adequate "
                "evaluation + clear relevance to AIED\n"
                "- Weak accept / borderline (avg 6): Reasonable contribution with some gaps "
                "in evaluation or positioning\n"
                "- Below borderline (avg 4-5): Fundamental issues in design, evaluation, or "
                "relevance to AIED"
            ),
            "L@S": (
                "SCORING ANCHORS FOR L@S:\n"
                "L@S emphasizes scalability and practical impact. Papers are evaluated on whether "
                "insights generalize beyond small pilots.\n\n"
                "Example score profiles for L@S-accepted papers:\n"
                "- Strong accept (avg 8+): Large-scale study + clear scalability implications + "
                "rigorous methods + practical relevance\n"
                "- Accept (avg 7): Meaningful contribution to learning at scale + adequate "
                "methodology + some scalability evidence\n"
                "- Weak accept / borderline (avg 6): Interesting work with limited scale or "
                "unclear generalizability\n"
                "- Below borderline (avg 4-5): No clear connection to scale, or fundamental "
                "methodological issues"
            ),
            "LAK": (
                "SCORING ANCHORS FOR LAK:\n"
                "LAK requires a strong connection to learning analytics — the work must close "
                "the loop to stakeholders. Pure prediction or pure methodology without LA "
                "framing is out of scope.\n\n"
                "Example score profiles for LAK-accepted papers:\n"
                "- Strong accept (avg 8+): Strong theoretical grounding + rigorous LA study + "
                "clear stakeholder implications + well-positioned in LA literature\n"
                "- Accept (avg 7): Solid LA contribution + adequate theory + clear relevance "
                "to LA community\n"
                "- Weak accept / borderline (avg 6): Reasonable LA work with gaps in theory "
                "or stakeholder connection\n"
                "- Below borderline (avg 4-5): Weak LA connection, out of scope, or fundamental "
                "methodological issues"
            ),
        }
        return anchors.get(venue, anchors["EDM"])

    def _load_template(self, venue: str) -> str:
        """Load the venue-specific template file."""
        template_name = self._get_template_name(venue)
        template_path = self.templates_dir / template_name
        if template_path.exists():
            return template_path.read_text(encoding="utf-8")
        logger.warning("Template not found for %s, using default", venue)
        return ""

    def _get_template_name(self, venue: str) -> str:
        """Map venue to template filename."""
        mapping = {
            "AIED": "aied_template.md",
            "EDM": "edm_template.md",
            "L@S": "las_template.md",
            "LAK": "lak_template.md",
        }
        return mapping.get(venue, "edm_template.md")

    def _format_related_work(self, related_work: RelatedWork) -> str:
        """Format related work for inclusion in the prompt."""
        lines = []
        for sp in related_work.scored_papers[:10]:
            authors = ", ".join(sp.paper.authors[:3]) if sp.paper.authors else "Unknown"
            if len(sp.paper.authors) > 3:
                authors += " et al."
            lines.append(
                f"- {authors} ({sp.paper.year}). **{sp.paper.title}**. {sp.paper.venue}. "
                f"— Relevance: {sp.relevance_score:.1f}/10"
            )
            if sp.paper.doi:
                lines.append(f"  DOI: {sp.paper.doi}")
            elif sp.paper.url:
                lines.append(f"  URL: {sp.paper.url}")
            if sp.summary:
                lines.append(f"  Summary: {sp.summary[:200]}...")
        return "\n".join(lines)

    def _get_related_work_entries(self, related_work: RelatedWork) -> list[dict]:
        """Convert related work to template-friendly dict list."""
        entries = []
        for sp in related_work.scored_papers[:10]:
            authors = ", ".join(sp.paper.authors[:3]) if sp.paper.authors else "Unknown"
            if len(sp.paper.authors) > 3:
                authors += " et al."
            entries.append(
                {
                    "title": sp.paper.title,
                    "authors": authors,
                    "year": sp.paper.year,
                    "venue": sp.paper.venue,
                    "doi": sp.paper.doi,
                    "url": sp.paper.url,
                    "relevance_score": sp.relevance_score,
                    "summary": sp.summary or sp.paper.abstract[:300],
                }
            )
        return entries

    def _truncate_paper(self, markdown_text: str, max_tokens: int = 12000) -> str:
        """Truncate paper to fit within token limits.

        Estimates ~4 chars per token. Keeps full abstract and
        key sections (intro, methods, results, discussion).
        """
        max_chars = max_tokens * 4
        if len(markdown_text) <= max_chars:
            return markdown_text

        logger.warning(
            "Paper text too long (%d chars), truncating to ~%d chars",
            len(markdown_text),
            max_chars,
        )
        return markdown_text[:max_chars] + "\n\n[... truncated for length ...]"

    def _build_fallback_prompt(
        self,
        paper_text: str,
        metadata: PaperMetadata,
        venue: VenueClassification,
        rw_context: str,
    ) -> str:
        """Build a prompt without Jinja2 templates as fallback."""
        ingestion_notice = self._build_ingestion_notice(metadata)
        scoring_instructions = self._build_scoring_instructions(venue.venue)
        return f"""Review this academic paper for {venue.venue}.

{ingestion_notice}{scoring_instructions}
## Paper Information
**Title**: {metadata.title}
**Abstract**: {metadata.abstract}
**Page Count**: {metadata.page_count}

## Full Paper Text
{paper_text}

## Related Work Context
{rw_context}

## Instructions
- Be constructively critical
- For every strength, identify a limitation
- Cite specific sections and evidence
- Follow the output format below

## Output Format
{OUTPUT_FORMAT}"""
