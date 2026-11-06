"""Focused summarization of top related papers.

Generates 300-500 word summaries of the most relevant papers,
with emphasis on methodology and findings.
"""

from __future__ import annotations

from lsar.models import CandidatePaper
from lsar.utils.llm_client import LLMClient
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage3.summarizer")


class Summarizer:
    """Generates focused summaries of top related papers."""

    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def summarize_top_papers(
        self,
        scored_papers: list[tuple[CandidatePaper, float]],
        paper_context: str,
        top_k_detailed: int = 5,
    ) -> dict[str, str]:
        """Generate summaries for the top-k most relevant papers.

        For papers with full text available (arXiv, open access),
        downloads and summarizes the full text. Otherwise, summarizes
        from the abstract.

        Args:
            scored_papers: List of (paper, relevance_score) tuples.
            paper_context: Abstract of the submitted paper for context.
            top_k_detailed: Number of papers to summarize in detail.

        Returns:
            Dict mapping paper title to summary string.
        """
        summaries: dict[str, str] = {}

        for paper, score in scored_papers[:top_k_detailed]:
            try:
                if paper.abstract:
                    summary = self._generate_summary_from_abstract(paper, paper_context)
                else:
                    summary = f"[No abstract available for: {paper.title}]"

                summaries[paper.title] = summary
                logger.debug("Summarized: %s (%.1f score)", paper.title[:50], score)

            except Exception as e:
                logger.error("Failed to summarize '%s': %s", paper.title[:50], e)
                summaries[paper.title] = f"[Summary unavailable: {e}]"

        logger.info("Generated %d paper summaries", len(summaries))
        return summaries

    def _generate_summary_from_abstract(
        self,
        paper: CandidatePaper,
        paper_context: str,
    ) -> str:
        """Generate a focused summary from a paper's abstract.

        Args:
            paper: The candidate paper.
            paper_context: Abstract of the submitted paper for context.

        Returns:
            Summary string (300-500 words).
        """
        prompt = f"""Summarize this related paper with emphasis on methodology and findings.
Focus on aspects relevant to the submitted paper's topic.

## Submitted Paper Context
{paper_context[:500]}

## Paper to Summarize
**Title**: {paper.title}
**Authors**: {", ".join(paper.authors[:5])}
**Year**: {paper.year}
**Venue**: {paper.venue}
**Abstract**: {paper.abstract}

Write a focused summary (200-400 words) covering:
1. Research question/problem addressed
2. Methodology and approach
3. Key findings and contributions
4. Relevance to the submitted paper"""

        # The cap was 512 tokens, below the 200-400 words the prompt asks
        # for. Every summary attempt hit it: of 1,042 attempts recorded in
        # outputs/ up to 2026-11-06, 1,037 were cut off (616 partial, 421
        # empty), so each was retried three times and the reviewer was shown
        # "[Summary unavailable: ...hit the 512-token cap...]" for every top
        # related paper. Phase 1j (WP7) moves this stage to claude-sonnet-5-5,
        # whose adaptive thinking also counts against the cap. 2048 leaves
        # room for both; the truncation guard (J1) still rejects any answer
        # that reaches it.
        summary = self.llm_client.generate(
            prompt=prompt,
            system_prompt="You are an expert academic summarizer. Be concise and accurate.",
            max_tokens=2048,
            temperature=0.3,
        )

        return summary.strip()
