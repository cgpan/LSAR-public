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

    #: Room for the longest summary the prompt asks for (400 words) with
    #: margin. It was 512, which a 400-word answer does not fit (~530+
    #: tokens): the summaries that did come back ran 312-333 words and
    #: used 490-508 tokens, and longer ones were cut off at the cap.
    MAX_TOKENS = 1024

    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client
        #: Counts from the last summarize_top_papers call, recorded in
        #: related_works.json and the report so a host can see how many
        #: summaries the review actually had: requested, summarized,
        #: failed (the call raised), empty_answers (of those, the provider
        #: sent no text at all), no_abstract (nothing to summarize, no
        #: call made) and degraded (requested - summarized).
        self.health: dict[str, int] = {}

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
        health = {
            "requested": 0, "summarized": 0, "failed": 0,
            "empty_answers": 0, "no_abstract": 0,
        }

        for paper, score in scored_papers[:top_k_detailed]:
            health["requested"] += 1
            try:
                if paper.abstract:
                    summary = self._generate_summary_from_abstract(paper, paper_context)
                    if summary:
                        health["summarized"] += 1
                    else:
                        health["failed"] += 1
                        health["empty_answers"] += 1
                else:
                    summary = f"[No abstract available for: {paper.title}]"
                    health["no_abstract"] += 1

                summaries[paper.title] = summary
                logger.debug("Summarized: %s (%.1f score)", paper.title[:50], score)

            except Exception as e:
                logger.error("Failed to summarize '%s': %s", paper.title[:50], e)
                summaries[paper.title] = f"[Summary unavailable: {e}]"
                health["failed"] += 1
                if getattr(e, "empty", False):
                    health["empty_answers"] += 1

        health["degraded"] = health["requested"] - health["summarized"]
        self.health = health
        logger.info("Generated %d paper summaries", len(summaries))
        if health["failed"]:
            logger.warning(
                "%d of %d related-work summaries failed (%d empty answers); "
                "the review prompt gets the error text in their place",
                health["failed"], health["requested"], health["empty_answers"],
            )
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

        summary = self.llm_client.generate(
            prompt=prompt,
            system_prompt="You are an expert academic summarizer. Be concise and accurate.",
            max_tokens=self.MAX_TOKENS,
            temperature=0.3,
        )

        return summary.strip()
