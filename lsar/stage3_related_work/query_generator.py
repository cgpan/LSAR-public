"""Search query generation from paper content.

Generates 8-12 diverse search queries at varying specificity levels
to find related work across academic databases.
"""

from __future__ import annotations

from lsar.models import PaperMetadata
from lsar.utils.llm_client import LLMClient
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage3.query_generator")


class QueryGenerator:
    """Generates diverse search queries from a paper."""

    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def generate_queries(self, markdown_text: str, metadata: PaperMetadata) -> list[str]:
        """Generate 8-12 diverse search queries for finding related work.

        Produces queries at four specificity levels:
        - Broad topic queries
        - Specific method queries
        - Benchmark/dataset queries
        - Problem-framing queries

        Args:
            markdown_text: Full paper in Markdown.
            metadata: Paper metadata.

        Returns:
            List of 8-12 search query strings.
        """
        keywords_str = ", ".join(metadata.keywords) if metadata.keywords else "none"

        prompt = f"""Analyze this academic paper and generate 8-12 diverse search queries
for finding related work. The queries should cover different aspects and specificity levels.

Include:
- 2-3 **broad topic queries** (e.g., "knowledge tracing deep learning")
- 2-3 **specific method queries** (e.g., "self-attention knowledge tracing DKVMN")
- 2-3 **benchmark/dataset queries** (e.g., "ASSISTments 2009 benchmark comparison")
- 2-3 **problem-framing queries** (e.g., "student dropout prediction MOOC")

Paper title: {metadata.title}
Abstract: {metadata.abstract}
Keywords: {keywords_str}

Return a JSON object: {{"queries": ["query1", "query2", ...]}}"""

        try:
            result = self.llm_client.generate_json(
                prompt=prompt,
                system_prompt=(
                    "You are an expert academic researcher. Generate precise, "
                    "diverse search queries that will find the most relevant related work."
                ),
                max_tokens=1024,
                temperature=0.4,
            )

            queries = result.get("queries", [])
            if not queries:
                logger.warning("LLM returned no queries, using fallback")
                return self._fallback_queries(metadata)

            logger.info("Generated %d search queries", len(queries))
            return queries[:12]

        except Exception as e:
            logger.error("Query generation failed: %s", e)
            return self._fallback_queries(metadata)

    def _fallback_queries(self, metadata: PaperMetadata) -> list[str]:
        """Generate basic queries from metadata when LLM fails.

        Args:
            metadata: Paper metadata.

        Returns:
            List of fallback search queries.
        """
        queries = [metadata.title]

        if metadata.keywords:
            queries.append(" ".join(metadata.keywords))
            for kw in metadata.keywords[:3]:
                queries.append(f"{kw} education")

        # Extract key phrases from abstract
        if metadata.abstract:
            words = metadata.abstract.split()[:20]
            queries.append(" ".join(words))

        logger.info("Using %d fallback queries", len(queries))
        return queries
