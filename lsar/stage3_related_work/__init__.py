"""Stage 3: Related Work Retrieval and Grounding.

Generates search queries, retrieves candidate papers from multiple
academic search APIs, scores relevance, and summarizes top results.
"""

from __future__ import annotations

from pathlib import Path

from lsar.models import PaperMetadata, RelatedWork, ScoredPaper
from lsar.stage3_related_work.query_generator import QueryGenerator
from lsar.stage3_related_work.relevance_scorer import RelevanceScorer
from lsar.stage3_related_work.search_executor import SearchExecutor
from lsar.stage3_related_work.summarizer import Summarizer
from lsar.utils.file_io import write_json
from lsar.utils.llm_client import LLMClient
from lsar.utils.logger import get_logger
from lsar.utils.search_client import UnifiedSearchClient

logger = get_logger("lsar.stage3")


def run_stage3(
    markdown_text: str,
    metadata: PaperMetadata,
    output_dir: Path,
    config: dict,
    llm_client: LLMClient,
    search_client: UnifiedSearchClient,
) -> RelatedWork:
    """Run Stage 3: Related Work Retrieval.

    Args:
        markdown_text: Full paper in Markdown.
        metadata: Paper metadata from Stage 1.
        output_dir: Directory to save intermediate outputs.
        config: Configuration dictionary.
        llm_client: LLM client.
        search_client: Unified search client.

    Returns:
        RelatedWork with scored and summarized papers.
    """
    search_config = config.get("search", {})
    max_candidates = search_config.get("max_candidate_papers", 50)
    top_k_relevant = search_config.get("top_k_relevant", 15)
    top_k_detailed = search_config.get("top_k_detailed_summary", 5)

    # Step 1: Generate queries
    logger.info("Stage 3.1: Generating search queries")
    query_gen = QueryGenerator(llm_client)
    queries = query_gen.generate_queries(markdown_text, metadata)

    # Step 2: Execute searches
    logger.info("Stage 3.2: Executing searches (%d queries)", len(queries))
    executor = SearchExecutor(search_client)
    candidates = executor.execute(queries, max_candidates=max_candidates)

    # Step 3: Score relevance
    logger.info("Stage 3.3: Scoring relevance (%d candidates)", len(candidates))
    scorer = RelevanceScorer(llm_client)
    scored = scorer.score(metadata.abstract, candidates, top_k=top_k_relevant)

    # Step 4: Summarize top papers
    logger.info("Stage 3.4: Summarizing top %d papers", top_k_detailed)
    summarizer = Summarizer(llm_client)
    summaries = summarizer.summarize_top_papers(scored, metadata.abstract, top_k_detailed)

    # Build RelatedWork result
    scored_papers = []
    for paper, score in scored:
        scored_papers.append(
            ScoredPaper(
                paper=paper,
                relevance_score=score,
                summary=summaries.get(paper.title, ""),
            )
        )

    related_work = RelatedWork(scored_papers=scored_papers, summary_health=summarizer.health)

    # Save output
    write_json(output_dir / "related_works.json", related_work.to_dict())

    logger.info("Stage 3 complete: %d related papers found", len(scored_papers))
    return related_work
