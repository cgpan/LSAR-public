"""Search execution across academic databases.

Runs generated queries against all enabled search backends
and returns deduplicated candidate papers.
"""

from __future__ import annotations

from lsar.models import CandidatePaper
from lsar.utils.logger import get_logger
from lsar.utils.search_client import UnifiedSearchClient

logger = get_logger("lsar.stage3.search_executor")


class SearchExecutor:
    """Executes search queries across all backends."""

    def __init__(self, search_client: UnifiedSearchClient):
        self.search_client = search_client

    def execute(
        self,
        queries: list[str],
        max_candidates: int = 50,
    ) -> list[CandidatePaper]:
        """Run all queries and return deduplicated candidates.

        Args:
            queries: List of search query strings.
            max_candidates: Maximum total candidates to return.

        Returns:
            Deduplicated list of CandidatePaper, sorted by citation count.
        """
        logger.info("Executing %d queries across search backends", len(queries))

        results = self.search_client.search_all(queries)

        logger.info("Search returned %d candidate papers", len(results))
        return results[:max_candidates]
