"""Unified search client for academic paper retrieval.

Supports Semantic Scholar, arXiv, and web search (Tavily/SerpAPI)
with deduplication across sources.
"""

from __future__ import annotations

import os
import time
from difflib import SequenceMatcher
from typing import Optional

import httpx

from lsar.models import CandidatePaper
from lsar.utils.logger import get_logger
from lsar.utils.retry import retry_api_call
from lsar.utils.api_keys import TavilyKeyPool, is_key_failure

logger = get_logger("lsar.search_client")


class SemanticScholarSearcher:
    """Search adapter for the Semantic Scholar API."""

    BASE_URL = "https://api.semanticscholar.org/graph/v1/paper/search"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")
        self.headers = {}
        if self.api_key:
            self.headers["x-api-key"] = self.api_key

    @retry_api_call()
    def search(self, query: str, max_results: int = 20) -> list[CandidatePaper]:
        """Search Semantic Scholar for papers matching a query.

        Args:
            query: Search query string.
            max_results: Maximum number of results to return.

        Returns:
            List of CandidatePaper objects.
        """
        params = {
            "query": query,
            "limit": min(max_results, 100),
            "fields": (
                "title,authors,abstract,year,venue,externalIds,citationCount,isOpenAccess,url"
            ),
        }
        logger.debug("Semantic Scholar search: %s", query)

        with httpx.Client(timeout=30.0) as client:
            resp = client.get(self.BASE_URL, params=params, headers=self.headers)
            resp.raise_for_status()
            data = resp.json()

        papers = []
        for item in data.get("data", []):
            if not item.get("title"):
                continue
            ext_ids = item.get("externalIds") or {}
            papers.append(
                CandidatePaper(
                    title=item["title"],
                    authors=[a.get("name", "") for a in (item.get("authors") or [])],
                    abstract=item.get("abstract") or "",
                    year=item.get("year") or 0,
                    venue=item.get("venue") or "",
                    doi=ext_ids.get("DOI"),
                    url=item.get("url") or "",
                    citation_count=item.get("citationCount"),
                    source="semantic_scholar",
                    full_text_available=bool(item.get("isOpenAccess")),
                    arxiv_id=ext_ids.get("ArXiv"),
                )
            )

        logger.info("Semantic Scholar returned %d results for: %s", len(papers), query[:60])
        return papers


class ArxivSearcher:
    """Search adapter for the arXiv API."""

    def __init__(self):
        pass

    @retry_api_call()
    def search(self, query: str, max_results: int = 15) -> list[CandidatePaper]:
        """Search arXiv for papers matching a query.

        Args:
            query: Search query string.
            max_results: Maximum number of results to return.

        Returns:
            List of CandidatePaper objects.
        """
        import arxiv

        logger.debug("arXiv search: %s", query)

        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )

        papers = []
        client = arxiv.Client()
        for result in client.results(search):
            arxiv_id = result.entry_id.split("/abs/")[-1] if result.entry_id else ""
            papers.append(
                CandidatePaper(
                    title=result.title,
                    authors=[a.name for a in result.authors],
                    abstract=result.summary or "",
                    year=result.published.year if result.published else 0,
                    venue="arXiv",
                    doi=result.doi,
                    url=result.entry_id or "",
                    citation_count=None,
                    source="arxiv",
                    full_text_available=True,
                    arxiv_id=arxiv_id,
                )
            )

        logger.info("arXiv returned %d results for: %s", len(papers), query[:60])
        # Respect arXiv rate limit
        time.sleep(3)
        return papers


class WebSearcher:
    """Search adapter for web search APIs (Tavily or SerpAPI)."""

    def __init__(self, provider: str = "tavily", api_key: Optional[str] = None):
        self.provider = provider
        if provider == "tavily":
            # Three keys ship in .env; one name meant only the last was visible.
            self.pool = (
                TavilyKeyPool.from_env() if not api_key
                else TavilyKeyPool.from_env({"TAVILY_API_KEY": api_key})
            )
            self.api_key = self.pool.current() or ""
        else:
            self.api_key = api_key or os.environ.get("SERPAPI_API_KEY", "")

    @retry_api_call()
    def search(self, query: str, max_results: int = 10) -> list[CandidatePaper]:
        """Search the web for academic papers.

        Args:
            query: Search query string.
            max_results: Maximum number of results to return.

        Returns:
            List of CandidatePaper objects.
        """
        if self.provider == "tavily":
            return self._search_tavily(query, max_results)
        else:
            logger.warning("SerpAPI not yet implemented, skipping web search")
            return []

    def _search_tavily(self, query: str, max_results: int) -> list[CandidatePaper]:
        """Search Tavily, rotating keys, then falling back to DeepSeek.

        A dead key (401/402/403/429, or a quota body) retires its SLOT and the
        next key is tried. When every slot is spent the search does not stop:
        DeepSeek exposes the same capability on the key the project already
        has, so related-work discovery degrades to another engine instead of
        to nothing.
        """
        if not getattr(self, "pool", None):
            logger.warning("No Tavily key configured; using DeepSeek search")
            return self._search_deepseek(query, max_results)

        academic_query = f"academic paper {query}"
        while True:
            key = self.pool.current()
            if key is None:
                logger.warning(
                    "Every Tavily key is spent; falling back to DeepSeek search"
                )
                return self._search_deepseek(query, max_results)
            try:
                with httpx.Client(timeout=30.0) as client:
                    resp = client.post(
                        "https://api.tavily.com/search",
                        json={
                            "api_key": key,
                            "query": academic_query,
                            "max_results": max_results,
                            "search_depth": "advanced",
                            "include_domains": [
                                "arxiv.org",
                                "semanticscholar.org",
                                "dl.acm.org",
                                "scholar.google.com",
                                "link.springer.com",
                            ],
                        },
                    )
            except httpx.HTTPError as error:
                logger.warning(
                    "Tavily request failed (%s); trying the next key",
                    type(error).__name__,
                )
                self.pool.mark_exhausted(f"transport: {type(error).__name__}")
                continue

            if is_key_failure(resp.status_code, resp.text):
                self.pool.mark_exhausted(f"HTTP {resp.status_code}")
                continue
            resp.raise_for_status()
            data = resp.json()
            break

        papers = []
        for result in data.get("results", []):
            papers.append(
                CandidatePaper(
                    title=result.get("title", ""),
                    abstract=result.get("content", "")[:500],
                    url=result.get("url", ""),
                    source="web",
                )
            )

        logger.info(
            "Tavily (%s) returned %d results for: %s",
            self.pool.current_name(),
            len(papers),
            query[:60],
        )
        return papers

    def _search_deepseek(self, query: str, max_results: int) -> list[CandidatePaper]:
        """Search with DeepSeek (POST /v1/tools/search) when Tavily is spent.

        Same bearer key as generation. The response shape mirrors Tavily's
        closely enough that related-work scoring cannot tell the difference:
        title, url, and a summary or content excerpt.
        """
        key = os.environ.get("DEEPSEEK_API_KEY", "")
        base = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        base = base.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        if not key:
            logger.warning("No DeepSeek key either; web search unavailable")
            return []

        payload = {
            "query": f"academic paper {query}",
            "count": max(1, min(int(max_results), 50)),
            "need_content": True,
        }
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    f"{base}/v1/tools/search",
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as error:
            logger.warning(
                "DeepSeek search failed (%s); skipping web search",
                type(error).__name__,
            )
            return []

        papers = []
        for result in data.get("results", []):
            text = result.get("summary") or result.get("content") or ""
            papers.append(
                CandidatePaper(
                    title=result.get("title", ""),
                    abstract=text[:500],
                    url=result.get("url", ""),
                    source="web:deepseek",
                )
            )
        logger.info("DeepSeek returned %d results for: %s", len(papers), query[:60])
        return papers

def _title_similarity(a: str, b: str) -> float:
    """Compute fuzzy title similarity between two strings."""
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


class UnifiedSearchClient:
    """Dispatches searches to all enabled backends and deduplicates."""

    def __init__(self, config: dict):
        """Initialize with search configuration.

        Args:
            config: Full config dict with 'search' section.
        """
        search_config = config.get("search", {})
        self.searchers: list[tuple[str, object]] = []

        if search_config.get("semantic_scholar", {}).get("enabled", True):
            self.searchers.append(
                (
                    "semantic_scholar",
                    SemanticScholarSearcher(),
                )
            )
            self._ss_max = search_config.get("semantic_scholar", {}).get(
                "max_results_per_query", 20
            )

        if search_config.get("arxiv", {}).get("enabled", True):
            self.searchers.append(("arxiv", ArxivSearcher()))
            self._arxiv_max = search_config.get("arxiv", {}).get("max_results_per_query", 15)

        if search_config.get("web_search", {}).get("enabled", True):
            provider = search_config.get("web_search", {}).get("provider", "tavily")
            self.searchers.append(("web", WebSearcher(provider=provider)))
            self._web_max = search_config.get("web_search", {}).get("max_results_per_query", 10)

        self.max_candidates = search_config.get("max_candidate_papers", 50)

    def search_all(self, queries: list[str]) -> list[CandidatePaper]:
        """Execute all queries across all enabled backends.

        Args:
            queries: List of search query strings.

        Returns:
            Deduplicated list of CandidatePaper, sorted by citation count.
        """
        all_papers: list[CandidatePaper] = []

        for query in queries:
            for name, searcher in self.searchers:
                try:
                    if name == "semantic_scholar":
                        results = searcher.search(query, max_results=self._ss_max)
                    elif name == "arxiv":
                        results = searcher.search(query, max_results=self._arxiv_max)
                    else:
                        results = searcher.search(query, max_results=self._web_max)
                    all_papers.extend(results)
                except Exception as e:
                    logger.error("Search failed for %s with query '%s': %s", name, query[:60], e)

        deduped = self._deduplicate(all_papers)
        # Sort by citation count (descending), papers without counts last
        deduped.sort(key=lambda p: p.citation_count or 0, reverse=True)
        result = deduped[: self.max_candidates]
        logger.info(
            "Unified search: %d total -> %d deduped -> %d returned",
            len(all_papers),
            len(deduped),
            len(result),
        )
        return result

    def _deduplicate(self, papers: list[CandidatePaper]) -> list[CandidatePaper]:
        """Remove duplicate papers by DOI or fuzzy title match.

        Args:
            papers: List of papers possibly containing duplicates.

        Returns:
            Deduplicated list, preferring entries with more metadata.
        """
        seen_dois: set[str] = set()
        unique: list[CandidatePaper] = []

        for paper in papers:
            # Skip empty titles
            if not paper.title.strip():
                continue

            # Deduplicate by DOI
            if paper.doi:
                doi_lower = paper.doi.lower()
                if doi_lower in seen_dois:
                    continue
                seen_dois.add(doi_lower)

            # Deduplicate by fuzzy title match
            is_dup = False
            for existing in unique:
                if _title_similarity(paper.title, existing.title) > 0.9:
                    is_dup = True
                    # Keep the one with more metadata
                    if (paper.citation_count or 0) > (existing.citation_count or 0):
                        unique.remove(existing)
                        unique.append(paper)
                    break

            if not is_dup:
                unique.append(paper)

        return unique
