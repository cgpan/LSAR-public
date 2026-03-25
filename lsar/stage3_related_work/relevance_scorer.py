"""LLM-based relevance scoring of candidate papers.

Scores candidate papers against the submitted paper using batched
LLM calls for efficiency.
"""

from __future__ import annotations

from lsar.models import CandidatePaper
from lsar.utils.llm_client import LLMClient
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage3.relevance_scorer")


class RelevanceScorer:
    """Scores relevance of candidate papers against the submitted paper."""

    BATCH_SIZE = 8  # Candidates per LLM call

    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def score(
        self,
        paper_abstract: str,
        candidates: list[CandidatePaper],
        top_k: int = 15,
    ) -> list[tuple[CandidatePaper, float]]:
        """Score relevance of each candidate paper.

        Batches candidates to reduce LLM calls.

        Args:
            paper_abstract: Abstract of the paper being reviewed.
            candidates: List of candidate papers to score.
            top_k: Number of top-scoring papers to return.

        Returns:
            List of (paper, score) tuples, sorted by score descending.
        """
        logger.info("Scoring relevance of %d candidates", len(candidates))

        all_scored: list[tuple[CandidatePaper, float]] = []

        # Process in batches
        for i in range(0, len(candidates), self.BATCH_SIZE):
            batch = candidates[i : i + self.BATCH_SIZE]
            batch_scores = self._score_batch(paper_abstract, batch)
            all_scored.extend(batch_scores)

        # Sort by score descending
        all_scored.sort(key=lambda x: x[1], reverse=True)

        result = all_scored[:top_k]
        logger.info(
            "Top %d scores: %s",
            len(result),
            [f"{p.title[:30]}={s:.1f}" for p, s in result[:5]],
        )
        return result

    def _score_batch(
        self,
        paper_abstract: str,
        batch: list[CandidatePaper],
    ) -> list[tuple[CandidatePaper, float]]:
        """Score a batch of candidates in a single LLM call.

        Args:
            paper_abstract: Abstract of the submitted paper.
            batch: Batch of candidate papers to score.

        Returns:
            List of (paper, score) tuples.
        """
        # Build candidate descriptions
        candidates_text = ""
        for idx, paper in enumerate(batch):
            abstract_snippet = (
                (paper.abstract[:300] + "...") if len(paper.abstract) > 300 else paper.abstract
            )
            candidates_text += (
                f"\n[{idx}] **{paper.title}** ({paper.year}, {paper.venue})\n"
                f"Abstract: {abstract_snippet}\n"
            )

        prompt = f"""Rate the relevance of each candidate paper to the \
submitted paper on a 0-10 scale.

## Submitted Paper Abstract
{paper_abstract}

## Candidate Papers
{candidates_text}

## Instructions
For each candidate, provide a relevance score (0-10):
- 9-10: Directly addresses the same problem/method
- 7-8: Closely related topic or method
- 5-6: Partially related
- 3-4: Tangentially related
- 0-2: Not relevant

Return a JSON object: {{"scores": [{{"index": 0, "score": 7}}, ...]}}"""

        try:
            result = self.llm_client.generate_json(
                prompt=prompt,
                system_prompt="You are an expert academic researcher scoring paper relevance.",
                max_tokens=2048,
                temperature=0.2,
            )

            scores_list = result.get("scores", [])
            scored = []
            for entry in scores_list:
                idx = entry.get("index", -1)
                score = entry.get("score", 0)
                if 0 <= idx < len(batch):
                    scored.append((batch[idx], float(score)))

            # Add any unscored papers with score 0
            scored_indices = {entry.get("index") for entry in scores_list}
            for idx, paper in enumerate(batch):
                if idx not in scored_indices:
                    scored.append((paper, 0.0))

            return scored

        except Exception as e:
            logger.error("Batch relevance scoring failed: %s", e)
            # Return all papers with default mid-range score
            return [(paper, 5.0) for paper in batch]
