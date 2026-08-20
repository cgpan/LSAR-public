"""Venue auto-detection logic.

Classifies papers into one of four venues (AIED, EDM, L@S, LAK)
using a combination of heuristic signals and LLM-based analysis.
"""

from __future__ import annotations

from lsar.models import PaperMetadata, VenueClassification
from lsar.utils.file_io import read_yaml
from lsar.utils.llm_client import LLMClient
from lsar.utils.logger import get_logger

logger = get_logger("lsar.stage2.classifier")

# Page count heuristics (including references)
_PAGE_HINTS = {
    "AIED": {"full": 14, "short": 8},
    "EDM": {"full": 10, "short": 6},  # refs excluded, so actual might be higher
    "L@S": {"full": 10, "short": 4},  # refs excluded
    "LAK": {"full": 16, "short": 10},
}

# Format detection keywords
_FORMAT_MARKERS = {
    "AIED": ["lncs", "springer", "lecture notes"],
    "EDM": ["educational data mining", "edm template"],
    "L@S": ["learning at scale", "acm"],
    "LAK": ["learning analytics", "acm"],
}


class VenueClassifier:
    """Classifies a paper to one of the four target venues."""

    def __init__(self, config: dict, llm_client: LLMClient):
        """Initialize with config and LLM client.

        Args:
            config: Configuration dictionary with 'venues' section.
            llm_client: LLM client for semantic classification.
        """
        self.config = config
        self.llm_client = llm_client
        self.venue_criteria = self._load_all_venue_criteria(config)

    def classify(
        self,
        markdown_text: str,
        metadata: PaperMetadata,
    ) -> VenueClassification:
        """Classify the paper into the most appropriate venue.

        Uses a two-pronged approach:
        1. Heuristic scoring (page count, format markers, keyword overlap)
        2. LLM-based classification (semantic analysis of content)

        Args:
            markdown_text: Full paper in Markdown.
            metadata: Extracted paper metadata.

        Returns:
            VenueClassification with venue, confidence, and reasoning.
        """
        logger.info("Classifying venue for: %s", metadata.title[:60])

        # Heuristic scoring
        heuristic_scores = self._heuristic_classification(markdown_text, metadata)
        logger.debug("Heuristic scores: %s", heuristic_scores)

        # LLM-based classification
        llm_result = self._llm_classification(markdown_text, metadata)
        logger.debug("LLM classification: %s", llm_result)

        # Combine results
        llm_venue = llm_result.get("venue", "")
        llm_confidence = llm_result.get("confidence", 0.5)
        llm_reasoning = llm_result.get("reasoning", "")
        llm_track = llm_result.get("track")

        # If heuristic and LLM agree, boost confidence
        heuristic_top = max(heuristic_scores, key=heuristic_scores.get)
        if heuristic_top == llm_venue:
            combined_confidence = min(1.0, llm_confidence + 0.1)
        else:
            combined_confidence = max(0.3, llm_confidence - 0.15)

        known = set(self.venue_criteria.keys()) or {"AIED", "EDM", "L@S", "LAK"}
        venue = llm_venue if llm_venue in known else heuristic_top
        track = llm_track if venue == "AIED" else None

        result = VenueClassification(
            venue=venue,
            confidence=round(combined_confidence, 2),
            reasoning=llm_reasoning,
            track=track,
        )

        if result.confidence < 0.7:
            logger.warning(
                "Low venue classification confidence (%.2f) for '%s'. Flagging for human review.",
                result.confidence,
                metadata.title[:60],
            )

        logger.info("Venue classified: %s (confidence: %.2f)", result.venue, result.confidence)
        return result

    def _heuristic_classification(
        self,
        markdown_text: str,
        metadata: PaperMetadata,
    ) -> dict[str, float]:
        """Score each venue 0-1 based on heuristic signals.

        Args:
            markdown_text: Full paper text.
            metadata: Paper metadata.

        Returns:
            Dict mapping venue name to score (0-1).
        """
        scores = {"AIED": 0.0, "EDM": 0.0, "L@S": 0.0, "LAK": 0.0}
        text_lower = markdown_text[:3000].lower()

        # Page count scoring
        for venue, pages in _PAGE_HINTS.items():
            if metadata.page_count > 0:
                full_diff = abs(metadata.page_count - pages["full"])
                if full_diff <= 2:
                    scores[venue] += 0.3
                elif full_diff <= 4:
                    scores[venue] += 0.1

        # Format marker scoring
        for venue, markers in _FORMAT_MARKERS.items():
            for marker in markers:
                if marker in text_lower:
                    scores[venue] += 0.2

        # Topic keyword overlap
        for venue, criteria in self.venue_criteria.items():
            topics = criteria.get("topics", [])
            if not topics:
                # Check tracks for AIED
                for track in criteria.get("tracks", []):
                    topics.extend(track.get("topics", []))
            # Also check standing topics for LAK
            for st in criteria.get("standing_topics", []):
                topics.extend(st.get("topics", []))
            for tt in criteria.get("theme_topics", []):
                if isinstance(tt, str):
                    topics.append(tt)

            for topic in topics:
                topic_words = topic.lower().split()
                if any(word in text_lower for word in topic_words if len(word) > 4):
                    scores[venue] += 0.05

        # Normalize scores to 0-1
        max_score = max(scores.values()) or 1.0
        return {v: round(s / max_score, 2) for v, s in scores.items()}

    def _llm_classification(
        self,
        markdown_text: str,
        metadata: PaperMetadata,
    ) -> dict:
        """Use LLM to classify the paper's venue.

        Args:
            markdown_text: Full paper text.
            metadata: Paper metadata.

        Returns:
            Dict with 'venue', 'confidence', 'reasoning', and optionally 'track'.
        """
        # Build condensed venue summaries
        venue_summaries = []
        for venue, criteria in self.venue_criteria.items():
            abbrev = criteria.get("venue", {}).get("abbreviation", venue)
            theme = criteria.get("venue", {}).get("theme", "")
            topics = criteria.get("topics", [])
            if not topics:
                for track in criteria.get("tracks", []):
                    topics.extend(track.get("topics", []))
                for st in criteria.get("standing_topics", []):
                    topics.extend(st.get("topics", []))
                for tt in criteria.get("theme_topics", []):
                    if isinstance(tt, str):
                        topics.append(tt)
            topics_str = "; ".join(topics[:10])
            venue_summaries.append(f"**{abbrev}**: {theme}. Topics: {topics_str}")

        venues_text = "\n".join(venue_summaries)

        # Use only abstract, keywords, and section titles to minimize tokens
        sections_text = ", ".join(metadata.sections[:15])
        keywords_text = ", ".join(metadata.keywords) if metadata.keywords else "none"

        prompt = f"""Classify this academic paper into the most appropriate venue.

## Available Venues
{venues_text}

## Paper Information
**Title**: {metadata.title}
**Abstract**: {metadata.abstract}
**Keywords**: {keywords_text}
**Sections**: {sections_text}
**Page count**: {metadata.page_count}

## Instructions
1. Analyze the paper's topic, methods, and framing.
2. Match against the venue scopes above.
3. If the paper fits AIED, also identify the track (Track 1, 2, or 3).
4. Return a JSON object with:
   - "venue": one of "AIED", "EDM", "L@S", "LAK"
   - "confidence": float 0.0-1.0
   - "reasoning": brief explanation (2-3 sentences)
   - "track": string or null (only for AIED)

Return ONLY the JSON object."""

        try:
            return self.llm_client.generate_json(
                prompt=prompt,
                system_prompt=(
                    "You are an expert in educational data mining "
                    "and learning analytics conferences."
                ),
                max_tokens=512,
                temperature=0.2,
            )
        except Exception as e:
            logger.error("LLM venue classification failed: %s", e)
            return {
                "venue": "EDM",
                "confidence": 0.3,
                "reasoning": f"LLM classification failed: {e}",
            }

    def _load_all_venue_criteria(self, config: dict) -> dict[str, dict]:
        """Load all venue criteria YAML files.

        Args:
            config: Configuration with 'venues' section.

        Returns:
            Dict mapping venue name to criteria dict.
        """
        criteria = {}
        from lsar.utils.file_io import get_project_root

        root = get_project_root()
        for venue_entry in config.get("venues", []):
            name = venue_entry["name"]
            filepath = root / venue_entry["criteria_file"]
            if filepath.exists():
                criteria[name] = read_yaml(filepath)
            else:
                logger.warning("Venue criteria file not found: %s", filepath)
        return criteria
