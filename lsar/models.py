"""Shared data models for inter-stage communication.

All pipeline stages exchange data through these dataclasses,
which support JSON serialization for intermediate storage.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class PaperMetadata:
    """Metadata extracted from a paper in Stage 1."""

    title: str
    abstract: str
    keywords: list[str] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)
    page_count: int = 0
    raw_text_length: int = 0
    ingestion_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> PaperMetadata:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class VenueClassification:
    """Venue classification result from Stage 2."""

    venue: str
    confidence: float
    reasoning: str
    track: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> VenueClassification:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class CandidatePaper:
    """A candidate related paper retrieved during Stage 3."""

    title: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    year: int = 0
    venue: str = ""
    doi: Optional[str] = None
    url: Optional[str] = None
    citation_count: Optional[int] = None
    source: str = ""  # "semantic_scholar", "arxiv", "web"
    full_text_available: bool = False
    arxiv_id: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> CandidatePaper:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class ScoredPaper:
    """A candidate paper with its relevance score and optional summary."""

    paper: CandidatePaper
    relevance_score: float = 0.0
    summary: str = ""

    def to_dict(self) -> dict:
        return {
            "paper": self.paper.to_dict(),
            "relevance_score": self.relevance_score,
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ScoredPaper:
        return cls(
            paper=CandidatePaper.from_dict(data["paper"]),
            relevance_score=data.get("relevance_score", 0.0),
            summary=data.get("summary", ""),
        )


@dataclass
class RelatedWork:
    """Related work retrieval results from Stage 3."""

    scored_papers: list[ScoredPaper] = field(default_factory=list)
    #: How Stage 3's summaries went (see Summarizer.health): requested,
    #: summarized, failed, empty_answers, no_abstract, degraded. Empty
    #: when unknown: a related_works.json written before it existed, or
    #: a Stage 3 that failed outright.
    summary_health: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "scored_papers": [sp.to_dict() for sp in self.scored_papers],
            "summary_health": dict(self.summary_health),
        }

    @classmethod
    def from_dict(cls, data: dict) -> RelatedWork:
        return cls(
            scored_papers=[ScoredPaper.from_dict(sp) for sp in data.get("scored_papers", [])],
            summary_health=dict(data.get("summary_health") or {}),
        )

    def top_papers(self, k: int = 5) -> list[ScoredPaper]:
        """Return top-k papers by relevance score."""
        return sorted(self.scored_papers, key=lambda sp: sp.relevance_score, reverse=True)[:k]


@dataclass
class DimensionalScore:
    """A single dimension score from Stage 5."""

    name: str
    score: int  # 1-10
    justification: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> DimensionalScore:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class ReviewScores:
    """Combined scoring results from Stage 5."""

    dimensions: list[DimensionalScore] = field(default_factory=list)
    overall_score: float = 0.0
    confidence_interval: tuple[float, float] = (0.0, 0.0)
    recommendation: str = ""

    def to_dict(self) -> dict:
        return {
            "dimensions": [d.to_dict() for d in self.dimensions],
            "overall_score": self.overall_score,
            "confidence_interval": list(self.confidence_interval),
            "recommendation": self.recommendation,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ReviewScores:
        ci = data.get("confidence_interval", [0.0, 0.0])
        return cls(
            dimensions=[DimensionalScore.from_dict(d) for d in data.get("dimensions", [])],
            overall_score=data.get("overall_score", 0.0),
            confidence_interval=tuple(ci) if isinstance(ci, list) else ci,
            recommendation=data.get("recommendation", ""),
        )


@dataclass
class ReviewOutput:
    """Structured review output from Stage 4."""

    paper_summary: str = ""
    relevance_assessment: dict = field(default_factory=dict)
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    related_work_comparison: str = ""
    questions_for_authors: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    minor_issues: list[str] = field(default_factory=list)
    raw_markdown: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ReviewOutput:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
