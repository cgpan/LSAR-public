"""Three-layer citation verification for LLM-generated references.

Prevents hallucinated citations from appearing in the final review
report by verifying each cited paper through three layers:

  Layer 1 — Stage 3 match: exact author-surname + year match against
            papers retrieved by the search pipeline.
  Layer 2 — CrossRef lookup: query the CrossRef API to confirm the
            paper exists in the scholarly record.
  Layer 3 — Jaccard title similarity: fuzzy title match against Stage 3
            papers to detect near-duplicates or paraphrased titles.

Verification statuses:
  VERIFIED     — confirmed real via Layer 1 or Layer 2.
  SUSPICIOUS   — high title overlap with a known paper but no exact match.
  HALLUCINATED — no evidence the paper exists; dropped from the report.
"""

from __future__ import annotations

import re
import time
from difflib import SequenceMatcher
from typing import Optional

import httpx

from lsar import __version__
from lsar.models import RelatedWork, ScoredPaper
from lsar.utils.logger import get_logger

logger = get_logger("lsar.citation_verifier")

# CrossRef polite-pool endpoint
_CROSSREF_API = "https://api.crossref.org/works"
_CROSSREF_TIMEOUT = 8.0  # seconds per request
_CROSSREF_RATE_LIMIT_SLEEP = 1.0  # seconds between requests

# Jaccard thresholds
_JACCARD_SUSPICIOUS_THRESHOLD = 0.50
_JACCARD_VERIFIED_THRESHOLD = 0.80


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def tokenize_title(title: str) -> set[str]:
    """Tokenize a paper title into a set of lowercase alphanumeric words.

    Strips punctuation and normalizes to lowercase for comparison.
    """
    if not title:
        return set()
    # Remove punctuation, keep only word characters
    cleaned = re.sub(r"[^\w\s]", "", title.lower())
    return set(cleaned.split())


def jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Compute Jaccard similarity between two sets.

    Returns 0.0 if either set is empty.
    """
    if not set_a or not set_b:
        return 0.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)


# ---------------------------------------------------------------------------
# LLM reference parser
# ---------------------------------------------------------------------------


def parse_llm_references(llm_references: str) -> list[dict]:
    """Parse the LLM-generated 'Cited References' text into structured entries.

    Handles common citation formats produced by the LLM:
      - Author, A., & Author, B. (2024). *Title*. Venue. DOI: ...
      - Author et al. (2024). Title. Venue.
      - Bullet-list entries starting with '-'

    Returns:
        List of dicts with keys: authors, year, title, venue, doi.
    """
    if not llm_references.strip():
        return []

    entries: list[dict] = []

    # Split into individual reference entries.
    # Handles bullets (- ...), numbered (1. ...), and plain author lines.
    lines = llm_references.strip().split("\n")
    current_entry = ""
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current_entry:
                entries.append(current_entry)
                current_entry = ""
            continue
        # Strip leading bullet or numbering: "- ", "1. ", "2. ", etc.
        is_new_entry = bool(
            re.match(r"^[-*]\s+", stripped)
            or re.match(r"^\d+\.\s+", stripped)
            or (re.match(r"^[A-Z]", stripped) and current_entry)
        )
        if is_new_entry:
            if current_entry:
                entries.append(current_entry)
            # Strip bullet/number prefix
            cleaned = re.sub(r"^[-*]\s+", "", stripped)
            cleaned = re.sub(r"^\d+\.\s+", "", cleaned)
            current_entry = cleaned.strip()
        else:
            current_entry += " " + stripped
    if current_entry:
        entries.append(current_entry)

    parsed: list[dict] = []
    for entry in entries:
        ref = _parse_single_reference(entry)
        if ref and ref.get("title"):
            parsed.append(ref)

    return parsed


def _parse_single_reference(text: str) -> Optional[dict]:
    """Parse a single reference string into structured fields."""
    result: dict = {"authors": "", "year": 0, "title": "", "venue": "", "doi": ""}

    # Extract year: (2024) or , 2024
    year_match = re.search(r"\((\d{4})\)", text)
    if year_match:
        result["year"] = int(year_match.group(1))

    # Extract DOI
    doi_match = re.search(r"DOI:\s*(10\.\S+)", text, re.IGNORECASE)
    if doi_match:
        result["doi"] = doi_match.group(1).rstrip(".")

    # Extract title: look for *Title* (italic) or "Title" or text between year and venue
    # Try italic first
    italic_match = re.search(r"\*([^*]+)\*", text)
    if italic_match:
        result["title"] = italic_match.group(1).strip().rstrip(".")
    else:
        # Try to extract title as text between "). " and the next period+space or end
        if year_match:
            after_year = text[year_match.end() :].strip().lstrip(". ")
            # Title is typically the first sentence
            title_match = re.match(r"([^.]+(?:\.[^.\s])?[^.]*)", after_year)
            if title_match:
                result["title"] = title_match.group(1).strip().rstrip(".")

    # Extract authors: text before (year)
    if year_match:
        authors_text = text[: year_match.start()].strip().rstrip(",. ")
        result["authors"] = authors_text

    # Extract venue: text after title, before DOI
    if italic_match:
        after_title = text[italic_match.end() :].strip().lstrip(". ")
        # Remove DOI part
        after_title = re.sub(r"DOI:\s*\S+", "", after_title, flags=re.IGNORECASE)
        result["venue"] = after_title.strip().rstrip(".")
    elif year_match and result["title"]:
        # Venue is after the title
        title_end = text.find(result["title"]) + len(result["title"])
        remaining = text[title_end:].strip().lstrip(". ")
        remaining = re.sub(r"DOI:\s*\S+", "", remaining, flags=re.IGNORECASE)
        result["venue"] = remaining.strip().rstrip(".")

    return result if result["title"] else None


# ---------------------------------------------------------------------------
# Three-layer verification
# ---------------------------------------------------------------------------


def verify_paper_three_layers(
    paper_ref: dict,
    stage3_papers: list[ScoredPaper],
    crossref_enabled: bool = True,
) -> tuple[str, Optional[ScoredPaper]]:
    """Verify a single cited paper through three layers.

    Args:
        paper_ref: Parsed reference dict with keys: authors, year, title, venue, doi.
        stage3_papers: Papers from Stage 3 search results.
        crossref_enabled: Whether to query CrossRef (Layer 2).

    Returns:
        Tuple of (status, matched_scored_paper).
        status is one of: "VERIFIED", "SUSPICIOUS", "HALLUCINATED".
        matched_scored_paper is the matching ScoredPaper if found, else None.
    """
    title = paper_ref.get("title", "")
    year = paper_ref.get("year", 0)
    authors = paper_ref.get("authors", "")
    doi = paper_ref.get("doi", "")

    # --- Layer 1: Stage 3 match ---
    match = _layer1_stage3_match(paper_ref, stage3_papers)
    if match:
        logger.debug("Layer 1 VERIFIED: %s", title[:60])
        return "VERIFIED", match

    # --- Layer 2: CrossRef lookup ---
    if crossref_enabled and title:
        crossref_found = _layer2_crossref_lookup(title, authors, year, doi)
        if crossref_found:
            logger.debug("Layer 2 VERIFIED: %s", title[:60])
            return "VERIFIED", None

    # --- Layer 3: Jaccard title similarity ---
    status = _layer3_jaccard_similarity(title, stage3_papers)
    if status == "SUSPICIOUS":
        logger.debug("Layer 3 SUSPICIOUS: %s", title[:60])
    else:
        logger.info("HALLUCINATED citation dropped: %s (%d)", title[:60], year)
    return status, None


def _layer1_stage3_match(
    paper_ref: dict, stage3_papers: list[ScoredPaper]
) -> Optional[ScoredPaper]:
    """Layer 1: Match against Stage 3 search results by DOI, author+year, or title."""
    doi = paper_ref.get("doi", "")
    title = paper_ref.get("title", "")
    year = paper_ref.get("year", 0)
    authors = paper_ref.get("authors", "")

    for sp in stage3_papers:
        # DOI match (strongest signal)
        if doi and sp.paper.doi and doi.lower() == sp.paper.doi.lower():
            return sp

        # Author surname + year match
        if year and sp.paper.year == year:
            # Extract primary surname from the parsed authors string
            surname = _extract_primary_surname(authors)
            if surname:
                author_match = any(
                    surname.lower() in a.lower() for a in sp.paper.authors
                )
                if not author_match:
                    # Fuzzy fallback
                    author_match = any(
                        SequenceMatcher(
                            None, surname.lower(), a.split()[-1].lower()
                        ).ratio()
                        > 0.8
                        for a in sp.paper.authors
                        if a
                    )
                if author_match:
                    # Also check title similarity to avoid false positives
                    title_sim = SequenceMatcher(
                        None, title.lower(), sp.paper.title.lower()
                    ).ratio()
                    if title_sim > 0.5:
                        return sp

        # High title similarity alone (for cases with missing year/authors)
        if title:
            title_sim = SequenceMatcher(
                None, title.lower(), sp.paper.title.lower()
            ).ratio()
            if title_sim > 0.85:
                return sp

    return None


def _extract_primary_surname(authors_str: str) -> str:
    """Extract the primary (first) author surname from an authors string."""
    if not authors_str:
        return ""
    # Handle "Smith, J., & Jones, K." or "Smith et al." or "Smith & Jones"
    first_author = re.split(r"\s+et\s+al\.|\s*&\s*|,\s*(?=[A-Z])", authors_str)[0]
    # Get surname (first part before comma, or last word)
    parts = first_author.strip().split(",")
    if len(parts) >= 2:
        return parts[0].strip()  # "Smith, J." -> "Smith"
    # Single name: take last word as surname
    words = first_author.strip().split()
    return words[-1] if words else ""


def _layer2_crossref_lookup(
    title: str,
    authors: str,
    year: int,
    doi: str,
) -> bool:
    """Layer 2: Verify paper existence via CrossRef API.

    Returns True if CrossRef finds a matching paper.
    """
    try:
        # If we have a DOI, look it up directly
        if doi:
            resp = httpx.get(
                f"{_CROSSREF_API}/{doi}",
                timeout=_CROSSREF_TIMEOUT,
                headers={"User-Agent": f"LSAR/{__version__} (https://github.com/cgpan/LSAR)"},
            )
            if resp.status_code == 200:
                return True

        # Query by title
        query = title[:200]  # CrossRef query limit
        params = {
            "query.bibliographic": query,
            "rows": 3,
        }
        if year:
            params["filter"] = f"from-pub-date:{year},until-pub-date:{year}"

        time.sleep(_CROSSREF_RATE_LIMIT_SLEEP)
        resp = httpx.get(
            _CROSSREF_API,
            params=params,
            timeout=_CROSSREF_TIMEOUT,
            headers={"User-Agent": f"LSAR/{__version__} (https://github.com/cgpan/LSAR)"},
        )

        if resp.status_code != 200:
            logger.debug("CrossRef returned %d for: %s", resp.status_code, title[:50])
            return False

        data = resp.json()
        items = data.get("message", {}).get("items", [])
        if not items:
            return False

        # Check if any result closely matches our title
        title_tokens = tokenize_title(title)
        for item in items:
            cr_titles = item.get("title", [])
            for cr_title in cr_titles:
                cr_tokens = tokenize_title(cr_title)
                sim = jaccard_similarity(title_tokens, cr_tokens)
                if sim >= _JACCARD_VERIFIED_THRESHOLD:
                    return True

        return False

    except Exception as e:
        logger.debug("CrossRef lookup failed for '%s': %s", title[:50], e)
        return False


def _layer3_jaccard_similarity(
    title: str, stage3_papers: list[ScoredPaper]
) -> str:
    """Layer 3: Fuzzy title match via Jaccard similarity.

    Returns "SUSPICIOUS" if title is similar to any Stage 3 paper,
    "HALLUCINATED" otherwise.
    """
    if not title:
        return "HALLUCINATED"

    title_tokens = tokenize_title(title)
    if not title_tokens:
        return "HALLUCINATED"

    best_sim = 0.0
    for sp in stage3_papers:
        sp_tokens = tokenize_title(sp.paper.title)
        sim = jaccard_similarity(title_tokens, sp_tokens)
        if sim > best_sim:
            best_sim = sim

    if best_sim >= _JACCARD_SUSPICIOUS_THRESHOLD:
        return "SUSPICIOUS"
    return "HALLUCINATED"


# ---------------------------------------------------------------------------
# High-level verification API
# ---------------------------------------------------------------------------


def verify_cited_references(
    llm_references: str,
    related_work: RelatedWork,
    crossref_enabled: bool = True,
) -> list[dict]:
    """Parse and verify all citations in the LLM's reference block.

    Args:
        llm_references: Raw text of the LLM's '### Cited References' section.
        related_work: Stage 3 search results for verification.
        crossref_enabled: Whether to use CrossRef API (Layer 2).

    Returns:
        List of verified reference dicts, each augmented with:
          - verification_status: "VERIFIED" or "SUSPICIOUS"
          - matched_paper: ScoredPaper if matched to Stage 3, else None
        HALLUCINATED papers are excluded.
    """
    parsed_refs = parse_llm_references(llm_references)
    if not parsed_refs:
        return []

    logger.info("Verifying %d LLM-generated citations", len(parsed_refs))

    verified: list[dict] = []
    seen_dois: set[str] = set()
    seen_titles: set[str] = set()
    stats = {"VERIFIED": 0, "SUSPICIOUS": 0, "HALLUCINATED": 0}

    for ref in parsed_refs:
        # Deduplicate by DOI or normalized title
        ref_doi = (ref.get("doi") or "").lower().rstrip(".")
        ref_title = re.sub(r"[^\w\s]", "", (ref.get("title") or "").lower()).strip()

        if ref_doi and ref_doi in seen_dois:
            continue
        if ref_title and ref_title in seen_titles:
            continue

        status, matched = verify_paper_three_layers(
            ref, related_work.scored_papers, crossref_enabled
        )
        stats[status] = stats.get(status, 0) + 1

        if status != "HALLUCINATED":
            ref["verification_status"] = status
            ref["matched_paper"] = matched
            verified.append(ref)
            if ref_doi:
                seen_dois.add(ref_doi)
            if ref_title:
                seen_titles.add(ref_title)

    logger.info(
        "Citation verification: %d VERIFIED, %d SUSPICIOUS, %d HALLUCINATED (dropped)",
        stats["VERIFIED"],
        stats["SUSPICIOUS"],
        stats["HALLUCINATED"],
    )
    return verified
