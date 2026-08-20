"""AERA Open anchor fetcher (Option C dual-target, policy venue family).

AERA Open is SAGE-hosted (journals.sagepub.com, code ERO), NOT OJS, so
calibration_fetch_ojs.py does not apply. Route used here is the PROVEN
one from the H2 investigation: the ERIC API indexes AERA Open (371
articles 2022-2025) and OA items are served unauthenticated at
files.eric.ed.gov/fulltext/{ERIC_ID}.pdf (e_fulltextauth == 1).

Usage:
    python scripts/calibration_fetch_aera_open.py [--max 12]
        [--years 2023 2024 2025]

Output: Papers/anchors_aera_open/aera_open_{ERIC_ID}.pdf

Network use is script-only; every URL helper below is a pure function so
tests can cover the routing logic offline.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from urllib.parse import quote

import requests

ERIC_API_BASE = "https://api.ies.ed.gov/eric/"
ERIC_FULLTEXT_BASE = "https://files.eric.ed.gov/fulltext/"
SOURCE_NAME = "AERA Open"
# Polite identification for an academic index. Set LSAR_CONTACT to your
# own address or URL; the default names the project, not a person, so
# that publishing this file does not publish someone's inbox.
CONTACT = os.environ.get(
    "LSAR_CONTACT", "https://github.com/cgpan/LSAR-public"
)
USER_AGENT = f"LSAR-calibration/1.0 (academic research; contact: {CONTACT})"
HEADERS = {"User-Agent": USER_AGENT}
FETCH_SLEEP_S = 2.0  # >= 2s between fetches (rate-limit courtesy)
MIN_PDF_BYTES = 200 * 1024  # AERA Open research articles are long
RESEARCH_MARKER = "Reports - Research"
NON_RESEARCH_TITLE_TOKENS = (
    "corrigendum",
    "erratum",
    "correction",
    "editorial",
    "retraction",
    "call for papers",
)


def eric_search_url(source: str, year: int, rows: int = 50, start: int = 0) -> str:
    """Build an ERIC API search URL for one source/year (pure function)."""
    query = f'source:"{source}" AND publicationdateyear:{year}'
    fields = ",".join(
        ["id", "title", "publicationdateyear", "publicationtype", "e_fulltextauth"]
    )
    return (
        f"{ERIC_API_BASE}?search={quote(query)}"
        f"&format=json&rows={rows}&start={start}&fields={quote(fields)}"
    )


def fulltext_url(eric_id: str) -> str:
    """Direct OA PDF URL for an ERIC record (pure function)."""
    return f"{ERIC_FULLTEXT_BASE}{eric_id}.pdf"


def anchor_filename(eric_id: str) -> str:
    """Local anchor filename for an ERIC record (pure function)."""
    return f"aera_open_{eric_id}.pdf"


def looks_like_non_research(title: str) -> bool:
    """True if a title marks an editorial/correction-type item (pure)."""
    lowered = title.lower()
    return any(token in lowered for token in NON_RESEARCH_TITLE_TOKENS)


def is_fetchable_research_article(doc: dict, years: tuple[int, ...]) -> bool:
    """True if an ERIC doc is a recent, OA-available research article.

    Requires: full text authorized (e_fulltextauth == 1), publication
    year in the requested window, 'Reports - Research' publication type
    (this is what excludes editorials/corrections/evaluative essays),
    and a title that does not look like a correction notice.
    """
    if doc.get("e_fulltextauth") != 1:
        return False
    if doc.get("publicationdateyear") not in years:
        return False
    pub_types = doc.get("publicationtype") or []
    if RESEARCH_MARKER not in pub_types:
        return False
    title = doc.get("title") or ""
    if not title or looks_like_non_research(title):
        return False
    return True


def search_year(year: int, rows: int = 50) -> list[dict]:
    """Query the ERIC API for one publication year (network)."""
    url = eric_search_url(SOURCE_NAME, year, rows=rows)
    resp = requests.get(url, timeout=60, headers=HEADERS)
    resp.raise_for_status()
    payload = resp.json()
    docs: list[dict] = payload.get("response", {}).get("docs", [])
    return docs


def fetch_pdf(eric_id: str, dest: Path) -> tuple[bool, str]:
    """Download one PDF; verify %PDF magic and minimum size (network).

    Returns (ok, message). On rejection nothing is left on disk.
    """
    url = fulltext_url(eric_id)
    try:
        resp = requests.get(url, timeout=120, headers=HEADERS)
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - report and continue
        return False, f"HTTP failure: {exc}"
    content = resp.content
    if not content.startswith(b"%PDF"):
        return False, "rejected: response is not a PDF"
    if len(content) < MIN_PDF_BYTES:
        return False, f"rejected: only {len(content) // 1024} KB (< 200 KB floor)"
    dest.write_bytes(content)
    return True, f"saved ({len(content) // 1024} KB)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch AERA Open anchors via ERIC")
    parser.add_argument("--max", type=int, default=12, dest="max_anchors")
    parser.add_argument(
        "--years", type=int, nargs="+", default=[2023, 2024, 2025]
    )
    args = parser.parse_args()
    years = tuple(sorted(args.years, reverse=True))  # newest first

    out_dir = Path(__file__).resolve().parent.parent / "Papers" / "anchors_aera_open"
    out_dir.mkdir(parents=True, exist_ok=True)

    fetched = 0
    seen: set[str] = set()
    for year in years:
        if fetched >= args.max_anchors:
            break
        try:
            docs = search_year(year)
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"[{year}] search failed: {exc}")
            continue
        print(f"[{year}] {len(docs)} records returned")
        for doc in docs:
            if fetched >= args.max_anchors:
                break
            eric_id = str(doc.get("id", ""))
            if not eric_id or eric_id in seen:
                continue
            seen.add(eric_id)
            if not is_fetchable_research_article(doc, years):
                continue
            dest = out_dir / anchor_filename(eric_id)
            title = (doc.get("title") or "")[:70]
            if dest.exists():
                fetched += 1
                print(f"  cached {dest.name} | {title}")
                continue
            ok, msg = fetch_pdf(eric_id, dest)
            status = "OK " if ok else "FAIL"
            print(f"  {status} {anchor_filename(eric_id)} | {msg} | {title}")
            if ok:
                fetched += 1
            time.sleep(FETCH_SLEEP_S)
    print(f"total anchors on disk: {fetched} (target {args.max_anchors})")


if __name__ == "__main__":
    main()
