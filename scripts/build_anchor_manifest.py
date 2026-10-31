#!/usr/bin/env python
"""Build a machine-readable manifest of the journal anchor corpus.

docs/journal_papers/ holds 80 papers across eight method journals, each with a
bibliography entry (title, authors, year, DOI, pages, PDF version) and a local
PDF. Re-anchoring a venue needs those papers as DATA -- path, venue, year, a
stable digest -- not as prose a person reads.

This script parses bibliography.md and the PDF tree, cross-checks them, and
writes calibration/journal_anchor_manifest.csv. It fails loudly if a
bibliography entry has no PDF or a PDF has no entry, because an anchor corpus
with a silent hole produces a threshold nobody can defend.

Usage:
    python scripts/build_anchor_manifest.py [--write]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPERS = ROOT / "docs" / "journal_papers"
BIBLIO = PAPERS / "bibliography.md"
OUT = ROOT / "calibration" / "journal_anchor_manifest.csv"

HEADING = re.compile(r"^### (?P<venue>[A-Za-z_]+)-(?P<number>\d+)\. (?P<title>.+)$")
DOI = re.compile(r"DOI: \[(?P<doi>[^\]]+)\]")
YEAR = re.compile(r"\((?P<year>\d{4})\)\.")
LOCAL = re.compile(r"\[Local PDF\]\((?P<path>[^)]+)\)")
PAGES = re.compile(r"(?P<pages>\d+)\s+pages")
VERSION = re.compile(r"PDF version: \*\*(?P<version>[^*]+)\*\*")


@dataclass
class Anchor:
    venue: str
    number: int
    title: str
    authors: str
    year: int
    doi: str
    pages: int | None
    version: str
    pdf: str
    sha256: str
    bytes: int


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def parse_bibliography(text: str) -> list[dict]:
    entries: list[dict] = []
    current: dict | None = None
    for line in text.splitlines():
        heading = HEADING.match(line)
        if heading:
            if current:
                entries.append(current)
            current = {
                "venue": heading.group("venue"),
                "number": int(heading.group("number")),
                "title": heading.group("title").strip(),
                "authors": "",
                "year": None,
                "doi": "",
                "pages": None,
                "version": "",
                "pdf": "",
            }
            continue
        if current is None:
            continue
        if not current["authors"] and ". (" in line and "*" in line:
            authors = line.split(". (")[0].strip()
            if authors and not authors.startswith("DOI"):
                current["authors"] = authors
        year = YEAR.search(line)
        if year and current["year"] is None:
            current["year"] = int(year.group("year"))
        doi = DOI.search(line)
        if doi and not current["doi"]:
            current["doi"] = doi.group("doi")
        local = LOCAL.search(line)
        if local and not current["pdf"]:
            current["pdf"] = local.group("path")
        pages = PAGES.search(line)
        if pages and current["pages"] is None:
            current["pages"] = int(pages.group("pages"))
        version = VERSION.search(line)
        if version and not current["version"]:
            current["version"] = version.group("version").strip()
    if current:
        entries.append(current)
    return entries


def build() -> tuple[list[Anchor], list[str]]:
    entries = parse_bibliography(BIBLIO.read_text(encoding="utf-8"))
    anchors: list[Anchor] = []
    problems: list[str] = []
    seen_paths: set[str] = set()
    for entry in entries:
        rel = entry["pdf"]
        if not rel:
            problems.append(f"{entry['venue']}-{entry['number']:02d}: no local PDF link")
            continue
        path = PAPERS / rel
        if not path.exists():
            problems.append(f"{entry['venue']}-{entry['number']:02d}: missing file {rel}")
            continue
        seen_paths.add(str(path.resolve()))
        anchors.append(
            Anchor(
                venue=entry["venue"],
                number=entry["number"],
                title=entry["title"],
                authors=entry["authors"],
                year=int(entry["year"] or 0),
                doi=entry["doi"],
                pages=entry["pages"],
                version=entry["version"],
                pdf=rel,
                sha256=_digest(path),
                bytes=path.stat().st_size,
            )
        )
    for path in sorted(PAPERS.glob("*/*.pdf")):
        if str(path.resolve()) not in seen_paths:
            problems.append(f"{path.relative_to(PAPERS)}: PDF with no bibliography entry")
    return anchors, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write the CSV")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    anchors, problems = build()
    by_venue: dict[str, int] = {}
    for anchor in anchors:
        by_venue[anchor.venue] = by_venue.get(anchor.venue, 0) + 1

    print(f"{len(anchors)} anchors across {len(by_venue)} venues")
    for venue, count in sorted(by_venue.items()):
        print(f"  {venue:16} {count:3d}")
    if problems:
        print(f"\n{len(problems)} problem(s):", file=sys.stderr)
        for problem in problems[:20]:
            print(f"  {problem}", file=sys.stderr)
        return 1
    if args.write:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(anchors[0]).keys()))
            writer.writeheader()
            for anchor in sorted(anchors, key=lambda a: (a.venue, a.number)):
                writer.writerow(asdict(anchor))
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
