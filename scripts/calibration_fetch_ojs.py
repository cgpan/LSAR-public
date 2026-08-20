"""Generic OA-OJS anchor fetcher (E2c).

Works for any open-access OJS journal (JEDM, JLA, ...): walks recent
issues, resolves article pages to PDF download URLs, saves anchors.

Usage: python scripts/calibration_fetch_ojs.py --base <OJS journal URL>
         --slug jla --max 10 [--issues 3]
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import requests

import argparse

HEADERS = {"User-Agent": "LSAR-calibration/1.0 (academic research)"}


def get(url: str) -> str:
    r = requests.get(url, timeout=60, headers=HEADERS)
    r.raise_for_status()
    return r.text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True,
                    help="OJS journal base URL incl. /index.php/<J>")
    ap.add_argument("--slug", required=True, help="output folder suffix")
    ap.add_argument("--max", type=int, default=10)
    ap.add_argument("--issues", type=int, default=3)
    args = ap.parse_args()
    global BASE, OUT, MAX_ANCHORS
    BASE = args.base.rstrip("/")
    OUT = (Path(__file__).resolve().parent.parent / "Papers"
           / f"anchors_{args.slug}")
    MAX_ANCHORS = args.max
    OUT.mkdir(parents=True, exist_ok=True)
    archive = get(f"{BASE}/issue/archive")
    issues = re.findall(r"href=\"([^\"]*?/issue/view/\d+)\"", archive)
    issues = list(dict.fromkeys(issues))[:args.issues]
    print(f"issues: {issues}")

    fetched = 0
    for issue_url in issues:
        if fetched >= MAX_ANCHORS:
            break
        if issue_url.startswith("/"):
            issue_url = BASE + issue_url
        html = get(issue_url)
        articles = re.findall(r"href=\"([^\"]*?/article/view/(\d+))\"", html)
        seen = set()
        for art_url, art_id in articles:
            if fetched >= MAX_ANCHORS or art_id in seen:
                continue
            seen.add(art_id)
            if art_url.startswith("/"):
                art_url = BASE + art_url
            try:
                page = get(art_url)
            except Exception as exc:
                print(f"  skip {art_id}: {exc}")
                continue
            # OJS style A (JEDM): direct download links on the page
            m = re.search(
                r"href=\"([^\"]*?/article/download/%s/\d+)\"" % art_id,
                page,
            )
            if m:
                pdf_url = m.group(1)
            else:
                # OJS style B (JLA): viewer galley links; the
                # view->download transform yields the PDF
                m = re.search(
                    r"href=\"([^\"]*?/article/view/%s/\d+)\"" % art_id,
                    page,
                )
                if not m:
                    print(f"  no galley for {art_id}")
                    continue
                pdf_url = m.group(1).replace("/view/", "/download/")
            if pdf_url.startswith("/"):
                pdf_url = BASE + pdf_url
            dest = OUT / f"{args.slug}_{art_id}.pdf"
            if dest.exists():
                fetched += 1
                print(f"  cached {dest.name}")
                continue
            try:
                r = requests.get(pdf_url, timeout=120, headers=HEADERS)
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    print(f"  not a PDF: {pdf_url}")
                    continue
                dest.write_bytes(r.content)
                fetched += 1
                print(f"  saved {dest.name} ({len(r.content)//1024} KB)")
            except Exception as exc:
                print(f"  fetch fail {art_id}: {exc}")
            time.sleep(1.0)
    print(f"total anchors: {fetched}")


if __name__ == "__main__":
    main()
