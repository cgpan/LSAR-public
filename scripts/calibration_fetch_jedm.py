"""E2c — fetch JEDM open-access anchor papers for journal calibration.

JEDM (Journal of Educational Data Mining) is diamond OA on OJS at
jedm.educationaldatamining.org. This walks the two most recent issues,
collects article pages, resolves each to its PDF download URL, and
saves up to MAX_ANCHORS PDFs into Papers/anchors_jedm/.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import requests

BASE = "https://jedm.educationaldatamining.org"
OUT = Path(__file__).resolve().parent.parent / "Papers" / "anchors_jedm"
MAX_ANCHORS = 10
HEADERS = {"User-Agent": "LSAR-calibration/1.0 (academic research)"}


def get(url: str) -> str:
    r = requests.get(url, timeout=60, headers=HEADERS)
    r.raise_for_status()
    return r.text


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    archive = get(f"{BASE}/index.php/JEDM/issue/archive")
    issues = re.findall(r"href=\"([^\"]*?/issue/view/\d+)\"", archive)
    issues = list(dict.fromkeys(issues))[:3]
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
            m = re.search(
                r"href=\"([^\"]*?/article/download/%s/\d+)\"" % art_id,
                page,
            )
            if not m:
                print(f"  no galley for {art_id}")
                continue
            pdf_url = m.group(1)
            if pdf_url.startswith("/"):
                pdf_url = BASE + pdf_url
            dest = OUT / f"jedm_{art_id}.pdf"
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
