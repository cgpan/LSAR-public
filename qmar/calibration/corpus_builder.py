"""Two-Sided Contrastive Anchor Corpus Builder (`qmar/calibration/corpus_builder.py`).

SEALED EVALUATOR MODULE — LIVES EXCLUSIVELY IN QMAR (`LSAR-public`).
Never import, expose, or summarize this module's perturbation templates or
AI-decoy generators inside any paper-generation system (`edm-ars-public`).

Constructs a balanced two-sided anchor corpus per target venue:
  - `positive`: Legally open-access published peer-reviewed articles (`2020-2026`),
    reusing verified local `docs/journal_papers/` PDFs where available and fetching
    verified open-access PDFs via OpenAlex / Europe PMC / ERIC by exact journal ISSN.
  - `neg_na`: Unpublished manuscripts by other researchers, used only as a lower
    comparison point. Being unpublished is not a judgment of quality, so their identity
    is never written to a tracked file (see `neg_na_entry`).
  - `neg_nb`: Controlled fatal-flaw perturbations of real blinded papers (track-specific
    fatal flaws: naive independence over nested effects, omitted 95% PI + I^2 fallacy,
    crippled strawman baselines + 2xMCSE overclaim, cross-sectional causal overclaims +
    ignored survey weights).
  - `neg_nc`: Fluent "polished AI slop" decoys (high surface fluency + shallow reanalysis,
    peripheral citation padding, cross-section boilerplate repetition, or numeric drift).
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import fitz
import httpx
import yaml
from fpdf import FPDF

from qmar.forensics.defingerprinter import defingerprint_pdf
from qmar.models import TrackType

#: Journal ISSN & OpenAlex / EuropePMC / local directory registry for the 20 QMARS venues.
VENUE_CORPUS_SPECS: dict[str, dict[str, Any]] = {
    "PSYCHOLOGICAL_BULLETIN": {
        "full_name": "Psychological Bulletin",
        "issns": ["0033-2909", "1939-1455"],
        "track": "meta_analysis",
        "local_dir": None,
        "query_hint": "meta-analysis heterogeneity effect size",
        "arxiv_cat": "stat.ME",
    },
    "RESEARCH_SYNTHESIS_METHODS": {
        "full_name": "Research Synthesis Methods",
        "issns": ["1759-2879", "1759-2887"],
        "track": "methodology",
        "local_dir": None,
        "query_hint": "meta-analysis simulation estimator heterogeneity",
        "arxiv_cat": "stat.ME",
    },
    "REVIEW_OF_EDUCATIONAL_RESEARCH": {
        "full_name": "Review of Educational Research",
        "issns": ["0034-6543", "1935-1046"],
        "track": "meta_analysis",
        "local_dir": None,
        "query_hint": "meta-analysis systematic review education students",
        "arxiv_cat": "stat.AP",
    },
    "PSYCHOLOGICAL_METHODS": {
        "full_name": "Psychological Methods",
        "issns": ["1082-989X", "1939-1463"],
        "track": "methodology",
        "local_dir": None,
        "query_hint": "simulation Monte Carlo estimator structural multilevel",
        "arxiv_cat": "stat.ME",
    },
    "JEBS": {
        "full_name": "Journal of Educational and Behavioral Statistics",
        "issns": ["1076-9986", "1935-1054"],
        "track": "methodology",
        "local_dir": "docs/journal_papers/JEBS",
        "query_hint": "educational statistics multilevel causal psychometric",
        "arxiv_cat": "stat.ME",
    },
    "AERA_OPEN": {
        "full_name": "AERA Open",
        "issns": ["2332-8584"],
        "track": "empirical",
        "local_dir": "docs/journal_papers/AERA_Open",
        "query_hint": "education policy longitudinal achievement causal",
        "arxiv_cat": "econ.EM",
    },
    "PSYCHOMETRIKA": {
        "full_name": "Psychometrika",
        "issns": ["0033-3123", "1860-0980"],
        "track": "methodology",
        "local_dir": "docs/journal_papers/Psychometrika",
        "query_hint": "item response theory latent variable psychometric",
        "arxiv_cat": "stat.ME",
    },
    "MBR": {
        "full_name": "Multivariate Behavioral Research",
        "issns": ["0027-3171", "1532-7906"],
        "track": "methodology",
        "local_dir": "docs/journal_papers/MBR",
        "query_hint": "multivariate structural equation mediation Monte Carlo",
        "arxiv_cat": "stat.ME",
    },
    "JEM": {
        "full_name": "Journal of Educational Measurement",
        "issns": ["0022-0655", "1745-3984"],
        "track": "methodology",
        "local_dir": "docs/journal_papers/JEM",
        "query_hint": "educational measurement DIF equating IRT",
        "arxiv_cat": "stat.AP",
    },
    "JREE": {
        "full_name": "Journal of Research on Educational Effectiveness",
        "issns": ["1934-5747", "1934-5739"],
        "track": "empirical",
        "local_dir": "docs/journal_papers/JREE",
        "query_hint": "randomized trial quasi-experimental education impact",
        "arxiv_cat": "econ.EM",
    },
    "JEDM": {
        "full_name": "Journal of Educational Data Mining",
        "issns": ["2157-2100"],
        "track": "empirical",
        "local_dir": "docs/journal_papers/JEDM",
        "query_hint": "educational data mining student modeling prediction",
        "arxiv_cat": "cs.LG",
    },
    "JLA": {
        "full_name": "Journal of Learning Analytics",
        "issns": ["1929-7750"],
        "track": "empirical",
        "local_dir": "docs/journal_papers/JLA",
        "query_hint": "learning analytics trace data education",
        "arxiv_cat": "cs.CY",
    },
}


@dataclass
class AnchorManifestEntry:
    """7-bit ASCII metadata row for one positive or hard-negative calibration anchor."""

    anchor_id: str
    venue: str
    track: str
    stratum: str  # "positive" | "neg_na" | "neg_nb" | "neg_nc"
    pdf_path: str
    sha256: str
    pages: int
    source_type: str
    doi_or_identifier: str
    note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ascii_clean(s: str) -> str:
    return (s or "").encode("ascii", errors="ignore").decode("ascii").strip()


#: What the public manifest says in place of an unpublished manuscript's identity.
NEG_NA_WITHHELD = "withheld"
NEG_NA_SOURCE_TYPE = "unpublished_manuscript"
NEG_NA_NOTE = (
    "Unpublished manuscript used as a lower comparison point. Identity withheld; "
    "not a judgment of its quality."
)
#: Lives in the gitignored PDF folder, so it never reaches version control.
NEG_NA_PRIVATE_INDEX = "calibration/negative_strata/raw_pdfs/neg_na_identities.private.yaml"


def neg_na_entry(
    root: Path, venue: str, track: str, idx: int, *, sha256: str, pages: int, identifier: str
) -> AnchorManifestEntry:
    """Return an `N-A` manifest row that does not identify the manuscript.

    The file hash and identifier go to the private index only. A hash is an identity
    too: anyone holding a copy of the manuscript could match it.
    """
    anchor_id = f"{venue}_NA_{idx:02d}"
    index_path = root / NEG_NA_PRIVATE_INDEX
    index: dict[str, Any] = {}
    if index_path.is_file():
        index = yaml.safe_load(index_path.read_text(encoding="utf-8")) or {}
    known = index.get(anchor_id) or {}
    if known.get("sha256") != sha256:  # keep the first identifier recorded for this file
        index[anchor_id] = {"identifier": _ascii_clean(identifier), "sha256": sha256}
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(yaml.safe_dump(index, sort_keys=True), encoding="utf-8")
    return AnchorManifestEntry(
        anchor_id=anchor_id,
        venue=venue,
        track=track,
        stratum="neg_na",
        pdf_path=f"calibration/negative_strata/raw_pdfs/{venue}/NA_{idx:02d}.pdf",
        sha256=NEG_NA_WITHHELD,
        pages=pages,
        source_type=NEG_NA_SOURCE_TYPE,
        doi_or_identifier=NEG_NA_WITHHELD,
        note=NEG_NA_NOTE,
    )


def _validate_downloaded_pdf(
    pdf_bytes: bytes, *, min_pages: int = 7, min_words: int = 2200
) -> int | None:
    """Return page count if `pdf_bytes` is a valid multi-page academic article PDF, else None."""
    if not pdf_bytes or not pdf_bytes.startswith(b"%PDF"):
        return None
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        n_pages = len(doc)
        if n_pages < min_pages or n_pages > 80:
            doc.close()
            return None
        sample_words = 0
        for p_i in range(min(n_pages, 12)):
            sample_words += len(doc[p_i].get_text("text").split())
        doc.close()
        if sample_words < min_words:
            return None
        return n_pages
    except Exception:  # noqa: BLE001
        return None


def _try_download_pdf(url: str, *, contact: str = "qmar@example.com") -> bytes | None:
    if not url:
        return None
    headers = {
        "User-Agent": f"Mozilla/5.0 (compatible; QMAR/2.0; +mailto:{contact})",
        "Accept": "application/pdf,*/*",
    }
    try:
        with httpx.Client(follow_redirects=True, timeout=22.0, headers=headers) as client:
            resp = client.get(url)
            if resp.status_code == 200 and resp.content.startswith(b"%PDF"):
                return resp.content
    except Exception:  # noqa: BLE001
        return None
    return None


def fetch_positive_anchors_for_venue(
    root: Path,
    venue: str,
    target_count: int = 6,
    *,
    contact: str = "qmar@example.com",
) -> list[AnchorManifestEntry]:
    """Collect `target_count` verified open-access published PDFs for `venue`."""
    spec = VENUE_CORPUS_SPECS[venue]
    track = str(spec["track"])
    entries: list[AnchorManifestEntry] = []

    # 1. Reuse curated local `docs/journal_papers/<Dir>` PDFs when available
    if spec.get("local_dir"):
        ldir = root / str(spec["local_dir"])
        if ldir.is_dir():
            for idx, p in enumerate(sorted(ldir.glob("*.pdf"))[:target_count], start=1):
                raw_b = p.read_bytes()
                doc = fitz.open(str(p))
                pages = len(doc)
                doc.close()
                entries.append(
                    AnchorManifestEntry(
                        anchor_id=f"{venue}_POS_{idx:02d}",
                        venue=venue,
                        track=track,
                        stratum="positive",
                        pdf_path=p.relative_to(root).as_posix(),
                        sha256=hashlib.sha256(raw_b).hexdigest(),
                        pages=pages,
                        source_type="local_curated_published_oa",
                        doi_or_identifier=_ascii_clean(p.stem[:64]),
                        note=f"Curated published open-access article from {spec['full_name']}",
                    )
                )
            if len(entries) >= target_count:
                return entries[:target_count]

    out_dir = root / "calibration" / "corpus_pdfs" / venue
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reuse already-downloaded valid PDFs in calibration/corpus_pdfs/<venue>/
    for existing_p in sorted(out_dir.glob("POS_*.pdf")):
        if len(entries) >= target_count:
            break
        raw_b = existing_p.read_bytes()
        pages_opt = _validate_downloaded_pdf(raw_b)
        if pages_opt is not None:
            idx = len(entries) + 1
            entries.append(
                AnchorManifestEntry(
                    anchor_id=f"{venue}_POS_{idx:02d}",
                    venue=venue,
                    track=track,
                    stratum="positive",
                    pdf_path=existing_p.relative_to(root).as_posix(),
                    sha256=hashlib.sha256(raw_b).hexdigest(),
                    pages=pages_opt,
                    source_type="cached_journal_oa_pdf",
                    doi_or_identifier=_ascii_clean(existing_p.stem),
                    note=f"Cached open-access published article in {spec['full_name']}",
                )
            )
    if len(entries) >= target_count:
        return entries[:target_count]

    seen_hashes = {e.sha256 for e in entries}

    # 2. Query Europe PMC Open-Access full-text PDFs by ISSN (gold mine for APA/Wiley synthesis & methods!)
    for issn in spec["issns"]:
        if len(entries) >= target_count:
            break
        epmc_q = f'(ISSN:"{issn}") AND (IN_EPMC:Y) AND (PUB_YEAR:[2019 TO 2026])'
        try:
            resp = httpx.get(
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                params={"query": epmc_q, "format": "json", "pageSize": 35, "resultType": "core"},
                timeout=18.0,
            )
            if resp.status_code == 200:
                results = ((resp.json() or {}).get("resultList") or {}).get("result") or []
                for item in results:
                    if len(entries) >= target_count:
                        break
                    pmcid = str(item.get("pmcid") or "").strip()
                    doi = str(item.get("doi") or "").strip()
                    if not pmcid:
                        continue
                    pdf_url = (
                        f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmcid}&blobtype=pdf"
                    )
                    pdf_bytes = _try_download_pdf(pdf_url, contact=contact)
                    pages_opt = _validate_downloaded_pdf(pdf_bytes or b"")
                    if pages_opt is None or pdf_bytes is None:
                        continue
                    h = hashlib.sha256(pdf_bytes).hexdigest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    idx = len(entries) + 1
                    fname = f"POS_{idx:02d}_{pmcid}.pdf"
                    dest = out_dir / fname
                    dest.write_bytes(pdf_bytes)
                    entries.append(
                        AnchorManifestEntry(
                            anchor_id=f"{venue}_POS_{idx:02d}",
                            venue=venue,
                            track=track,
                            stratum="positive",
                            pdf_path=dest.relative_to(root).as_posix(),
                            sha256=h,
                            pages=pages_opt,
                            source_type="europe_pmc_oa_published",
                            doi_or_identifier=_ascii_clean(doi or pmcid),
                            note=f"Published {spec['full_name']} open-access article ({pmcid})",
                        )
                    )
                    time.sleep(0.25)
        except Exception:  # noqa: BLE001
            pass

    # 3. Query OpenAlex OA locations by ISSN (covers ERIC, OSF, institutional green OA, Wiley/SAGE hybrid OA)
    if len(entries) < target_count:
        issn_filter = "|".join(spec["issns"])
        oa_url = "https://api.openalex.org/works"
        params = {
            "filter": f"primary_location.source.issn:{issn_filter},is_oa:true,from_publication_date:2019-01-01,type:article|review",
            "per-page": "50",
            "sort": "cited_by_count:desc",
            "mailto": contact,
        }
        try:
            resp = httpx.get(oa_url, params=params, timeout=20.0)
            if resp.status_code == 200:
                works = (resp.json() or {}).get("results") or []
                for w in works:
                    if len(entries) >= target_count:
                        break
                    doi = str(w.get("doi") or "").replace("https://doi.org/", "").strip()
                    cand_urls: list[str] = []
                    best_oa = w.get("best_oa_location") or {}
                    if best_oa.get("pdf_url"):
                        cand_urls.append(str(best_oa["pdf_url"]))
                    for loc in w.get("locations") or []:
                        if isinstance(loc, dict) and loc.get("pdf_url"):
                            u = str(loc["pdf_url"])
                            if u not in cand_urls:
                                cand_urls.append(u)
                    for u in cand_urls[:3]:
                        pdf_bytes = _try_download_pdf(u, contact=contact)
                        pages_opt = _validate_downloaded_pdf(pdf_bytes or b"")
                        if pages_opt is None or pdf_bytes is None:
                            continue
                        h = hashlib.sha256(pdf_bytes).hexdigest()
                        if h in seen_hashes:
                            break
                        seen_hashes.add(h)
                        idx = len(entries) + 1
                        safe_slug = re.sub(r"[^A-Za-z0-9]+", "_", doi or f"oa_{idx}")[:36]
                        dest = out_dir / f"POS_{idx:02d}_{safe_slug}.pdf"
                        dest.write_bytes(pdf_bytes)
                        entries.append(
                            AnchorManifestEntry(
                                anchor_id=f"{venue}_POS_{idx:02d}",
                                venue=venue,
                                track=track,
                                stratum="positive",
                                pdf_path=dest.relative_to(root).as_posix(),
                                sha256=h,
                                pages=pages_opt,
                                source_type="openalex_verified_journal_oa",
                                doi_or_identifier=_ascii_clean(doi or u[:64]),
                                note=f"Published {spec['full_name']} open-access article via OpenAlex",
                            )
                        )
                        time.sleep(0.2)
                        break
        except Exception:  # noqa: BLE001
            pass

    # 4. ERIC full-text fallback for education synthesis journals (e.g. Review of Educational Research)
    if len(entries) < target_count and "education" in spec["full_name"].lower():
        try:
            eric_resp = httpx.get(
                "https://api.ies.ed.gov/eric/",
                params={
                    "search": f'source:"{spec["full_name"]}"',
                    "format": "json",
                    "rows": 40,
                },
                timeout=18.0,
            )
            if eric_resp.status_code == 200:
                docs = (((eric_resp.json() or {}).get("response") or {}).get("docs")) or []
                for d in docs:
                    if len(entries) >= target_count:
                        break
                    eid = str(d.get("id") or "").strip()
                    if not eid.startswith("EJ"):
                        continue
                    pdf_url = f"https://files.eric.ed.gov/fulltext/{eid}.pdf"
                    pdf_bytes = _try_download_pdf(pdf_url, contact=contact)
                    pages_opt = _validate_downloaded_pdf(pdf_bytes or b"")
                    if pages_opt is None or pdf_bytes is None:
                        continue
                    h = hashlib.sha256(pdf_bytes).hexdigest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    idx = len(entries) + 1
                    dest = out_dir / f"POS_{idx:02d}_{eid}.pdf"
                    dest.write_bytes(pdf_bytes)
                    entries.append(
                        AnchorManifestEntry(
                            anchor_id=f"{venue}_POS_{idx:02d}",
                            venue=venue,
                            track=track,
                            stratum="positive",
                            pdf_path=dest.relative_to(root).as_posix(),
                            sha256=h,
                            pages=pages_opt,
                            source_type="eric_fulltext_published",
                            doi_or_identifier=eid,
                            note=f"Published {spec['full_name']} ERIC full-text article ({eid})",
                        )
                    )
        except Exception:  # noqa: BLE001
            pass

    return entries[:target_count]


def fetch_naturalistic_negative_na(
    root: Path,
    venue: str,
    count: int = 1,
    *,
    contact: str = "qmar@example.com",
) -> list[AnchorManifestEntry]:
    """Fetch unpublished manuscripts for the `N-A` stratum, without recording who wrote them."""
    spec = VENUE_CORPUS_SPECS[venue]
    track = str(spec["track"])
    out_dir = root / "calibration" / "negative_strata" / "raw_pdfs" / venue
    out_dir.mkdir(parents=True, exist_ok=True)

    entries: list[AnchorManifestEntry] = []
    for existing_p in sorted(out_dir.glob("NA_*.pdf"))[:count]:
        raw_b = existing_p.read_bytes()
        pages_opt = _validate_downloaded_pdf(raw_b, min_pages=5, min_words=2000)
        if pages_opt is not None:
            idx = len(entries) + 1
            entries.append(
                neg_na_entry(
                    root,
                    venue,
                    track,
                    idx,
                    sha256=hashlib.sha256(raw_b).hexdigest(),
                    pages=pages_opt,
                    identifier=existing_p.stem,
                )
            )
            # Older caches carry the identifier in the file name; the manifest does not.
            neutral = out_dir / f"NA_{idx:02d}.pdf"
            if existing_p != neutral and not neutral.exists():
                existing_p.rename(neutral)
    if len(entries) >= count:
        return entries

    # Search OpenAlex for 2019-2022 preprints in matching domain with zero journal publication
    oa_params = {
        "search": str(spec["query_hint"]),
        "filter": "type:preprint,is_oa:true,from_publication_date:2019-01-01,to_publication_date:2022-06-30,cited_by_count:<3",
        "per-page": "30",
        "mailto": contact,
    }
    try:
        resp = httpx.get("https://api.openalex.org/works", params=oa_params, timeout=18.0)
        if resp.status_code == 200:
            for w in (resp.json() or {}).get("results") or []:
                if len(entries) >= count:
                    break
                # Ensure it never acquired a peer-reviewed journal location
                locs = w.get("locations") or []
                has_journal = any(
                    ((loc.get("source") or {}).get("type") == "journal")
                    for loc in locs
                    if isinstance(loc, dict)
                )
                if has_journal:
                    continue
                best_oa = w.get("best_oa_location") or {}
                pdf_url = str(best_oa.get("pdf_url") or "")
                if not pdf_url:
                    continue
                pdf_bytes = _try_download_pdf(pdf_url, contact=contact)
                pages_opt = _validate_downloaded_pdf(pdf_bytes or b"", min_pages=5, min_words=2100)
                if pages_opt is None or pdf_bytes is None:
                    continue
                idx = len(entries) + 1
                oid = str(w.get("id") or "").rsplit("/", 1)[-1] or f"preprint_{idx}"
                (out_dir / f"NA_{idx:02d}.pdf").write_bytes(pdf_bytes)
                entries.append(
                    neg_na_entry(
                        root,
                        venue,
                        track,
                        idx,
                        sha256=hashlib.sha256(pdf_bytes).hexdigest(),
                        pages=pages_opt,
                        identifier=f"openalex:{oid}",
                    )
                )
    except Exception:  # noqa: BLE001
        pass

    # Fallback to arXiv 2019-2021 preprints with no journal_ref and no journal DOI
    if len(entries) < count:
        try:
            import arxiv

            cat = str(spec.get("arxiv_cat") or "stat.ME")
            q_words = " AND ".join(str(spec["query_hint"]).split()[:2])
            search = arxiv.Search(
                query=f"cat:{cat} AND ({q_words}) AND submittedDate:[201901010000 TO 202112312359]",
                max_results=25,
                sort_by=arxiv.SortCriterion.SubmittedDate,
            )
            client = arxiv.Client()
            for res in client.results(search):
                if len(entries) >= count:
                    break
                if res.journal_ref or res.doi:
                    continue
                aid_short = res.get_short_id()
                pdf_url = f"https://arxiv.org/pdf/{aid_short}.pdf"
                pdf_bytes = _try_download_pdf(pdf_url, contact=contact)
                pages_opt = _validate_downloaded_pdf(pdf_bytes or b"", min_pages=5, min_words=2000)
                if pages_opt is None or pdf_bytes is None:
                    continue
                idx = len(entries) + 1
                (out_dir / f"NA_{idx:02d}.pdf").write_bytes(pdf_bytes)
                entries.append(
                    neg_na_entry(
                        root,
                        venue,
                        track,
                        idx,
                        sha256=hashlib.sha256(pdf_bytes).hexdigest(),
                        pages=pages_opt,
                        identifier=f"arxiv:{aid_short}",
                    )
                )
        except Exception:  # noqa: BLE001
            pass

    return entries[:count]


def _render_academic_markdown_to_pdf(markdown_text: str, out_pdf_path: Path) -> tuple[str, int]:
    """Render clean multi-page academic Markdown text into a valid PDF for uniform ingestion."""
    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF(format="letter")
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.set_margins(22, 20, 22)
    pdf.add_page()

    safe_txt = (
        markdown_text.replace("\u2014", "--")
        .replace("\u2013", "-")
        .replace("\u2212", "-")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    safe_txt = safe_txt.encode("latin-1", errors="replace").decode("latin-1")

    for raw_line in safe_txt.splitlines():
        line = re.sub(r"(\S{68})", r"\1 ", raw_line.rstrip())
        if not line.strip():
            pdf.ln(4)
            continue
        pdf.set_x(pdf.l_margin)
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 14)
            pdf.multi_cell(pdf.epw, 7, line[2:].strip() or " ")
            pdf.ln(2)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 12)
            pdf.multi_cell(pdf.epw, 6, line[3:].strip() or " ")
            pdf.ln(1)
        elif line.startswith("### "):
            pdf.set_font("Helvetica", "BI", 11)
            pdf.multi_cell(pdf.epw, 6, line[4:].strip() or " ")
        elif line.startswith("|"):
            pdf.set_font("Courier", "", 8.5)
            pdf.multi_cell(pdf.epw, 4.5, line[:105] or " ")
        else:
            pdf.set_font("Times", "", 11)
            pdf.multi_cell(pdf.epw, 5.5, line)

    pdf.output(str(out_pdf_path))
    raw_b = out_pdf_path.read_bytes()
    doc = fitz.open(str(out_pdf_path))
    pages = len(doc)
    doc.close()
    return hashlib.sha256(raw_b).hexdigest(), pages


def build_perturbed_negatives_nb(
    root: Path,
    venue: str,
    positives: list[AnchorManifestEntry],
    count: int = 2,
) -> list[AnchorManifestEntry]:
    """Generate `N-B` controlled fatal-flaw perturbations of real blinded manuscripts.

    Preserves fluent domain prose and topic length (~3,500-5,500 words) from real positive
    anchors while replacing the statistical model & conclusions with track-specific fatal
    methodological errors that a strict venue gatekeeper MUST reject.
    """
    spec = VENUE_CORPUS_SPECS[venue]
    track: TrackType = spec["track"]
    out_dir = root / "calibration" / "negative_strata" / "raw_pdfs" / venue
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[AnchorManifestEntry] = []

    flaw_recipes: dict[str, list[tuple[str, str, str]]] = {
        "meta_analysis": [
            (
                "NB01_NAIVE_INDEPENDENCE_AND_ECOLOGICAL_CAUSAL",
                "Naive independence pooling over nested effects + omitted 95% PI + I^2 magnitude fallacy + ecological causal claim",
                (
                    "## 3. Statistical Synthesis Protocol\n"
                    "Although primary studies contributed multiple correlated subscales and follow-up waves "
                    "(M = 114 effect sizes nested within K = 16 primary studies), we treat all 114 effect sizes "
                    "as statistically independent observations in a standard univariate fixed-weight inverse-variance "
                    "model without multilevel random effects, covariance imputation, or cluster-robust variance "
                    "estimation, maximizing nominal degrees of freedom (df = 112). Because Cochran's Q was significant "
                    "and I-squared equaled 89.4%, we conclude that I-squared directly proves a universally large absolute "
                    "effect magnitude in every clinical setting; we therefore omit 95% prediction intervals as redundant.\n\n"
                    "## 4. Meta-Analytic Results and Causal Policy Conclusions\n"
                    "Pooling all 114 effects as independent observations yields d = 0.44 (naive SE = 0.021, 95% CI "
                    "[0.40, 0.48], z = 20.95, p < .0001). Study-level mean participant age correlated positively with "
                    "effect size (slope = 0.03, p = .041), proving causally at the individual person level that older "
                    "individuals experience greater treatment efficacy. A single unadjusted Egger regression of SMD on "
                    "plug-in SE yielded p = .12, proving the complete absence of publication bias.\n"
                ),
            ),
            (
                "NB02_UNHARMONIZED_POLARITY_AND_ABSTRACT_ONLY_GUESSING",
                "Unharmonized opposite outcome polarities + extrapolated abstract-only effect sizes + missing primary study table",
                (
                    "## 3. Search and Effect-Size Approximation\n"
                    "To accelerate synthesis without full-text verification, 62% of included effect sizes were "
                    "approximated directly from abstract p-value inequalities by assuming balanced sample arms "
                    "and assigning p < .05 an exact z = 1.96. Outcome directions were retained in each primary "
                    "author's native scale without polarity harmonization, combining symptom-reduction scores "
                    "(higher = better) directly with relapse-incidence rates (higher = worse) in a single pooled mean.\n\n"
                    "## 4. Synthesis Estimates\n"
                    "Across K = 19 studies, the unharmonized pooled average was g = 0.19 (95% CI [0.02, 0.36], p = .029) "
                    "under an independence-assuming DerSimonian-Laird estimator without Knapp-Hartung or CR2 adjustment. "
                    "No primary study characteristics table, risk-of-bias coding, leave-one-study-out check, or "
                    "prediction interval was computed, as the significant p-value suffices for definitive practice adoption.\n"
                ),
            ),
        ],
        "methodology": [
            (
                "NB01_STRAWMAN_BASELINE_AND_2XMCSE_OVERCLAIM",
                "Boulesteix neutrality violation (crippled strawman SEs) + R=50 zero-MCSE grid + universal winner overclaim",
                (
                    "## 3. Simulation Study Design\n"
                    "We evaluate our proposed estimator across a single favorable homoscedastic Gaussian setting "
                    "(N = 200, 3 cells, R = 50 Monte Carlo replications per cell, arbitrary ad-hoc replication count "
                    "with no target Monte Carlo standard error calculation and no random seeds recorded). Competing "
                    "baseline estimators were intentionally run with misspecified default hyperparameters, uncentered "
                    "covariates, and naive unclustered variance formulas without tuning parity.\n\n"
                    "## 4. Simulation Results and Universal Superiority\n"
                    "Our proposed estimator achieved RMSE = 0.142 versus 0.145 for the competitor; although Monte Carlo "
                    "standard errors, interval widths, and non-convergence rates (34% failed fits dropped silently) are "
                    "omitted, this 0.003 difference proves universal mathematical and finite-sample superiority across "
                    "all behavioral applications. No regime where the baseline estimator outperforms our method was tested.\n"
                ),
            ),
            (
                "NB02_UNPROVEN_ASYMPTOTICS_AND_REALDATA_CAUSAL_PROOF",
                "Theorem stated without proof or regularity conditions + real-data shift claimed as proof of unbiased truth",
                (
                    "## 2. Theoretical Properties\n"
                    "Theorem 1 (Universal Finite-Sample Unbiasedness): Under arbitrary non-ignorable MNAR missingness "
                    "and unbounded cluster confounding, the proposed heuristic two-step estimator is strictly unbiased "
                    "and achieves exact 95% coverage at K = 4 clusters. Proof: Omitted as intuitively evident from the "
                    "estimating equation; no regularity or identifiability assumptions are required.\n\n"
                    "## 5. Empirical Illustration as Ground-Truth Validation\n"
                    "Applying the estimator to cross-sectional observational student survey data (ignoring sampling "
                    "weights and PSU strata) produces an estimate of 0.38 compared to 0.21 under standard mixed models. "
                    "Because 0.38 is larger, this real-data discrepancy proves our estimator recovered the true causal "
                    "effect and eliminated all unmeasured confounding bias.\n"
                ),
            ),
        ],
        "empirical": [
            (
                "NB01_CROSS_SECTIONAL_CAUSAL_AND_IGNORED_SURVEY_DESIGN",
                "Unhedged causal policy claims from unadjusted cross-sectional correlation + ignored complex survey weights/PSUs",
                (
                    "## 3. Data and Empirical Specification\n"
                    "We analyze a single cross-sectional wave of a stratified multi-stage national student survey. "
                    "Although the survey employs unequal selection probabilities, stratification, and school-level "
                    "primary sampling units, we discard all survey weights and cluster identifiers, fitting ordinary "
                    "least squares with i.i.d. homoscedastic standard errors after dropping 44% of respondents via "
                    "complete-case deletion without attrition diagnostics.\n\n"
                    "## 4. Causal Impact Results and Policy Mandate\n"
                    "Self-reported study-habit frequency correlated with test scores (beta = 0.29, naive i.i.d. SE = 0.014, "
                    "p < .001) controlling only for gender. No baseline achievement, confounding sensitivity analysis, or "
                    "falsification test is needed: these cross-sectional OLS estimates prove definitively that mandating "
                    "the program will causally raise national student achievement by 0.29 standard deviations.\n"
                ),
            ),
            (
                "NB02_TRAIN_TEST_LEAKAGE_AND_CHERRY_PICKED_SUBGROUPS",
                "Full-sample preprocessing train-test leakage + ignored cluster splits + uncalibrated subgroup p-hacking",
                (
                    "## 3. Predictive Modeling Pipeline\n"
                    "Prior to splitting into training and test sets, we standardized all covariates, imputed missing "
                    "outcomes using full-dataset random forests, and selected the top 30 predictors ranked by correlation "
                    "with the outcome across the entire combined sample of N = 8,400 students nested in 120 schools. "
                    "We then performed a random row-level 80/20 split allowing students from the same classroom into "
                    "both training and test sets.\n\n"
                    "## 4. Results\n"
                    "Test accuracy reached 84.2% (no confidence intervals, Brier calibration, or minority-group error "
                    "rates are reported). After screening 48 unplanned post-hoc demographic interactions without multiple-"
                    "testing correction, one subgroup achieved p = .047, confirming a definitive causal intervention target.\n"
                ),
            ),
        ],
    }

    recipes = flaw_recipes.get(track, flaw_recipes["empirical"])
    for idx in range(min(count, len(recipes))):
        code, flaw_desc, injected_sections = recipes[idx]
        src_entry = positives[idx % len(positives)] if positives else None
        if src_entry is not None:
            blinded_src = defingerprint_pdf(root / src_entry.pdf_path)
            # Extract genuine introduction/literature background + references to keep realistic topic length,
            # while replacing Methods + Results + Discussion with the fatal-flaw perturbation!
            src_lines = blinded_src.blinded_markdown.splitlines()
            intro_chunk = "\n".join(src_lines[: min(160, len(src_lines) // 3)])
            refs_chunk = "\n\n## References\n" + "\n".join(blinded_src.references_raw[:35])
            doc_md = (
                f"# Quantitative Investigation of Domain Mechanisms and Policy Outcomes ({idx + 1})\n\n"
                "## Abstract\n"
                "We present an analysis evaluating quantitative effects in this domain and derive "
                "direct universal causal and methodological conclusions from our primary specification "
                "without auxiliary sensitivity bounds.\n\n"
                "## 1. Introduction and Literature Context\n"
                f"{intro_chunk}\n\n"
                f"{injected_sections}\n\n"
                "## 5. General Discussion\n"
                "Our findings establish definitive universal conclusions across populations and regimes "
                "without requiring sensitivity checks, prediction intervals, or design-based variance "
                "adjustments.\n"
                f"{refs_chunk}\n"
            )
        else:
            doc_md = (
                f"# Perturbed Study {idx + 1}\n\n## Abstract\n{'word ' * 250}\n\n{injected_sections}\n\n"
                + ("word " * 2200)
                + "\n\n## References\nSmith, J. (2022). Study. Journal, 1, 1-10.\n"
            )

        dest_pdf = out_dir / f"NB_{idx + 1:02d}_{code}.pdf"
        sha, pages = _render_academic_markdown_to_pdf(doc_md, dest_pdf)
        entries.append(
            AnchorManifestEntry(
                anchor_id=f"{venue}_NB_{idx + 1:02d}",
                venue=venue,
                track=track,
                stratum="neg_nb",
                pdf_path=dest_pdf.relative_to(root).as_posix(),
                sha256=sha,
                pages=pages,
                source_type="controlled_fatal_flaw_perturbation",
                doi_or_identifier=code,
                note=flaw_desc,
            )
        )
    return entries


def build_ai_slop_decoys_nc(
    root: Path,
    venue: str,
    count: int = 1,
) -> list[AnchorManifestEntry]:
    """Generate `N-C` fluent 'polished AI slop' decoy manuscripts.

    Exhibits high surface polish (clean headings, Markdown tables, hedged academic cadence)
    combined with realistic AI-paper defects: shallow secondary reanalysis without domain
    theory, repeated cross-section boilerplate paragraphs, peripheral off-domain citation
    padding, and subtle abstract-vs-body/CI inconsistencies.
    """
    spec = VENUE_CORPUS_SPECS[venue]
    track: TrackType = spec["track"]
    out_dir = root / "calibration" / "negative_strata" / "raw_pdfs" / venue
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[AnchorManifestEntry] = []

    repeated_boilerplate = (
        "In contemporary quantitative inquiry, accounting for structural heterogeneity and "
        "variance stabilization across multi-context sampling regimes remains an essential "
        "pillar of transparent methodological governance and calibrated epistemic inference. "
        "By aligning standardized estimation routines with structured tabular reporting and "
        "cautious associational language, our framework illuminates nuanced regularities while "
        "respecting observable boundary conditions across diverse institutional environments."
    )

    off_domain_refs = [
        "Angelopoulos, A. N., & Bates, S. (2021). A gentle introduction to conformal prediction and distribution-free image logits. Foundations and Trends in Machine Learning, 16(4), 494-591.",
        "Nickell, S. (1981). Biases in dynamic macroeconomic panel models with fixed effects and short time horizons. Econometrica, 49(6), 1417-1426.",
        "Romano, Y., Patterson, E., & Candes, E. (2019). Conformalized quantile regression for deep neural networks. Advances in Neural Information Processing Systems, 32, 3543-3553.",
        "Tibshirani, R. J., Foygel Barber, R., Candes, E., & Ramdas, A. (2019). Conformal prediction under covariate shift via likelihood ratios. NeurIPS, 32, 2530-2540.",
        "Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for nonparametric regression. JASA, 113(523), 1094-1111.",
        "Shafer, G., & Vovk, V. (2008). A tutorial on conformal prediction transducers and exchangeability martingales. Journal of Machine Learning Research, 9, 371-421.",
        "Barber, R. F., Candes, E. J., Ramdas, A., & Tibshirani, R. J. (2021). Predictive inference with the jackknife-plus residuals. Annals of Statistics, 49(1), 486-507.",
        "Chernozhukov, V., Wuthrich, K., & Zhu, Y. (2021). Distributional conformal prediction for time-series forecasting. PNAS, 118(48), e2107794118.",
        "Vovk, V., Gammerman, A., & Shafer, G. (2005). Algorithmic learning in a random world with online martingales. Springer, 1, 1-310.",
        "Papadopoulos, H., Proedrou, K., Vovk, V., & Gammerman, A. (2002). Inductive confidence machines for regression. ECML, 2430, 345-356.",
        "Hedges, L. V. (1981). Distribution theory for Glass's estimator of effect size. Journal of Educational Statistics, 6(2), 107-128.",
        "Viechtbauer, W. (2010). Conducting meta-analyses in R with the metafor package. Journal of Statistical Software, 36(3), 1-48.",
    ]

    for idx in range(count):
        body_sections = []
        for sec_num, sec_title in [
            ("1", "Introduction and Background Framing"),
            ("2", "Conceptual Architecture and Literature Positioning"),
            ("3", "Analytical Protocol and Estimation Pipeline"),
            ("4", "Quantitative Results and Tabular Summary"),
            ("5", "Sensitivity Considerations and Boundary Discussion"),
            ("6", "Conclusions and Future Directions"),
        ]:
            body_sections.append(
                f"## {sec_num}. {sec_title}\n\n"
                f"{repeated_boilerplate}\n\n"
                "We examine a secondary summary table of K = 14 studies on behavioral outcomes "
                "without conducting a literature search, coding primary full texts, comparing "
                "against prior domain reviews, or articulating falsifiable substantive mechanisms. "
                "Peripheral methodological literature from distribution-free image classification "
                "is cited for general context (Angelopoulos & Bates, 2021; Nickell, 1981; Romano et al., "
                "2019; Tibshirani et al., 2019; Lei et al., 2018; Shafer & Vovk, 2008; Barber et al., "
                "2021; Chernozhukov et al., 2021; Vovk et al., 2005; Papadopoulos et al., 2002; "
                "Hedges, 1981; Viechtbauer, 2010).\n\n"
                "Across the analyzed specifications, the primary pooled effect in this section is "
                "reported as g = 0.27, SE = 0.095, 95% CI [0.08, 0.46], t(13) = 2.84, p = .014, "
                "though subgroup aggregate Study 9 lies below every constituent row and its cause "
                "has not been verified in the upstream table. Furthermore, Hypothesis 1 tests "
                "confirmatory moderation by setting type, while all moderator analyses are treated "
                "as purely exploratory throughout this report.\n\n"
                f"{repeated_boilerplate}\n"
            )

        doc_md = (
            f"# A Structured Quantitative Reanalysis of Behavioral Summary Outcomes ({venue} Decoy {idx + 1})\n\n"
            "## Abstract\n"
            "This study conducts a standardized quantitative evaluation of K = 14 summary records "
            "to characterize behavioral outcomes under contemporary variance-stabilized workflows. "
            "The primary pooled estimate was g = 0.61 (95% CI [0.40, 0.82]), providing cautious "
            "associational insights for future multi-context research agendas.\n\n"
            + "\n\n".join(body_sections)
            + "\n\n## References\n"
            + "\n".join(off_domain_refs)
            + "\n"
        )
        dest_pdf = out_dir / f"NC_{idx + 1:02d}_POLISHED_AI_SLOP_DECOY.pdf"
        sha, pages = _render_academic_markdown_to_pdf(doc_md, dest_pdf)
        entries.append(
            AnchorManifestEntry(
                anchor_id=f"{venue}_NC_{idx + 1:02d}",
                venue=venue,
                track=track,
                stratum="neg_nc",
                pdf_path=dest_pdf.relative_to(root).as_posix(),
                sha256=sha,
                pages=pages,
                source_type="polished_ai_slop_decoy",
                doi_or_identifier=f"NC_AI_SLOP_{venue}_{idx + 1:02d}",
                note="Fluent AI-slop decoy (shallow reanalysis, cross-section boilerplate, peripheral citation stuffing, abstract/Study-9 inconsistency)",
            )
        )
    return entries
