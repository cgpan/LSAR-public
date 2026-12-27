"""Blind Format-De-Fingerprinting Normalizer (`qmar/forensics/defingerprinter.py`).

Converts human published journal PDFs, unpublished manuscripts, and AI/QMARS-generated
PDFs into an identical origin-blinded Markdown representation (`BlindedManuscript`)
so downstream referee models evaluate substantive scientific merit rather than
typographic origin, publisher mastheads, or generator watermarks.
"""

from __future__ import annotations

import contextlib
import hashlib
import re
import sys
from pathlib import Path

from qmar.models import BlindedManuscript

#: Maximum blinded manuscript characters passed to Stage 4 referees (~70k tokens, well inside
#: Sonnet 5.6's 200k-token context window), preserving full Results/Discussion/References on
#: 25,000-word Psychological Bulletin & Review of Educational Research syntheses.
MAX_BLINDED_CHARS: int = 280_000

#: Generator-specific byline, template, and pipeline-artifact fingerprints.
_GENERATOR_REPLACEMENTS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "publisher_typesetter_slug",
        re.compile(
            r"(?:\d+\*{0,2}\s+)?(?:_?research-article_?\s+)?(?:\d{4,8}\s+)?[A-Z]{2,5}XXX10\.\d{4,9}/[A-Za-z0-9._\-]+",
            re.IGNORECASE,
        ),
        "",
    ),
    (
        "journal_issue_header_line",
        re.compile(
            r"^[#*_ \t]*[A-Z][A-Za-z &:\-]{2,55}[_* \t]*\(\d{4}\),\s*\*{0,2}\d+\*{0,2},\s*\d+[\u2013\-]\d+.*$",
            re.MULTILINE,
        ),
        "",
    ),
    (
        "qmars_author_byline",
        re.compile(
            r"\bQuantitative\s+Methods\s+Automated\s+Research\s+System\b",
            re.IGNORECASE,
        ),
        "[Author Names Blinded]",
    ),
    (
        "edmars_domain",
        re.compile(r"\bedmars\.ai\b", re.IGNORECASE),
        "[Affiliation Blinded]",
    ),
    (
        "qmars_system_token",
        re.compile(r"\b(?:QMARS|EDM-ARS|EDM_ARS|LSAR-public)\b"),
        "the research workflow",
    ),
    (
        "qmars_lineage_filename",
        re.compile(r"\bmacro_lineage\.json\b", re.IGNORECASE),
        "reproducibility_lineage_manifest",
    ),
    (
        "qmars_protocol_filename",
        re.compile(
            r"\bfrozen_(?:meta_)?(?:protocol|design)\.json\b",
            re.IGNORECASE,
        ),
        "preregistered_protocol_record",
    ),
    (
        "qmars_rocrate_filename",
        re.compile(r"\bro-crate-metadata\.json\b|\bRO-Crate\b", re.IGNORECASE),
        "archival_metadata_package",
    ),
    (
        "qmars_prov_filename",
        re.compile(
            r"\bprovenance_manifest\.json\b|\bW3C\s+PROV(?:-O)?\b",
            re.IGNORECASE,
        ),
        "provenance_record",
    ),
    (
        "qmars_audit_filenames",
        re.compile(
            r"\b(?:prisma_flow|extraction_audit|venue_parity_report|visual_geometry_report|"
            r"symbolic_proof_report|claim_ledger|dag_checkpoint)\.json\b",
            re.IGNORECASE,
        ),
        "supplemental_audit_record",
    ),
    (
        "qmars_cli_commands",
        re.compile(
            r"\bpython\s+-m\s+qmars\s+[a-z\-]+\b|\b(?:verify-pipeline|verify-theory|compare-venues)\b",
            re.IGNORECASE,
        ),
        "reproducibility_verification_check",
    ),
)

#: Publisher, journal-masthead, and preprint-server origin fingerprints.
_PUBLISHER_LINE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "running_head",
        re.compile(r"^\s*Running\s+head\s*:.*$", re.IGNORECASE | re.MULTILINE),
    ),
    (
        "sage_author_running_header",
        re.compile(
            r"(?:^\s*\*{0,2}[A-Z][A-Za-z'’\-\u00C0-\u017F]+\s+et\s+al\.\*{0,2}\s+|"
            r"\s+\*{0,2}[A-Z][A-Za-z'’\-\u00C0-\u017F]+\s+et\s+al\.\*{0,2}\s*$)",
            re.MULTILINE,
        ),
    ),
    (
        "publisher_copyright",
        re.compile(
            r"^.*(?:Copyright\s*(?:©|\(c\))|All\s+rights\s+reserved|"
            r"American\s+Psychological\s+Association|Wiley\s+Periodicals|"
            r"John\s+Wiley\s+&\s+Sons|SAGE\s+Publications|Springer\s+Nature|"
            r"Elsevier\s+B\.?V\.?|Cambridge\s+University\s+Press|"
            r"Creative\s+Commons\s+Attribution|Licensed\s+under\s+CC[- ]BY|"
            r"ACM\s+ISBN|Permission\s+to\s+make\s+digital\s+or\s+hard\s+copies).*$",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "editorial_dates",
        re.compile(
            r"^.*(?:Received\s*:?\s*[A-Z][a-z]+\s+\d{1,2},?\s+\d{4}|"
            r"Accepted\s*:?\s*[A-Z][a-z]+\s+\d{1,2},?\s+\d{4}|"
            r"Revised\s*:?\s*[A-Z][a-z]+\s+\d{1,2},?\s+\d{4}|"
            r"First\s+published\s+online|Advance\s+online\s+publication).*$",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "preprint_banner",
        re.compile(
            r"^.*(?:arXiv:\d{4}\.\d{4,5}(?:v\d+)?|PsyArXiv\s+Preprint|EdArXiv\s+Preprint|"
            r"medRxiv\s+preprint|bioRxiv\s+preprint|OSF\s+Preprints|"
            r"This\s+preprint\s+has\s+not\s+undergone\s+peer\s+review|"
            r"Working\s+Paper\s+-\s+Do\s+not\s+cite).*$",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "download_watermark",
        re.compile(
            r"^.*(?:Downloaded\s+from\s+https?://|Download\s+date\s*:|E-?mail\s+address\s*:|"
            r"Citation\s+for\s+published\s+version|Link\s+to\s+publication\s+in|"
            r"Author\s+Note\s*$|Correspondence\s+concerning\s+this\s+article).*$",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
)

#: Verification patterns that MUST NOT appear anywhere in blinded output.
BLINDING_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "qmars_byline_leak",
        re.compile(r"Quantitative\s+Methods\s+Automated\s+Research\s+System", re.IGNORECASE),
    ),
    ("edmars_domain_leak", re.compile(r"\bedmars\.ai\b", re.IGNORECASE)),
    ("qmars_token_leak", re.compile(r"\b(?:QMARS|EDM-ARS)\b")),
    ("qmars_macro_lineage_leak", re.compile(r"\bmacro_lineage\.json\b", re.IGNORECASE)),
    (
        "qmars_frozen_protocol_leak",
        re.compile(r"\bfrozen_(?:meta_)?protocol\.json\b", re.IGNORECASE),
    ),
    ("arxiv_watermark_leak", re.compile(r"arXiv:\d{4}\.\d{4,5}", re.IGNORECASE)),
    ("email_leak", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")),
    ("orcid_leak", re.compile(r"orcid\.org/\d{4}-\d{4}-\d{4}-\d{3}[\dX]", re.IGNORECASE)),
)


def extract_pdf_to_raw_markdown(pdf_path: Path) -> tuple[str, int]:
    """Convert PDF to raw Markdown and page count with 3-tier PyMuPDF fallback."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # PyMuPDF prints advice to stdout, which would corrupt `--json` output.
    with contextlib.redirect_stdout(sys.stderr):
        return _extract_pdf_to_raw_markdown(pdf_path)


def _extract_pdf_to_raw_markdown(pdf_path: Path) -> tuple[str, int]:
    import fitz

    if hasattr(fitz, "set_messages"):
        fitz.set_messages(stream=sys.stderr)

    doc = fitz.open(str(pdf_path))
    page_count = len(doc)
    doc.close()

    raw_md = ""
    try:
        import pymupdf4llm

        raw_md = pymupdf4llm.to_markdown(str(pdf_path))
    except Exception:  # noqa: BLE001
        raw_md = ""

    if not raw_md.strip():
        try:
            import pymupdf4llm

            if hasattr(pymupdf4llm, "use_layout"):
                pymupdf4llm.use_layout(False)
                try:
                    raw_md = pymupdf4llm.to_markdown(str(pdf_path))
                finally:
                    try:
                        pymupdf4llm.use_layout(True)
                    except Exception:  # noqa: BLE001
                        pass
        except Exception:  # noqa: BLE001
            raw_md = ""

    if not raw_md.strip():
        doc = fitz.open(str(pdf_path))
        blocks_out: list[str] = []
        for page in doc:
            for blk in page.get_text("blocks", sort=True):
                if blk[6] == 0 and str(blk[4]).strip():
                    blocks_out.append(str(blk[4]).strip())
        doc.close()
        raw_md = "\n\n".join(blocks_out)

    return raw_md, page_count


#: Markdown list marker in front of a reference entry (`- `, `* `, `\u2022 `).
_LIST_ITEM_RE = re.compile(r"^(?:[-*\u2022\u25e6\u25aa]\s+)+(?=\S)")


def _strip_repository_cover_page(text: str) -> tuple[str, bool]:
    """Strip Page-1 Green-OA institutional repository cover sheets (Pure, VU, Bath, ePrints)."""
    head_window = text[:6500]
    if not re.search(
        r"(?:Citation\s+for\s+published\s+version|Research\s+Portal|Take\s+down\s+policy|"
        r"Institutional\s+Repository|Accepted\s+author\s+manuscript)",
        head_window,
        re.IGNORECASE,
    ):
        return text, False
    # Locate the end of the repository disclaimer block (typically ends after Take down policy /
    # General rights / Link to publication / repository URL, right before the real title or Abstract)
    end_markers = list(
        re.finditer(
            r"(?:Take\s+down\s+policy[\s\S]{0,900}?\n\s*\n|"
            r"General\s+rights[\s\S]{0,900}?\n\s*\n|"
            r"Link\s+to\s+publication\s+in\s+[^\n]+\n+"
            r"(?:https?://\S+\n+)?)",
            head_window,
            re.IGNORECASE,
        )
    )
    if end_markers:
        cut = end_markers[-1].end()
        return text[cut:].lstrip(), True
    # Fallback: cut up to Abstract if cover sheet has Citation for published version
    abs_m = re.search(
        r"^(?:#{1,3}\s*)?\*{0,2}Abstract\*{0,2}[:.]?\s*$",
        head_window,
        re.IGNORECASE | re.MULTILINE,
    )
    if abs_m and abs_m.start() > 200:
        # Keep the last non-empty heading/line before Abstract as the article title
        pre_lines = [
            ln.strip()
            for ln in head_window[: abs_m.start()].splitlines()
            if ln.strip()
            and not re.search(
                r"(?:Citation\s+for\s+published|Research\s+Portal|https?://|doi\.org|vol\.|pp\.)",
                ln,
                re.IGNORECASE,
            )
        ]
        kept_title = pre_lines[-1] if pre_lines else ""
        return f"{kept_title}\n\n{text[abs_m.start():].lstrip()}".strip(), True
    return text, False


def _strip_front_matter_authors(text: str) -> tuple[str, bool]:
    """Strip author/affiliation lines between Title and Abstract."""
    abs_match = re.search(
        r"^(?:#{1,3}\s*)?\*{0,2}Abstract\*{0,2}[:.]?\s*$",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    if not abs_match:
        return text, False
    head = text[: abs_match.start()]
    tail = text[abs_match.start() :]
    lines = [ln for ln in head.splitlines() if ln.strip()]
    if not lines:
        return text, False
    # Preserve the title (first 1-2 heading/bold lines before blank/author indicators)
    title_lines: list[str] = []
    for ln in head.splitlines():
        s = ln.strip()
        if not s:
            if title_lines:
                break
            continue
        title_lines.append(s)
        if len(" ".join(title_lines)) > 160:
            break
    rebuilt_head = "\n".join(title_lines).strip()
    changed = len(lines) > len(title_lines)
    return f"{rebuilt_head}\n\n{tail.lstrip()}", changed


def _collapse_double_spaced_prose(text: str) -> str:
    """Normalize apa7 double-spaced single-line breaks without corrupting tables/headings."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        # Drop repeated all-caps running-head + page-number lines (both `<CAPS> <page>` and `<page> <CAPS>`)
        if re.match(r"^[A-Z0-9 ,'’\-–—:.…&]{12,}\s+\*{0,2}\d{1,4}\*{0,2}$", stripped):
            i += 1
            continue
        if re.match(r"^\*{0,2}\d{1,4}\*{0,2}\s+[A-Z0-9 ,'’\-–—:.…&]{10,}$", stripped):
            i += 1
            continue
        # Drop numbered institutional affiliation lines (`1 Department of Psychology, University of ...`)
        if re.match(
            r"^(?:#{1,4}\s*)?(?:\*{0,2})\d{1,2}(?:\*{0,2})\s+"
            r"(?:Department|School|Faculty|Institute|Center|Centre|College|Division)\s+of\b.*$",
            stripped,
            re.IGNORECASE,
        ):
            i += 1
            continue
        # Drop bare page numbers
        if re.match(r"^\d{1,3}$", stripped):
            i += 1
            continue
        out.append(line)
        i += 1
    cleaned = "\n".join(out)
    cleaned = re.sub(r"-{3,}\s*\n\s*Page\s+\d+\s*\n\s*-{3,}", "\n", cleaned)
    cleaned = re.sub(r"(\n---\n){2,}", "\n", cleaned)
    cleaned = re.sub(r"\n{4,}", "\n\n", cleaned)
    return cleaned.strip()


def _extract_title_abstract_sections_refs(
    blinded_md: str,
) -> tuple[str, str, list[str], list[str]]:
    """Deterministically extract title, abstract, section headings, and raw references."""
    # Title: skip residual numeric/DOI/journal-issue lines and pick first genuine title line(s)
    title = "Untitled Manuscript"
    title_parts: list[str] = []
    for line in blinded_md.splitlines()[:35]:
        s = line.strip()
        if not s:
            if title_parts:
                break
            continue
        s_clean = re.sub(r"^#{1,4}\s*", "", s).strip("*_ ").strip()
        if not s_clean or s_clean.lower() in {
            "abstract",
            "[author names blinded]",
            "[affiliation blinded]",
        }:
            if title_parts:
                break
            continue
        if re.match(
            r"^(?:10\.\d{4,9}/|doi\s*:|vol\.?\s*\d|issn\b|\d+\s*$)", s_clean, re.IGNORECASE
        ):
            continue
        if re.search(r"\b10\.\d{4,9}/\S+", s_clean) and len(s_clean.split()) <= 4:
            continue
        if len(s_clean) >= 10 or title_parts:
            title_parts.append(s_clean)
            if len(" ".join(title_parts)) >= 140 or s.startswith("#"):
                break
    if title_parts:
        title = re.sub(r"\s+", " ", " ".join(title_parts)).strip()[:240]

    # Abstract
    abstract = ""
    abs_m = re.search(
        r"^(?:#{1,3}\s*)?\*{0,2}Abstract\*{0,2}[:.]?\s*$",
        blinded_md,
        re.IGNORECASE | re.MULTILINE,
    )
    if abs_m:
        tail = blinded_md[abs_m.end() :]
        collected: list[str] = []
        for raw_ln in tail.splitlines():
            ln = raw_ln.strip()
            if not ln:
                if sum(len(x) for x in collected) > 350:
                    # Wait to see if this is double-spaced vs end of abstract
                    continue
                continue
            if ln.startswith("#") or re.match(r"^\*{2}(?:\d+\.?\s+)?[A-Z][^*]{2,70}\*{2}$", ln):
                if collected:
                    break
            if re.match(r"^(?:\*{0,2})Keywords?(?:\*{0,2})\s*[:\-]", ln, re.IGNORECASE):
                break
            collected.append(ln)
            if sum(len(x) for x in collected) > 2600:
                break
        abstract = re.sub(r"\s+", " ", " ".join(collected)).strip()

    if not abstract:
        for para in re.split(r"\n\s*\n", blinded_md[:7000]):
            p = re.sub(r"\s+", " ", para.strip())
            if len(p) >= 220 and not p.startswith("#") and not p.startswith("|"):
                abstract = p[:2200]
                break

    # Sections
    sections: list[str] = []
    for m in re.finditer(r"^#{1,3}\s+(.+)$", blinded_md, re.MULTILINE):
        sec = m.group(1).strip("*_ ").strip()
        if sec and sec != title and len(sec) <= 110:
            sections.append(sec)
    if len(sections) < 3:
        for m in re.finditer(
            r"^\*{2}(\d+(?:\.\d+)*\.?\s+[A-Z][^*\n]{2,80}|[A-Z][A-Za-z0-9 ,:\-&/]{3,65})\*{2}\s*$",
            blinded_md,
            re.MULTILINE,
        ):
            sec = m.group(1).replace("**", " ").strip()
            if sec and sec != title and not any(ch in sec for ch in ".?!"):
                sections.append(sec)
    if len(sections) < 3:
        for m in re.finditer(
            r"^\s*(\d+(?:\.\d+)*[.\s]+[A-Z][A-Za-z0-9 ,:\-&/]{2,75})\s*$",
            blinded_md,
            re.MULTILINE,
        ):
            sections.append(m.group(1).strip())

    # Raw References
    def _join_reference_lines(parts: list[str]) -> str:
        if not parts:
            return ""
        acc = parts[0].strip()
        for nxt_raw in parts[1:]:
            nxt = nxt_raw.strip()
            if not nxt:
                continue
            prev_clean = acc.rstrip("*_ ")
            nxt_clean = nxt.lstrip("*_ ")
            # If the previous line ended inside an active URL or DOI token (line-wrapped in 2-col PDF),
            # stitch directly without inserting a space ONLY when nxt_clean starts with a valid
            # lowercase/digit/punctuation DOI continuation (never a Capitalized author/heading word!).
            if (
                not prev_clean.endswith(")")
                and re.search(
                    r"(?:https?://\S*|doi:\s*\S*|10\.\d{4,9}/\S*)$",
                    prev_clean,
                    re.IGNORECASE,
                )
                and re.match(r"^[0-9a-z._\-/()]+\S*(?:\s*\.?)?$", nxt_clean)
            ):
                acc = prev_clean + nxt_clean
            else:
                acc = acc + " " + nxt
        return re.sub(r"\s+", " ", acc).strip()

    references: list[str] = []
    ref_hdr = re.search(
        r"^(?:#{1,6}\s*)?(?:\*{0,2})(?:\d+\.?\s+)?(?:References|Bibliography|Literature\s+Cited)(?:\s+and\s+Notes)?(?:\*{0,2})\s*$",
        blinded_md,
        re.IGNORECASE | re.MULTILINE,
    )
    if ref_hdr:
        ref_tail = blinded_md[ref_hdr.end() :]
        # Stop at Appendix / Supplemental if after references
        app_hdr = re.search(
            r"^(?:#{1,6}\s*|\*{2})?(?:Appendix|Supplementary|Online\s+Supplement)\b",
            ref_tail,
            re.IGNORECASE | re.MULTILINE,
        )
        if app_hdr and app_hdr.start() > 400:
            ref_tail = ref_tail[: app_hdr.start()]
        cur: list[str] = []
        last_surname_prefix = ""
        _new_author_year_re = re.compile(
            r"^(?:\[\d+\]|\d+\.\s+|[—\u2014\-]{2,3}\.?\s*|"
            r"[A-Z][A-Za-z'’\-\u00C0-\u017F]+(?:\s+[A-Z][A-Za-z'’\-\u00C0-\u017F]+)?,\s*(?:[A-Z]\.|[A-Z][a-z]+))"
        )
        for raw_ln in ref_tail.splitlines():
            s = raw_ln.strip()
            # Newer pymupdf4llm releases print every reference as a list item (`- Author, A. ...`).
            is_list_item = bool(_LIST_ITEM_RE.match(s))
            if is_list_item:
                s = _LIST_ITEM_RE.sub("", s)
            if not s:
                # Double-spaced PDFs put blank lines between EVERY wrapped line of one reference;
                # do NOT flush on blank lines alone -- flush only when a genuine new entry starts!
                continue
            if re.match(r"^\d{1,3}$", s):
                continue
            starts_new = bool(_new_author_year_re.match(s)) and (
                bool(re.match(r"^(?:\[\d+\]|\d+\.\s+|[—\u2014\-]{2,3})", s))
                or bool(
                    re.search(
                        r"\(\s*(?:19|20)\d{2}[a-z]?|\bin\s+press\b|\bn\.d\.\b", s, re.IGNORECASE
                    )
                )
                or (cur and bool(re.search(r"(?:10\.\d{4,9}/|https?://|\d+[–\-]\d+\.?$)", cur[-1])))
            )
            # A list item that carries its own year is a new entry even when the author name does not
            # fit the pattern above (organisations, `van der ...`, a single surname).
            if is_list_item and re.search(r"\b(?:19|20)\d{2}[a-z]?\b|\bin\s+press\b|\bn\.d\.", s):
                starts_new = True
            if starts_new and cur:
                joined = _join_reference_lines(cur)
                if len(joined) >= 25:
                    references.append(joined)
                if re.match(r"^[—\u2014\-]{2,3}", s) and last_surname_prefix:
                    s = re.sub(r"^[—\u2014\-]{2,3}\.?\s*", last_surname_prefix + " ", s)
                cur = [s]
            else:
                cur.append(s)
            lead_m = re.match(r"^([A-Z][A-Za-z'’\-\u00C0-\u017F]+,\s*[A-Z]\.)", s)
            if lead_m:
                last_surname_prefix = lead_m.group(1)
        if cur:
            joined = _join_reference_lines(cur)
            if len(joined) >= 25:
                references.append(joined)

    return title, abstract, sections, references


def defingerprint_markdown(
    raw_markdown: str,
    *,
    page_count: int = 0,
    raw_pdf_sha256: str = "",
) -> BlindedManuscript:
    """Apply deterministic blind format-de-fingerprinting to converted Markdown."""
    text = raw_markdown or ""
    stripped_tags: set[str] = set()

    # Apply generator & publisher header strips BEFORE title/front-matter extraction
    # so publisher XML slugs and journal volume headers never masquerade as the title.
    for tag, pattern, repl in _GENERATOR_REPLACEMENTS:
        if pattern.search(text):
            text = pattern.sub(repl, text)
            stripped_tags.add(tag)

    for tag, pattern in _PUBLISHER_LINE_PATTERNS:
        if pattern.search(text):
            text = pattern.sub("", text)
            stripped_tags.add(tag)

    text, repo_cover_stripped = _strip_repository_cover_page(text)
    if repo_cover_stripped:
        stripped_tags.add("repository_cover_page")

    text, front_stripped = _strip_front_matter_authors(text)
    if front_stripped:
        stripped_tags.add("front_matter_author_block")

    # Strip emails and ORCIDs anywhere in manuscript
    if re.search(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", text):
        text = re.sub(
            r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}",
            "[email-blinded]",
            text,
        )
        stripped_tags.add("email_address")

    if re.search(r"(?:https?://)?orcid\.org/\d{4}-\d{4}-\d{4}-\d{3}[\dX]", text, re.IGNORECASE):
        text = re.sub(
            r"(?:https?://)?orcid\.org/\d{4}-\d{4}-\d{4}-\d{3}[\dX]",
            "[orcid-blinded]",
            text,
            flags=re.IGNORECASE,
        )
        stripped_tags.add("orcid")

    # Strip Acknowledgments / Funding / Author Contributions disclosure blocks
    ack_pat = re.compile(
        r"\n(?:#{1,3}\s*|\*{2})(?:Acknowledgm?ents?|Funding(?:\s+Information)?|"
        r"Author\s+Contributions?|Declaration\s+of\s+Conflicting\s+Interests?)\*{0,2}\s*\n"
        # Stop at the next heading. An undecorated `References` line counts as one; without it this
        # pattern ran to the end of the file and deleted the whole reference list.
        r"[\s\S]*?(?=\n(?:#{1,6}\s+|\*{2}(?:References|Bibliography|Appendix|\d+\.?\s+[A-Z])|"
        r"[ \t]*(?:References|Bibliography|Literature\s+Cited|Appendix(?:\s+[A-Z0-9]{1,3})?)[ \t]*\n)|\Z)",
        re.IGNORECASE,
    )
    if ack_pat.search(text):
        text = ack_pat.sub("\n", text)
        stripped_tags.add("acknowledgments_funding_block")

    text = _collapse_double_spaced_prose(text)
    if len(text) > MAX_BLINDED_CHARS:
        # Preserve head + methods/results + references tail rather than slicing off tail
        head_budget = int(MAX_BLINDED_CHARS * 0.78)
        tail_budget = MAX_BLINDED_CHARS - head_budget - 80
        text = (
            text[:head_budget]
            + "\n\n[... middle supplemental display lines condensed for review ...]\n\n"
            + text[-tail_budget:]
        )

    title, abstract, sections, refs = _extract_title_abstract_sections_refs(text)
    words = len(text.split())

    return BlindedManuscript(
        title=title,
        abstract=abstract,
        sections=sections,
        page_count=page_count,
        word_count=words,
        blinded_markdown=text,
        raw_pdf_sha256=raw_pdf_sha256,
        stripped_fingerprints=sorted(stripped_tags),
        references_raw=refs,
    )


def defingerprint_pdf(pdf_path: str | Path) -> BlindedManuscript:
    """Convert `pdf_path` and produce an origin-blinded `BlindedManuscript`."""
    p = Path(pdf_path)
    sha256 = hashlib.sha256(p.read_bytes()).hexdigest()
    raw_md, page_count = extract_pdf_to_raw_markdown(p)
    return defingerprint_markdown(raw_md, page_count=page_count, raw_pdf_sha256=sha256)


def verify_blinding_clean(blinded_text: str) -> list[str]:
    """Return list of leaked fingerprint codes (empty when 100% clean)."""
    leaks: list[str] = []
    for code, pat in BLINDING_FORBIDDEN_PATTERNS:
        if pat.search(blinded_text or ""):
            leaks.append(code)
    return leaks
