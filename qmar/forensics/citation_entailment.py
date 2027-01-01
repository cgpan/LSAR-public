"""Citation Existence, Entailment & Anti-Padding Auditor (`citation_entailment.py`).

Catches two orthogonal failure modes in AI-generated and low-quality manuscripts:
  1. Citation Hallucination / Retraction: Verifies sampled/DOI-carrying references
     against Crossref (with polite disk cache) and flags retracted or non-resolving works, and
     DOIs whose registered title is a different work from the one the reference describes.
     Anything that could not be looked up is reported as `NOT_CHECKED`, never as a pass.
  2. Peripheral Citation Stuffing & Ungrounded Dumps: Scores semantic/lexical entailment
     between every reference in the Bibliography, the manuscript's domain/abstract, and
     its citing paragraph(s), flagging off-topic methodological padding (e.g., stuffing
     conformal-prediction or dynamic-panel papers into a criminology meta-analysis),
     bulk `[a,b,c,d,e]` dumps with zero discussion, and named source studies invoked
     in prose without a matching bibliography entry.
"""

from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from qmar import __version__
from qmar.models import ForensicFinding

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "into",
        "using",
        "based",
        "study",
        "studies",
        "analysis",
        "research",
        "paper",
        "journal",
        "review",
        "results",
        "data",
        "model",
        "models",
        "methods",
        "method",
        "approach",
        "evidence",
        "between",
        "across",
        "among",
        "within",
        "effect",
        "effects",
        "new",
        "use",
        "toward",
        "towards",
        "via",
        "under",
        "over",
        "when",
        "where",
        "which",
        "their",
        "these",
        "those",
        "such",
        "also",
        "more",
        "than",
        "both",
        "each",
    }
)

_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s,;\[\]>\"']+)", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})[a-z]?\b")


def _tokenize_content(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z]{3,}", (text or "").lower())
    return [w for w in words if w not in _STOPWORDS]


def _char_ngrams(tokens: list[str], n: int = 4) -> Counter[str]:
    joined = " ".join(tokens)
    if len(joined) < n:
        return Counter([joined]) if joined else Counter()
    return Counter(joined[i : i + n] for i in range(len(joined) - n + 1))


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if (na > 0 and nb > 0) else 0.0


def _extract_clean_doi(text: str) -> str:
    """Extract and stitch PDF line-wrapped DOIs while filtering incomplete column-break stubs."""
    # 1. Prefer the exact PDF URI annotation inside Markdown links `[label](https://doi.org/10....)`,
    #    which is never split across two-column line breaks even when the visible label wraps!
    md_url_m = re.search(
        r"\]\(\s*https?://(?:dx\.)?doi\.org/(10\.\d{4,9}/(?:[^\s()\[\]\"'>]|\([^\s()\[\]]*\))+)\s*\)",
        text,
        re.IGNORECASE,
    )
    if md_url_m:
        cand = md_url_m.group(1).rstrip(".)]*_;,")
        cand = re.sub(r"(.{6,})\1$", r"\1", cand)
        cand = re.sub(r"\.[A-Z][a-z]{3,}$", "", cand)
        if (
            "/" in cand
            and len(cand.split("/", 1)[1]) >= 5
            and not cand.endswith(("-", "/", "_"))
            and cand.count("(") == cand.count(")")
        ):
            return cand

    # 2. Unwrap any remaining Markdown links putting URL target before visible text, strip emphasis
    norm = re.sub(r"\[([^\]]*)\]\(([^)]*)\)", r" \2 \1 ", text)
    norm = re.sub(r"[*_]+(?=(?:https?://|10\.\d{4,9}/))", "", norm)
    norm = re.sub(r"(10\.\d{4,9}/[^\s,;\[\]>\"']+?)[*_]+(?=\s|$|[.,;)\]])", r"\1", norm)
    # Stitch trailing line-wrap spaces inside a final DOI token at the end of a reference entry
    norm = re.sub(
        r"(10\.\d{4,9}/[^\s,;\[\]>\"']+)\s+([0-9A-Za-z._\-/()]{2,36})\s*\.?\s*$",
        lambda m: (
            m.group(1) + m.group(2)
            if (
                not re.match(
                    r"^(?:Retrieved|Advance|Available|Published|Online|Supplemental)\b",
                    m.group(2),
                    re.IGNORECASE,
                )
                and (
                    any(ch.isdigit() for ch in m.group(2))
                    or m.group(1).endswith(("-", ".", "/", "_"))
                )
            )
            else m.group(0)
        ),
        norm,
    )
    # Collect all candidate DOI matches and pick the longest valid one (in case a wrapped visible
    # fragment precedes a complete DOI string)
    candidates: list[str] = []
    for dm in _DOI_RE.finditer(norm):
        doi = dm.group(1).split(")[")[0]
        # Balance parentheses: strip trailing `)` unless matched by an internal `(` (Elsevier SICI)
        while doi.endswith(")") and doi.count(")") > doi.count("("):
            doi = doi[:-1]
        doi = doi.rstrip(".]*_;,")
        doi = re.sub(r"(.{6,})\1$", r"\1", doi)
        doi = re.sub(r"\.[A-Z][a-z]{3,}$", "", doi)
        if (
            doi.endswith(("-", "/", "_"))
            or "/" not in doi
            or doi.count("(") != doi.count(")")
        ):
            continue
        prefix, suffix = doi.split("/", 1)
        if len(suffix) < 5:
            continue
        # Filter obvious two-column PDF line-break stubs (journal prefix without article id)
        if prefix == "10.1016" and re.match(r"^j\.[a-z]+(?:\.\d{4})?$", suffix, re.IGNORECASE):
            continue
        if prefix == "10.1146" and re.match(
            r"^annurev(?:\.[a-z]+(?:\.\d{1,3})?)?$", suffix, re.IGNORECASE
        ):
            continue
        if prefix == "10.1136" and re.match(r"^[a-z]+\.\d{1,3}$", suffix, re.IGNORECASE):
            continue
        if prefix == "10.1192" and re.match(r"^bjp\.[a-z]{1,3}$", suffix, re.IGNORECASE):
            continue
        if prefix == "10.1177" and (
            re.match(r"^\d{7}[0-9xX]$", suffix) or re.match(r"^\d{9,13}$", suffix)
        ):
            continue
        # Restore hyphen in 8-digit ISSN segments de-hyphenated across PDF line breaks
        # (e.g. `10.1037/00223514.75.3.729` -> `10.1037/0022-3514.75.3.729`,
        #  `10.1111/j.14676494.1989.tb00480.x` -> `10.1111/j.1467-6494.1989.tb00480.x`)
        doi = re.sub(r"^(10\.1037/\d{4})(\d{4}\.)", r"\1-\2", doi)
        doi = re.sub(r"^(10\.1111/j\.\d{4})(\d{4}\.)", r"\1-\2", doi, flags=re.IGNORECASE)
        candidates.append(doi)
    if not candidates:
        return ""
    return max(candidates, key=len)


def _parse_reference_entry(raw: str, idx: int) -> dict[str, Any]:
    cleaned = re.sub(r"^(?:\[\d+\]|\d+\.)\s*", "", raw.strip())
    ym = _YEAR_RE.search(cleaned)
    year = int(ym.group(1)) if ym else 0
    doi = _extract_clean_doi(cleaned)

    # Primary surname: first capitalized surname token
    surname = ""
    lead = cleaned[: ym.start()] if ym and ym.start() > 2 else cleaned[:80]
    sm = re.match(r"^([A-Z][A-Za-z'’\-]{1,30})", lead.strip())
    if sm:
        surname = sm.group(1).replace("’", "'").lower()

    # Title approximation: text after (Year). up to next period
    title_part = cleaned
    if ym:
        after_yr = cleaned[ym.end() :].lstrip(").,: ")
        parts = [p.strip() for p in re.split(r"\.\s+", after_yr) if len(p.strip()) >= 10]
        if parts:
            title_part = parts[0].strip("*_ ")

    return {
        "index": idx,
        "raw": raw,
        "surname": surname,
        "year": year,
        "title": title_part,
        "doi": doi,
        "tokens": _tokenize_content(title_part + " " + cleaned),
    }


def _squash(text: str) -> str:
    """Lower-case letters and digits only, so line breaks and hyphenation cannot hide a word."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return re.sub(r"[^a-z0-9]", "", decomposed.lower())


def _registered_title_matches(
    registered_title: str, reference_text: str, neighbours: str = ""
) -> bool | None:
    """Does the reference describe the work its DOI is registered to?

    Returns None when there is too little to judge: a very short registered title, or an entry that
    is only a fragment of a reference (PDF line breaks often strand a DOI on its own line). The
    reference passes when at least half of the title's distinctive words appear in it or in the
    entries next to it, which tolerates subtitles, imperfect PDF text and badly split lists, but not
    a different paper.
    """
    own_text = re.sub(r"\]\([^)]*\)|https?://\S+|10\.\d{4,9}/\S+", " ", reference_text or "")
    if len(_tokenize_content(own_text)) < 5 or not _YEAR_RE.search(own_text):
        return None
    decomposed = unicodedata.normalize("NFKD", re.sub(r"<[^>]+>", " ", registered_title or ""))
    ascii_title = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    words = list(dict.fromkeys(_tokenize_content(ascii_title)))
    if len(words) < 3:
        return None
    haystack = _squash(f"{neighbours} {reference_text}")
    return sum(w in haystack for w in words) / len(words) >= 0.5


def _reference_list_not_split(references_raw: list[str]) -> str:
    """Explain why the reference list looks unreadable, or return an empty string."""
    if not references_raw:
        return "No reference list could be read, so no reference was checked."
    lumped = [
        r
        for r in references_raw
        if len({d.lower().rstrip(").,;*_") for d in _DOI_RE.findall(r)}) >= 4
        or len(re.findall(r"\((?:19|20)\d{2}[a-z]?\)", r)) >= 6
    ]
    if lumped and sum(map(len, lumped)) >= 0.5 * sum(map(len, references_raw)):
        return (
            f"The reference list could not be split into entries ({len(references_raw)} found, but "
            "most of the text sits in entries that hold several works), so most references were "
            "not checked."
        )
    return ""


def _load_citation_cache(cache_path: Path | None) -> dict[str, Any]:
    if cache_path is None or not cache_path.is_file():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_citation_cache(cache_path: Path | None, cache: dict[str, Any]) -> None:
    if cache_path is None:
        return
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


def _verify_doi_crossref(
    doi: str,
    cache: dict[str, Any],
    *,
    contact: str = "qmar@example.com",
) -> dict[str, Any]:
    key = f"doi:{doi.lower()}"
    if key in cache:
        return dict(cache[key])
    url = f"https://api.crossref.org/works/{doi}"
    headers = {"User-Agent": f"QMAR/{__version__} (mailto:{contact})"}
    try:
        resp = httpx.get(url, timeout=5.0, headers=headers)
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(1.0)
            resp = httpx.get(url, timeout=5.0, headers=headers)
        if resp.status_code == 404:
            # Crossref only indexes Crossref-registered DOIs; DataCite / OSF / Zenodo / CRAN /
            # arXiv / mEDRA DOIs return 404 on Crossref while resolving globally on doi.org.
            try:
                h_resp = httpx.get(
                    f"https://doi.org/api/handles/{doi}",
                    timeout=4.0,
                    headers=headers,
                )
                if h_resp.status_code == 200 and (h_resp.json() or {}).get("responseCode") == 1:
                    res = {"exists": True, "retracted": False, "title": "", "agency": "doi_handle"}
                    cache[key] = res
                    return res
                if h_resp.status_code not in {200, 404}:
                    return {"exists": None, "unchecked_http": h_resp.status_code}
            except Exception:  # noqa: BLE001
                # Crossref does not know this DOI and doi.org did not answer: unknown, not missing.
                return {"exists": None, "network_skipped": True}
            res = {"exists": False, "retracted": False, "title": ""}
            cache[key] = res
            return res
        if resp.status_code != 200:
            return {"exists": None, "unchecked_http": resp.status_code}
        msg = (resp.json() or {}).get("message") or {}
        titles = msg.get("title") or []
        updates = msg.get("update-to") or []
        is_retracted = any(
            "retract" in str(u.get("type", "")).lower()
            or "retract" in str(u.get("label", "")).lower()
            for u in updates
            if isinstance(u, dict)
        )
        if any("retracted:" in str(t).lower() for t in titles):
            is_retracted = True
        res = {
            "exists": True,
            "retracted": is_retracted,
            "title": str(titles[0]) if titles else "",
        }
        cache[key] = res
        return res
    except Exception:  # noqa: BLE001
        return {"exists": None, "network_skipped": True}


def audit_citation_entailment(
    markdown_text: str,
    references_raw: list[str],
    *,
    title: str = "",
    abstract: str = "",
    crossref_enabled: bool = False,
    cache_path: Path | None = None,
    max_doi_checks: int = 15,
    padding_warn_threshold: float = 0.14,
    padding_fail_threshold: float = 0.30,
    hallucination_fail_threshold: float = 0.20,
    contact: str = "qmar@example.com",
) -> tuple[list[ForensicFinding], dict[str, Any]]:
    """Audit bibliography integrity, retraction flags, and paragraph-to-citation entailment."""
    findings: list[ForensicFinding] = []
    parsed_refs = [_parse_reference_entry(r, i + 1) for i, r in enumerate(references_raw)]

    def _not_checked(code: str, message: str) -> None:
        findings.append(
            ForensicFinding(
                code=code, module="citation_entailment", severity="NOT_CHECKED", message=message
            )
        )

    unreadable = _reference_list_not_split(references_raw)
    if unreadable:
        _not_checked("REFERENCES_NOT_READ", unreadable)
    if not parsed_refs:
        return findings, {"n_references": 0, "n_doi_checked": 0, "n_titles_compared": 0}

    # Separate body text (before References heading) from bibliography
    ref_hdr = re.search(
        r"^(?:#{1,6}\s*)?(?:\*{0,2})(?:\d+\.?\s+)?(?:References|Bibliography|Literature\s+Cited)(?:\s+and\s+Notes)?(?:\*{0,2})\s*$",
        markdown_text or "",
        re.IGNORECASE | re.MULTILINE,
    )
    body_text = markdown_text[: ref_hdr.start()] if ref_hdr else (markdown_text or "")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body_text) if len(p.strip()) >= 60]

    paper_topic_tokens = _tokenize_content(f"{title} {abstract} {body_text[:6000]}")
    paper_word_vec = Counter(paper_topic_tokens)
    paper_ngram_vec = _char_ngrams(paper_topic_tokens[:350])

    # 1. Optional Crossref DOI existence & retraction audit
    n_doi_checked = 0
    n_doi_sampled = 0
    n_titles_compared = 0
    invalid_dois: list[str] = []
    retracted_dois: list[str] = []
    title_mismatches: list[str] = []
    if not crossref_enabled:
        _not_checked(
            "DOI_LOOKUP_SWITCHED_OFF",
            f"DOI lookup is switched off, so none of the {len(parsed_refs)} references was "
            "confirmed to exist.",
        )
    else:
        cache = _load_citation_cache(cache_path)
        doi_refs = [r for r in parsed_refs if r["doi"]]
        if len(doi_refs) > max_doi_checks and max_doi_checks > 1:
            # Evenly stratified indices across the entire bibliography (front, middle, and tail)
            sampled_indices = [
                round(i * (len(doi_refs) - 1) / (max_doi_checks - 1))
                for i in range(max_doi_checks)
            ]
            sampled_doi_refs = [doi_refs[idx] for idx in dict.fromkeys(sampled_indices)]
        else:
            sampled_doi_refs = doi_refs
        n_doi_sampled = len(sampled_doi_refs)
        failures_in_a_row = 0
        for ref in sampled_doi_refs:
            label = f"{ref['surname'].title()} ({ref['year']}) DOI:{ref['doi']}"
            # After three failed lookups in a row the service is down; only the cache can still help.
            offline = failures_in_a_row >= 3 and f"doi:{ref['doi'].lower()}" not in cache
            ver = (
                {"exists": None}
                if offline
                else _verify_doi_crossref(ref["doi"], cache, contact=contact)
            )
            if ver.get("exists") is None:
                failures_in_a_row += 1
                continue
            failures_in_a_row = 0
            n_doi_checked += 1
            if ver.get("exists") is False:
                invalid_dois.append(label)
                continue
            if ver.get("retracted") is True:
                # Only penalize if paper doesn't explicitly discuss it as retracted
                if "retract" not in body_text.lower():
                    retracted_dois.append(label)
            beside = references_raw[max(0, ref["index"] - 2) : ref["index"] + 1]
            matches = _registered_title_matches(
                str(ver.get("title") or ""), ref["raw"], " ".join(beside)
            )
            if matches is not None:
                n_titles_compared += 1
                if not matches:
                    title_mismatches.append(f"{label} is registered as '{ver['title'][:80]}'")
        _save_citation_cache(cache_path, cache)

        n_unreachable = n_doi_sampled - n_doi_checked
        if not doi_refs:
            _not_checked(
                "NO_DOI_TO_LOOK_UP",
                f"None of the {len(parsed_refs)} references carries a readable DOI, so none was "
                "confirmed to exist.",
            )
        elif n_unreachable * 3 >= n_doi_sampled:
            _not_checked(
                "DOI_LOOKUP_UNAVAILABLE",
                f"{n_unreachable} of {n_doi_sampled} sampled DOIs could not be looked up (no "
                "connection, or the service refused). Run the check again later.",
            )

    if n_doi_checked >= 4 and (len(invalid_dois) / n_doi_checked) >= hallucination_fail_threshold:
        findings.append(
            ForensicFinding(
                code="HALLUCINATED_NONRESOLVING_DOIS",
                module="citation_entailment",
                severity="HARD_FAIL",
                message=(
                    f"{len(invalid_dois)}/{n_doi_checked} sampled DOIs returned HTTP 404 on Crossref."
                ),
                evidence=" | ".join(invalid_dois[:4]),
                capped_dimension="citation_entailment_and_literature_focus",
                dimension_cap=2.5,
            )
        )
    elif invalid_dois:
        findings.append(
            ForensicFinding(
                code="UNVERIFIED_DOI_REFERENCE",
                module="citation_entailment",
                severity="MAJOR_WARNING",
                message=f"{len(invalid_dois)} reference DOI(s) failed Crossref resolution.",
                evidence=" | ".join(invalid_dois[:3]),
                capped_dimension="citation_entailment_and_literature_focus",
                dimension_cap=5.5,
            )
        )

    if title_mismatches:
        # One or two can be a misprinted DOI, a translated title or a parsing slip, so they are
        # reported without lowering any score. Half of the sample is a pattern.
        severe = (
            len(title_mismatches) >= 4 and len(title_mismatches) >= 0.5 * n_titles_compared
        )
        cap = 2.5 if severe else (5.5 if len(title_mismatches) >= 3 else None)
        findings.append(
            ForensicFinding(
                code="DOI_BELONGS_TO_ANOTHER_WORK",
                module="citation_entailment",
                severity="HARD_FAIL" if severe else "MAJOR_WARNING",
                message=(
                    f"{len(title_mismatches)} of {n_titles_compared} DOIs compared are registered "
                    "to a different title from the one in the reference."
                ),
                evidence=" | ".join(title_mismatches[:3]),
                capped_dimension=(
                    "citation_entailment_and_literature_focus" if cap is not None else None
                ),
                dimension_cap=cap,
            )
        )

    if retracted_dois:
        findings.append(
            ForensicFinding(
                code="UNDISCLOSED_RETRACTED_CITATION",
                module="citation_entailment",
                severity="HARD_FAIL",
                message=f"Manuscript cites {len(retracted_dois)} retracted work(s) without disclosure.",
                evidence=" | ".join(retracted_dois[:3]),
                capped_dimension="citation_entailment_and_literature_focus",
                dimension_cap=3.0,
            )
        )

    # 2. Map references to citing paragraphs and compute entailment
    uses_numbered_cites = len(re.findall(r"\[\d+(?:\s*,\s*\d+)*\]", body_text)) >= 5
    uncited_refs: list[str] = []
    peripheral_refs: list[str] = []

    for ref in parsed_refs:
        citing_paras: list[str] = []
        surname = ref["surname"]
        yr = str(ref["year"]) if ref["year"] else ""
        idx_str = str(ref["index"])

        for p in paragraphs:
            p_low = p.lower()
            matched = False
            if surname and len(surname) >= 3 and surname in p_low:
                if not yr or yr in p_low:
                    matched = True
            if not matched and uses_numbered_cites:
                if re.search(rf"\[(?:\d+\s*,\s*)*{idx_str}(?:\s*,\s*\d+)*\]", p):
                    matched = True
            if matched:
                citing_paras.append(p)

        if not citing_paras:
            if surname and yr:
                uncited_refs.append(f"{surname.title()} ({yr})")
            continue

        ref_tokens = ref["tokens"]
        if len(ref_tokens) < 4:
            continue
        ref_word_vec = Counter(ref_tokens)
        ref_ngram_vec = _char_ngrams(ref_tokens)

        para_tokens = _tokenize_content(" ".join(citing_paras))
        para_word_vec = Counter(para_tokens)
        para_ngram_vec = _char_ngrams(para_tokens[:250])

        # Semantic/lexical entailment score combining exact word TF cosine + subword n-gram cosine
        topic_sim = 0.65 * _cosine_counter(ref_word_vec, paper_word_vec) + 0.35 * _cosine_counter(
            ref_ngram_vec, paper_ngram_vec
        )
        local_sim = 0.65 * _cosine_counter(ref_word_vec, para_word_vec) + 0.35 * _cosine_counter(
            ref_ngram_vec, para_ngram_vec
        )

        # Foundational general statistical methods cited in methods contexts typically share at least
        # 1 content word or >0.055 subword overlap with the local paragraph. Purely off-domain
        # padding (e.g. conformal prediction in a recidivism meta-analysis where conformal is only
        # mentioned as a throwaway parenthetical) falls below 0.040 on topic AND lacks multi-paragraph
        # integration.
        if topic_sim < 0.032 and local_sim < 0.048 and len(citing_paras) == 1:
            peripheral_refs.append(f"{surname.title()} ({yr}): {ref['title'][:65]}")

    n_refs = len(parsed_refs)
    peripheral_rate = len(peripheral_refs) / n_refs if n_refs else 0.0
    uncited_rate = len(uncited_refs) / n_refs if n_refs else 0.0

    if n_refs >= 12 and peripheral_rate >= padding_fail_threshold:
        findings.append(
            ForensicFinding(
                code="SEVERE_PERIPHERAL_CITATION_PADDING",
                module="citation_entailment",
                severity="HARD_FAIL",
                message=(
                    f"{len(peripheral_refs)}/{n_refs} ({peripheral_rate:.0%}) references exhibit "
                    "near-zero topical and local-paragraph entailment (citation stuffing)."
                ),
                evidence=" | ".join(peripheral_refs[:4]),
                capped_dimension="citation_entailment_and_literature_focus",
                dimension_cap=3.5,
            )
        )
    elif n_refs >= 10 and peripheral_rate >= padding_warn_threshold:
        findings.append(
            ForensicFinding(
                code="PERIPHERAL_CITATION_STUFFING",
                module="citation_entailment",
                severity="MAJOR_WARNING",
                message=(
                    f"{len(peripheral_refs)}/{n_refs} ({peripheral_rate:.0%}) references appear "
                    "tangential/off-domain relative to the manuscript topic and citing context."
                ),
                evidence=" | ".join(peripheral_refs[:4]),
                capped_dimension="citation_entailment_and_literature_focus",
                dimension_cap=5.2,
            )
        )

    if n_refs >= 10 and uncited_rate > 0.22:
        findings.append(
            ForensicFinding(
                code="UNCITED_BIBLIOGRAPHY_ENTRIES",
                module="citation_entailment",
                severity="MAJOR_WARNING",
                message=(
                    f"{len(uncited_refs)}/{n_refs} ({uncited_rate:.0%}) bibliography entries "
                    "have no detectable in-text citation."
                ),
                evidence=", ".join(uncited_refs[:6]),
                capped_dimension="citation_entailment_and_literature_focus",
                dimension_cap=5.8,
            )
        )

    # 3. Bulk ungrounded citation dumps: >= 7 semicolon-chained citations in one bracket repeatedly
    bulk_clusters = 0
    for paren in re.findall(r"\(([^()]{50,450})\)", body_text):
        semi_parts = [p.strip() for p in paren.split(";") if _YEAR_RE.search(p)]
        if len(semi_parts) >= 7:
            bulk_clusters += 1
    if bulk_clusters >= 4:
        findings.append(
            ForensicFinding(
                code="BULK_CITATION_DUMPING",
                module="citation_entailment",
                severity="MAJOR_WARNING",
                message=(
                    f"Detected {bulk_clusters} bulk citation clusters (>= 7 semicolon-chained "
                    "citations in a single parenthetical)."
                ),
                capped_dimension="citation_entailment_and_literature_focus",
                dimension_cap=5.8,
            )
        )

    # 4. In-text Author (Year) citations missing from Bibliography
    def _norm_surname(val: str) -> str:
        return re.sub(r"[^a-z]", "", val.lower())

    bib_norm_surnames = {_norm_surname(r["surname"]) for r in parsed_refs if r["surname"]}
    raw_refs_joined_norm = re.sub(r"[^a-z0-9]", "", " ".join(references_raw).lower())
    missing_intext: set[str] = set()
    _non_author_words = {
        "table",
        "figure",
        "section",
        "equation",
        "model",
        "study",
        "phase",
        "wave",
        "appendix",
        "chapter",
        "hypothesis",
        "experiment",
        "version",
        "panel",
        "step",
        "grade",
        "cohort",
        "spring",
        "fall",
        "winter",
        "summer",
        "january",
        "february",
        "march",
        "april",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "act",
        "title",
        "rule",
        "law",
        "code",
        "public",
    }
    for m in re.finditer(
        r"\b([A-Z][a-zA-Z'’\-]{2,24})(?:\s+et\s+al\.|\s+(?:&|and)\s+[A-Z][a-zA-Z'’\-]+)\s*\(\s*((?:19|20)\d{2})\s*\)",
        body_text,
    ):
        sname = _norm_surname(m.group(1))
        yr = m.group(2)
        if len(sname) < 3 or sname in _non_author_words:
            continue
        if (
            sname not in bib_norm_surnames
            and f"{sname}{yr}" not in raw_refs_joined_norm
            and sname not in raw_refs_joined_norm
        ):
            missing_intext.add(f"{m.group(1)} ({yr})")

    if len(missing_intext) >= 4 and len(bib_norm_surnames) >= 8:
        findings.append(
            ForensicFinding(
                code="MISSING_BIBLIOGRAPHY_FOR_INTEXT_CITATIONS",
                module="citation_entailment",
                severity="MAJOR_WARNING",
                message=(
                    f"Detected {len(missing_intext)} multi-author in-text citation(s) "
                    "absent from the References list."
                ),
                evidence=", ".join(sorted(missing_intext)[:6]),
                capped_dimension="citation_entailment_and_literature_focus",
                dimension_cap=5.2,
            )
        )

    metrics = {
        "n_references": n_refs,
        "n_doi_sampled": n_doi_sampled,
        "n_doi_checked": n_doi_checked,
        "n_titles_compared": n_titles_compared,
        "n_invalid_dois": len(invalid_dois),
        "n_title_mismatches": len(title_mismatches),
        "n_retracted_dois": len(retracted_dois),
        "n_peripheral_refs": len(peripheral_refs),
        "peripheral_padding_rate": round(peripheral_rate, 4),
        "n_uncited_refs": len(uncited_refs),
        "n_missing_intext_citations": len(missing_intext),
        "n_bulk_citation_clusters": bulk_clusters,
    }
    return findings, metrics
