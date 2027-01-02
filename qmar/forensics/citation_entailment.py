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

import hashlib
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


_PLAIN_LETTERS = str.maketrans(
    {"ø": "o", "ł": "l", "đ": "d", "ı": "i", "ß": "ss", "æ": "ae", "œ": "oe", "’": "'"}
)
#: Accents that the PDF conversion sets next to their letter (`Schro¨der`), and hyphens, also at the
#: end of a line.
_LOOSE_SIGNS_RE = re.compile(
    "[\u00a8\u00af\u00b4\u00b8\u02c6\u02c7\u02d8-\u02dd]|[\u00ad\u2010-\u2013-](?:\\s*\\n\\s*)?"
)


def _plain(text: str) -> str:
    """Lower case without accents, hyphens and line breaks, to find a name in any spelling."""
    text = unicodedata.normalize("NFKD", _LOOSE_SIGNS_RE.sub("", text).lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text.translate(_PLAIN_LETTERS))


def _outside_reference_list(text: str, list_start: int | None, references_raw: list[str]) -> str:
    """The text before the reference list and after it, where an appendix can cite works too."""
    if list_start is None:
        return text
    last = references_raw[-1]
    at = text.rfind(last[:40], list_start)
    return text[:list_start] + "\n" + (text[at + len(last) :] if at >= 0 else "")


def _is_named(raw_reference: str, year: str, plain_text: str) -> bool:
    """Is the first author of a reference named together with its year?"""
    author = re.match(r"[\W\d_]*([^\W\d_][^,.(;:]*)", raw_reference)
    # Some styles set the initials right after the name, without a comma: `Schröder U`.
    name = _plain(re.sub(r"(?:\s+[A-Z]{1,3})+\s*$", "", author.group(1))).strip() if author else ""
    return len(name) >= 3 and bool(
        re.search(rf"\b{re.escape(name)}\b.{{0,150}}?{year}", plain_text)
    )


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


#: The end of a link can slip into the next entry: `[175](https://doi.org/10.1162/x.175) Next, A. ...`
_STARTS_WITH_DOI_RE = re.compile(
    r"^\W*(?:\[[^\]]*\]\(\s*)?(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?10\.\d{4,9}/", re.IGNORECASE
)
_LINKS_RE = re.compile(
    r"\]\([^)]*\)|https?://\S+|\bdoi:|10\.\d{4,9}/\S+|[*_\[\]]", re.IGNORECASE
)


#: What stands in the place of the year, if a work has none.
_DATE_RE = re.compile(
    rf"{_YEAR_RE.pattern}|\bn\.\s?d\.|\b(?:in press|forthcoming|in preparation|under review|submitted)\b",
    re.IGNORECASE,
)


def _without_links(reference_text: str) -> str:
    return " ".join(_LINKS_RE.sub(" ", reference_text).split())


def _label(entry: dict[str, Any], doi: str) -> str:
    name = entry["surname"].title() or _without_links(entry["raw"])[:30].split(",")[0].strip()
    return f"{name} ({entry['year']}) DOI:{doi}"


def _same_work(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Do two entries of the list describe the same work? Their titles decide, if both have a year."""
    field = "title" if a["year"] and b["year"] else "raw"
    words = [set(_tokenize_content(_without_links(r[field]))) for r in (a, b)]
    smaller = min(map(len, words))
    same_author = a["surname"] == b["surname"] or not (a["surname"] and b["surname"])
    return same_author and smaller > 0 and len(words[0] & words[1]) >= 0.75 * smaller


def _entries_of_the_doi(
    ref: dict[str, Any], parsed_refs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The entries whose work the DOI can belong to.

    Normally that is the entry itself. But a badly split list can cut a reference before its DOI or
    in the middle of the link. An entry with nothing but page numbers and a DOI belongs to the one
    before. If an entry starts with the DOI, it can belong to either of them.
    """
    before = parsed_refs[ref["index"] - 2] if ref["index"] >= 2 else None
    if before is None or before["doi"].lower() not in {"", ref["doi"].lower()}:
        return [ref]
    own_text = _without_links(ref["raw"])
    if len(_tokenize_content(own_text)) < 5 and not _DATE_RE.search(own_text):
        return [before]
    start = _STARTS_WITH_DOI_RE.search(ref["raw"])
    at = ref["raw"].lower().find(ref["doi"].lower())
    if start and 0 <= at < start.end() and not _STARTS_WITH_DOI_RE.search(before["raw"]):
        return [before, ref]
    return [ref]


def _references_with_dois(parsed_refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The references whose DOIs are looked up, each with the entries that describe its work.

    Different works under one DOI all count. A DOI that only slipped into the next entry, or a work
    that the list shows twice, counts once.
    """
    kept: list[dict[str, Any]] = []
    for r in parsed_refs:
        if not r["doi"]:
            continue
        works = _entries_of_the_doi(r, parsed_refs)
        same_doi = [k["works"][0] for k in kept if k["doi"].lower() == r["doi"].lower()]
        if not any(k is works[0] or _same_work(k, works[0]) for k in same_doi):
            kept.append({**r, "works": works})
    return kept


def _field(item: dict[str, Any], name: str) -> str:
    value = item.get(name) or []
    value = value[0] if isinstance(value, list) and value else value or ""
    return re.sub(r"<[^>]+>", " ", str(value))


def _content_words(text: str) -> list[str]:
    return list(dict.fromkeys(_tokenize_content(_plain(text))))


def _share_found_in(words: list[str], squashed: str) -> float:
    """Words can be broken by the PDF conversion (`lan guage`), so spaces don't count."""
    return sum(w in squashed for w in words) / len(words) if words else 0.0


_UMLAUTS = str.maketrans({"\u00e4": "ae", "\u00f6": "oe", "\u00fc": "ue", "\u00f8": "oe", "\u00e5": "aa"})


def _is_named_in(family: str, people: str) -> bool:
    """A family name as whole words. Of a double name, one part is enough (`Garc\u00eda P\u00e9rez`).

    `M\u00fcller` can be written `Muller` or `Mueller`, `O'Neil` with either apostrophe, and the PDF
    conversion can leave a hyphen in a name (`Fos- ter`).
    """
    people = re.sub(r"(?<=\w)-\s+(?=[a-z])", "", people)
    for spelling in (str, lambda x: unicodedata.normalize("NFC", x).lower().translate(_UMLAUTS)):
        words = re.split(r"[^\w'\u2018\u2019]+", spelling(family))
        parts = [x for x in (_squash(_plain(x)) for x in words) if x]
        where = re.sub(r"['\u2018\u2019]", "", _plain(spelling(people)))
        for name in [r"\W*".join(parts), *(x for x in parts if len(x) >= 4)]:
            if name and re.search(rf"(?<!\w){name}(?!\w)", where):
                return True
    return False


#: `In: Brenner DC, editor. Handbook of ...` or `In R. H. Hoxley (Ed.), ...`
_IN_A_BOOK_RE = re.compile(r"(?<=[.,?!\"'\u201d\u2019])\s+[Ii]n:?\s+(?=[A-Z])")

#: A title in quotation marks, as in Chicago and Harvard style.
_QUOTED_RE = re.compile(
    r"[\"\u201c\u201e\u00ab](.{10,300}?)[\"\u201d\u201c\u00bb]"
    r"|(?<!\w)[\u2018'](.{10,300}?)[\u2019'](?=\s*[.,;:)]|\s*$|\s+[A-Z(])"
)


def _cited_title(reference_text: str) -> str:
    """The title in a reference: in quotation marks, or after the year `(2019, May 4)`. Else empty.

    A phrase in quotation marks can be a part of the title. Around a whole title, there is
    punctuation: `2019. \u201cTitle.\u201d Journal` or `(2019), 'Title', Journal`.
    """
    quoted = _QUOTED_RE.search(reference_text)
    if quoted:
        title = quoted.group(1) or quoted.group(2)
        before, after = reference_text[: quoted.start()].rstrip(), reference_text[quoted.end() :]
        starts_well = before[-1:] in {"", *".,:;)]0123456789"}
        if starts_well and (title[-1] in ".,?!" or after[:1] in {"", *".,;:"}):
            return title
    date = _DATE_RE.search(reference_text)
    if not date:
        return ""
    rest = reference_text[date.end() :]
    if reference_text[: date.start()].rstrip().endswith(("(", "[")):
        rest = re.sub(r"^[^)\]]{0,40}[)\]]", "", rest)
    parts = re.split(r"\.\s+", rest.lstrip(" .,:;)"))
    title = next((x for x in parts if len(x.strip()) >= 10), "")
    return title if len(_tokenize_content(title)) >= 2 else ""


def _stands_alone(title: str, text: str, may_follow: str, starts_before: int) -> bool:
    """Does the reference contain exactly this title, with punctuation around it?

    It has to start before the given place: what follows is the journal or the book.
    """
    letters = [(d, i) for i, c in enumerate(text) for d in _squash(_plain(c))]
    squashed, wanted = "".join(d for d, _ in letters), _squash(_plain(title))
    at = squashed.find(wanted) if wanted else -1
    while at >= 0:
        before = text[: letters[at][1]].rstrip(" \"'\u201c\u201e\u2018\u00ab")
        after = text[letters[at + len(wanted) - 1][1] + 1 :].lstrip()
        if title.rstrip().endswith(("?", "!")):
            after = after.lstrip("?! ")
        ends_well = not after or after[0] in may_follow
        if letters[at][1] < starts_before and ends_well and not before[-1:].isalpha():
            return True
        at = squashed.find(wanted, at + 1)
    return False


def _is_the_cited_work(item: dict[str, Any], reference_text: str) -> bool:
    """Is a search result the work that a reference describes?

    Its first author must be named as an author of the reference. The titles must fit in both
    directions, since an invented title can contain all the words of a shorter real one. If the
    title is very short or the years are far apart (another edition), it has to be the same title.
    """
    title, subtitle = _field(item, "title"), _field(item, "subtitle")
    found = _content_words(title)
    people = [a for a in item.get("author") or item.get("editor") or [] if isinstance(a, dict)]
    family = str(people[0].get("family") or people[0].get("name") or "") if people else ""
    date_at = d.start() if (d := _DATE_RE.search(reference_text)) else 0
    m = _YEAR_RE.search(reference_text)
    book = _IN_A_BOOK_RE.search(reference_text)  # the book and its editors aren't the cited work
    own_part = book.start() if book else len(reference_text)
    people_end = min(date_at if date_at > 2 else 80, own_part)
    if not found or not _is_named_in(family, reference_text[:people_end]):
        return False
    parts = ((item.get("issued") or {}).get("date-parts") or [[None]])[0]
    year = parts[0] if parts and isinstance(parts[0], int) else 0
    years_apart = abs(year - int(m.group(1))) if year and m else 0
    years_known = bool(year and m)
    if len(found) < 3 and years_apart > 1:
        return False
    needed = 0.95 if len(found) < 3 or years_apart > 3 else 0.8
    if _share_found_in(found, _squash(_plain(reference_text))) < needed:
        return False
    # Crossref often leaves the subtitle out. Then the main title is enough if the year fits as well.
    main_is_enough = years_known and years_apart <= 1 and not subtitle.strip()
    cited = _cited_title(reference_text)
    wanted = [cited] if cited else []
    main = re.split(r"[:?!\u2013\u2014]\s", cited)[0]
    if main_is_enough and len(_tokenize_content(main)) >= 3:
        wanted.append(main)
    known = _squash(_plain(f"{title} {subtitle}"))
    if any(_share_found_in(_content_words(x), known) >= needed for x in wanted):
        return True
    ends = ".)([" + (":?!\u2013\u2014-" if main_is_enough else "")
    ends += ",;" if years_known and years_apart <= 3 else ""
    at = reference_text.find(cited) if cited else -1
    before = min(own_part, at + len(cited)) if at >= 0 else own_part
    whole = f"{title} {subtitle}" if subtitle.strip() else title
    return any(_stands_alone(x, reference_text, ends, before) for x in (whole, title))


_YEAR_IN_BRACKETS_RE = re.compile(r"\((?:19|20)\d{2}[a-z]?(?:,[^()]{0,25})?\)")
#: A meta-analysis marks its studies with an asterisk: `Routledge. *Next, A. (2010).`
_NEXT_AUTHOR_RE = re.compile(
    r"[.)\]\d]\s*[*_]*(?=(?:(?:de|den|der|van|von|du|di|la|le|da|dos)\s+){0,3}"
    r"[A-Z][\w'\u2019-]+(?:\s[A-Z][\w'\u2019-]+)?,\s+[A-Z]\.)"
)


def _own_reference(reference_text: str, doi: str) -> str:
    """The reference that a DOI follows.

    The PDF conversion can join two entries: `... Erlbaum. Next, A. (2010). Title. doi:10.1/x`.
    """
    at = reference_text.lower().find(doi.lower())
    years = list(_YEAR_IN_BRACKETS_RE.finditer(reference_text[: max(at, 0)]))
    if len(years) < 2:
        return reference_text
    start = _NEXT_AUTHOR_RE.search(reference_text, years[-2].end(), years[-1].start())
    return reference_text[start.end() :] if start else reference_text


def _cited_work_exists(
    doi: str, reference_text: str, cache: dict[str, Any], *, contact: str = "qmar@example.com"
) -> bool | None:
    """Does Crossref know the work that a reference with an unknown DOI describes?

    Published articles misprint DOIs now and then. The reference isn't invented if a work with this
    title and first author exists. Returns None if the search gave no answer.
    """
    text = _without_links(_own_reference(reference_text, doi))
    date_at = d.start() if (d := _DATE_RE.search(text)) else 0
    text = text[: min(max(400, date_at + 300), 1200)]  # a long list of authors can precede the title
    # The answer is about this reference, not about its DOI: another paper can misuse the same one.
    key = f"search:{doi.lower()}:{hashlib.sha256(text.encode()).hexdigest()[:16]}"
    if key in cache:
        return bool(cache[key])
    if len(_tokenize_content(text)) < (3 if d else 5):
        return None  # only a fragment of a reference
    try:
        fields = "DOI,title,subtitle,author,editor,issued,container-title"
        params = {"query.bibliographic": text, "rows": 5, "select": fields}
        headers = {"User-Agent": f"QMAR/{__version__} (mailto:{contact})"}
        for pause in (2.0, 6.0, None):  # Crossref allows searches less often than single DOIs
            resp = httpx.get(
                "https://api.crossref.org/works", params=params, timeout=20.0, headers=headers
            )
            if pause is None or not (resp.status_code == 429 or resp.status_code >= 500):
                break
            time.sleep(pause)
        if resp.status_code != 200:
            return None
        items = ((resp.json() or {}).get("message") or {}).get("items") or []
        cache[key] = any(_is_the_cited_work(i, text) for i in items if isinstance(i, dict))
        return cache[key]
    except Exception:  # noqa: BLE001
        return None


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
    invalid_dois: list[str] = []  # neither the DOI nor the work is known
    misprinted_dois: list[str] = []  # the work exists, only its DOI is wrong
    unsearched_dois: list[str] = []  # the DOI is unknown, and the search gave no answer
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
        doi_refs = _references_with_dois(parsed_refs)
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
            works = ref["works"]
            label = _label(works[0], ref["doi"])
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
            beside = references_raw[max(0, ref["index"] - 2) : ref["index"] + 1]
            if ver.get("exists") is False:
                known = [
                    _cited_work_exists(ref["doi"], w["raw"], cache, contact=contact) for w in works
                ]
                if False in known:
                    invalid_dois.append(_label(works[known.index(False)], ref["doi"]))
                else:
                    (unsearched_dois if None in known else misprinted_dois).append(label)
                continue
            if ver.get("retracted") is True:
                # Only penalize if paper doesn't explicitly discuss it as retracted
                if "retract" not in body_text.lower():
                    retracted_dois.append(label)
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
        if unsearched_dois:
            _not_checked(
                "UNKNOWN_DOI_NOT_SEARCHED",
                f"{len(unsearched_dois)} DOI(s) don't exist, and the works couldn't be searched by "
                f"title, because the service gave no answer or the reference can't be read "
                f"({' | '.join(unsearched_dois[:3])}).",
            )

    if (
        n_doi_checked >= 4
        and len(invalid_dois) >= 2
        and len(invalid_dois) / n_doi_checked >= hallucination_fail_threshold
    ):
        findings.append(
            ForensicFinding(
                code="HALLUCINATED_NONRESOLVING_DOIS",
                module="citation_entailment",
                severity="HARD_FAIL",
                message=(
                    f"{len(invalid_dois)} of {n_doi_checked} sampled DOIs don't exist, and Crossref "
                    "knows no work with the title and first author of these references."
                ),
                evidence=" | ".join(invalid_dois[:4]),
                capped_dimension="citation_entailment_and_literature_focus",
                dimension_cap=2.5,
            )
        )
    elif invalid_dois or unsearched_dois:
        findings.append(
            ForensicFinding(
                code="UNVERIFIED_DOI_REFERENCE",
                module="citation_entailment",
                severity="MAJOR_WARNING",
                message=(
                    f"{len(invalid_dois) + len(unsearched_dois)} reference DOI(s) don't exist. "
                    f"Searched by title without success: {len(invalid_dois)}; could not be "
                    f"searched: {len(unsearched_dois)}."
                ),
                evidence=" | ".join([*invalid_dois, *unsearched_dois][:3]),
                capped_dimension="citation_entailment_and_literature_focus",
                dimension_cap=5.5,
            )
        )

    if misprinted_dois:
        findings.append(
            ForensicFinding(
                code="MISPRINTED_DOI",
                module="citation_entailment",
                severity="MAJOR_WARNING",
                message=(
                    f"{len(misprinted_dois)} reference DOI(s) don't exist, but the works do. "
                    "The DOIs are probably misprinted."
                ),
                evidence=" | ".join(misprinted_dois[:3]),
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
    everywhere = _plain(
        _outside_reference_list(
            markdown_text or "", ref_hdr.start() if ref_hdr else None, references_raw
        )
    )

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
            # Tables, footnotes, appendices and names with accents need a wider search.
            if surname and yr and not _is_named(ref["raw"], yr, everywhere):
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

    # A meta-analysis lists its included studies in the references, cited or not, and often names
    # many of them in one bracket. Neither is a sign of padding there.
    is_meta_analysis = len(re.findall(r"meta-?\s?analy", body_text, re.IGNORECASE)) >= 10

    if n_refs >= 10 and uncited_rate > 0.22 and not is_meta_analysis:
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
    if bulk_clusters >= 4 and not is_meta_analysis:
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
        "n_invalid_dois": len(invalid_dois) + len(unsearched_dois),
        "n_misprinted_dois": len(misprinted_dois),
        "n_title_mismatches": len(title_mismatches),
        "n_retracted_dois": len(retracted_dois),
        "n_peripheral_refs": len(peripheral_refs),
        "peripheral_padding_rate": round(peripheral_rate, 4),
        "n_uncited_refs": len(uncited_refs),
        "n_missing_intext_citations": len(missing_intext),
        "n_bulk_citation_clusters": bulk_clusters,
    }
    return findings, metrics
