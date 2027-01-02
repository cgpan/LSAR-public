"""A check that could not run must never be reported as a pass.

Before these tests existed, a fresh install read 1 of 53 references in a paper, looked nothing up and
still printed `status=CLEAN`. Everything here runs offline: network calls are replaced by fakes.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

import qmar.forensics as forensics_pkg
import qmar.forensics.citation_entailment as citations
from qmar.cli import main as qmar_cli_main
from qmar.forensics import defingerprint_markdown, run_forensic_pregate
from qmar.forensics.citation_entailment import audit_citation_entailment
from qmar.forensics.stat_consistency import audit_statistical_consistency
from qmar.models import BlockingDefect, ForensicFinding, ForensicReport, RefereeDraw
from qmar.panel import JudgePanelClient
from qmar.rubrics import get_track_dimensions
from qmar.veto import evaluate_editorial_veto

ROOT = Path(__file__).resolve().parents[1]

AUTHORS = ["Abbott", "Brandt", "Castel", "Dorsey", "Ellery", "Foster", "Gibson", "Harlow"]
TOPICS = [
    "Reading fluency growth during primary school",
    "Attrition patterns in longitudinal classroom panels",
    "Sibling influence on mathematics course choices",
    "Teacher feedback and adolescent writing motivation",
    "Bilingual vocabulary development across kindergarten",
    "Homework routines and parental involvement",
    "Peer networks shaping science identity",
    "Classroom noise and sustained attention",
]
REFS = [
    f"{name}, J. T. ({2010 + i}). {topic}. Journal of Examples, {i + 1}(2), 10-2{i}. "
    f"https://doi.org/10.1234/example.{1000 + i}"
    for i, (name, topic) in enumerate(zip(AUTHORS, TOPICS, strict=True))
]
BODY = (
    "# A Study of Reading\n\n## Abstract\nWe study reading growth in 240 pupils.\n\n"
    "## Introduction\n"
    + " ".join(f"{n} ({2010 + i}) studied {t.lower()}." for i, (n, t) in enumerate(zip(AUTHORS, TOPICS, strict=True)))
    + "\n\n"
)


class FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}

    def json(self) -> dict[str, Any]:
        return self._payload


def _config(tmp_path: Path, *, lookup: bool = True) -> dict[str, Any]:
    return {
        "forensics": {
            "crossref_lookup_enabled": lookup,
            "citation_cache_path": str(tmp_path / "cache.json"),
        }
    }


def _manuscript(tmp_path: Path, refs: list[str], *, bullet: str = "") -> Path:
    path = tmp_path / "paper.md"
    path.write_text(
        BODY + "## References\n\n" + "\n\n".join(bullet + r for r in refs) + "\n", encoding="utf-8"
    )
    return path


def _crossref(titles: dict[str, str], works: list[tuple] | None = None):
    """Fake Crossref that knows exactly the DOIs in `titles`. A search finds `works`, which are
    title, first author and perhaps the year, or nothing. Without `works`, it doesn't answer."""

    def _get(url: str, **_: Any) -> FakeResponse:
        if url.endswith("/works"):
            items = [
                {
                    "title": [t],
                    "author": [{"family": a}],
                    "issued": {"date-parts": [[*(year or [None]), 5]]},
                }
                for t, a, *year in works or []
            ]
            return FakeResponse(503 if works is None else 200, {"message": {"items": items}})
        doi = url.split("/works/")[-1] if "/works/" in url else url.split("/handles/")[-1]
        if "/works/" in url and doi in titles:
            return FakeResponse(200, {"message": {"title": [titles[doi]]}})
        return FakeResponse(404)

    return _get


REGISTERED = {f"10.1234/example.{1000 + i}": topic for i, topic in enumerate(TOPICS)}


# --- status -----------------------------------------------------------------------------------


def test_clean_requires_that_references_were_looked_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(httpx, "get", _crossref(REGISTERED))
    report, _ = run_forensic_pregate(_manuscript(tmp_path, REFS), config=_config(tmp_path))
    metrics = report.metrics["citation_entailment"]
    assert report.status == "CLEAN", report.findings
    assert (metrics["n_references"], metrics["n_doi_checked"], metrics["n_titles_compared"]) == (8, 8, 8)
    assert "8 references read, 8 DOIs looked up" in report.coverage_line()


def test_no_connection_is_incomplete_not_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def _down(url: str, **_: Any) -> FakeResponse:
        calls.append(url)
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "get", _down)
    report, _ = run_forensic_pregate(_manuscript(tmp_path, REFS), config=_config(tmp_path))
    assert report.status == "INCOMPLETE"
    assert report.not_checked_codes == ["DOI_LOOKUP_UNAVAILABLE"]
    assert report.to_dict()["not_checked_codes"] == ["DOI_LOOKUP_UNAVAILABLE"]
    assert len(calls) == 3, "stops asking once the service is clearly unreachable"


def test_rate_limit_is_unknown_and_never_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(httpx, "get", lambda url, **_: FakeResponse(429))
    monkeypatch.setattr(citations.time, "sleep", lambda _s: None)
    cache: dict[str, Any] = {}
    assert citations._verify_doi_crossref("10.1234/example.1000", cache)["exists"] is None
    assert cache == {}


def test_doi_unknown_to_crossref_is_not_called_missing_when_doi_org_is_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _get(url: str, **_: Any) -> FakeResponse:
        if "/works/" in url:
            return FakeResponse(404)
        raise httpx.ConnectError("doi.org offline")

    monkeypatch.setattr(httpx, "get", _get)
    cache: dict[str, Any] = {}
    assert citations._verify_doi_crossref("10.5281/zenodo.123456", cache)["exists"] is None
    assert cache == {}


def test_lookup_switched_off_is_incomplete(tmp_path: Path) -> None:
    report, _ = run_forensic_pregate(
        _manuscript(tmp_path, REFS), config=_config(tmp_path, lookup=False)
    )
    assert report.status == "INCOMPLETE"
    assert report.not_checked_codes == ["DOI_LOOKUP_SWITCHED_OFF"]


def test_missing_reference_list_and_missing_dois_are_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(httpx, "get", _crossref(REGISTERED))
    no_list = tmp_path / "no_list.md"
    no_list.write_text(BODY, encoding="utf-8")
    report, _ = run_forensic_pregate(no_list, config=_config(tmp_path))
    assert (report.status, report.not_checked_codes) == ("INCOMPLETE", ["REFERENCES_NOT_READ"])

    without_doi = [r.split(" https://")[0] for r in REFS]
    report, _ = run_forensic_pregate(_manuscript(tmp_path, without_doi), config=_config(tmp_path))
    assert (report.status, report.not_checked_codes) == ("INCOMPLETE", ["NO_DOI_TO_LOOK_UP"])


def test_one_block_holding_every_reference_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "get", _crossref(REGISTERED))
    findings, _ = audit_citation_entailment(BODY, [" ".join(REFS)], crossref_enabled=True)
    assert "REFERENCES_NOT_READ" in {f.code for f in findings if f.severity == "NOT_CHECKED"}


def test_unreadable_pdf_is_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "scan.pdf"
    pdf.write_bytes(b"%PDF-1.4 placeholder")
    monkeypatch.setattr(
        forensics_pkg, "defingerprint_pdf", lambda _p: defingerprint_markdown("", page_count=9)
    )
    report, _ = run_forensic_pregate(pdf, config=_config(tmp_path))
    assert report.status == "INCOMPLETE"
    assert "MANUSCRIPT_TEXT_NOT_READ" in report.not_checked_codes


def test_real_problem_outranks_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "get", _crossref({}, []))  # no DOI and no work is known anywhere
    report, _ = run_forensic_pregate(_manuscript(tmp_path, REFS), config=_config(tmp_path))
    assert report.status == "HARD_FAIL"
    assert "HALLUCINATED_NONRESOLVING_DOIS" in report.hard_fail_codes


# --- DOIs that don't exist ----------------------------------------------------------------------

WORKS = list(zip(TOPICS, AUTHORS, strict=True))


def _audit_dois(
    monkeypatch: pytest.MonkeyPatch, known: int, works: list | None, refs: list[str] = REFS
):
    """Crossref knows the DOIs of the first `known` references; a search finds `works`."""
    monkeypatch.setattr(httpx, "get", _crossref(dict(list(REGISTERED.items())[:known]), works))
    monkeypatch.setattr("qmar.forensics.citation_entailment.time.sleep", lambda _s: None)
    findings, metrics = audit_citation_entailment(BODY, refs, crossref_enabled=True)
    return {f.code: f for f in findings}, metrics


def test_misprinted_dois_of_real_works_are_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two or more wrong DOIs used to reject a paper, even if every cited work exists."""
    found, metrics = _audit_dois(monkeypatch, 5, WORKS)
    assert "HALLUCINATED_NONRESOLVING_DOIS" not in found and "UNVERIFIED_DOI_REFERENCE" not in found
    assert found["MISPRINTED_DOI"].severity == "MAJOR_WARNING"
    assert found["MISPRINTED_DOI"].dimension_cap is None
    assert (metrics["n_misprinted_dois"], metrics["n_invalid_dois"]) == (3, 0)


def test_works_that_nobody_knows_still_reject(monkeypatch: pytest.MonkeyPatch) -> None:
    found, metrics = _audit_dois(monkeypatch, 5, WORKS[:5])
    assert found["HALLUCINATED_NONRESOLVING_DOIS"].severity == "HARD_FAIL"
    assert metrics["n_invalid_dois"] == 3


@pytest.mark.parametrize("change", ["author", "title"])
def test_a_similar_work_is_not_the_cited_one(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    works = [(t, "Nobody") if change == "author" else (f"Quite another {t[:9]} matter", a) for t, a in WORKS]
    found, _ = _audit_dois(monkeypatch, 5, works)
    assert "HALLUCINATED_NONRESOLVING_DOIS" in found


def test_one_unknown_reference_is_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """One of four is 25%, but a single reference can be a report with a misprinted DOI."""
    found, _ = _audit_dois(monkeypatch, 3, [], REFS[:4])
    assert "HALLUCINATED_NONRESOLVING_DOIS" not in found
    assert found["UNVERIFIED_DOI_REFERENCE"].dimension_cap == 5.5


def test_unanswered_search_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    found, metrics = _audit_dois(monkeypatch, 5, None)
    assert found["UNKNOWN_DOI_NOT_SEARCHED"].severity == "NOT_CHECKED"
    assert "UNVERIFIED_DOI_REFERENCE" in found and "HALLUCINATED_NONRESOLVING_DOIS" not in found
    assert metrics["n_invalid_dois"] == 3


@pytest.mark.parametrize(
    "extra",
    [
        f"(2017). {REFS[7]}",  # cut after the author
        "[1007](https://doi.org/10.1234/example.1007)",  # the rest of a link
        "1017. https://doi.org/10.1234/example.1007",
        "[1007](https://doi.org/10.1234/example.1007) Zorn, A., Quill, B., & Tolm, C. (2018). "
        "Classroom seating and the spread of whispering. Journal of Examples, 9(1), 1-9.",
    ],
)
def test_one_reference_in_two_entries_counts_once(
    monkeypatch: pytest.MonkeyPatch, extra: str
) -> None:
    _, metrics = _audit_dois(monkeypatch, 7, [], [*REFS, extra])
    assert (metrics["n_doi_checked"], metrics["n_invalid_dois"]) == (8, 1)


def test_different_references_with_the_same_doi_all_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invented lists like to repeat one DOI. Each reference that carries it is a problem."""
    first = "10.1234/example.1000"
    missing = [re.sub(r"10\.1234/\S+", "10.1000/xyz123", r) for r in REFS]
    found, metrics = _audit_dois(monkeypatch, 8, [], missing)
    assert found["HALLUCINATED_NONRESOLVING_DOIS"].severity == "HARD_FAIL"
    assert metrics["n_invalid_dois"] == 8
    real = [re.sub(r"10\.1234/\S+", first, r) for r in REFS]
    found, metrics = _audit_dois(monkeypatch, 8, [], real)
    assert found["DOI_BELONGS_TO_ANOTHER_WORK"].severity == "HARD_FAIL"
    assert metrics["n_doi_checked"] == 8


_CITED = "Li, X., & Young, P. (2019). {}. Journal of Examples, 4(2), 11-20. https://doi.org/10.1/x"


@pytest.mark.parametrize(
    ("title", "work", "same"),
    [
        ("Peer networks shaping science identity", ("Peer networks shaping science identity", "Li", 2019), True),
        # one year later in print, a word broken in the PDF text, accents, no subtitle in Crossref
        ("Peer net works shaping science identity", ("Peer networks shaping science identity", "Li", 2020), True),
        ("Peer networks and na\u00efve science", ("Peer networks and naive science", "L\u00ed", 2019), True),
        ("Peer networks shaping identity: A study of schools in rural areas", ("Peer networks shaping identity", "Li", 2019), True),
        # another edition only with the same title
        ("Peer networks shaping science identity", ("Peer networks shaping science identity", "Li", 2003), True),
        ("Peer networks shaping science identity", ("Peer networks shaping identity", "Li", 2003), False),
        # short titles need the same year
        ("Grading habits", ("Grading habits", "Li", 2019), True),
        ("Grading habits", ("Grading habits", "Li", 2012), False),
        ("Grading habits and homework", ("Grading habits", "Li", 2019), False),
        # an invented title that contains a shorter real one, or shares most words with it
        ("Peer networks shaping science identity in rural boarding schools", ("Peer networks shaping science identity", "Li", 2019), False),
        ("Peer networks shaping music identity", ("Peer review networks shaping climate science identity", "Li", 2019), False),
        # the author must be named, not only be part of another name or stand in the title
        ("Peer networks and reliability in science", ("Peer networks and reliability in science", "You", 2019), False),
        ("Peer networks and reliability in science", ("Peer networks and reliability in science", "Peer", 2019), False),
        ("Peer networks shaping science identity", ("Peer networks shaping science identity", "", 2019), False),
        # the main title alone is enough only in the same year
        ("Peer networks shaping identity: A study of schools in rural areas", ("Peer networks shaping identity", "Li", 2004), False),
    ],
)  # fmt: skip
def test_which_work_counts_as_the_cited_one(title: str, work: tuple, same: bool) -> None:
    name, author, year = work
    item = {"title": [name], "author": [{"family": author}], "issued": {"date-parts": [[year]]}}
    text = citations._without_links(_CITED.format(title))
    assert citations._is_the_cited_work(item, text) is same


def test_a_reference_with_its_year_at_the_end_needs_the_whole_title() -> None:
    text = "X. Li and P. Young, Peer networks shaping science identity, in Proc. Examples, 2019, pp. 1-9."
    real = _work("Peer networks shaping science identity", "Li", 2019)
    other = _work("Peer identity: Networks shaping science", "Li", 2019)
    assert citations._is_the_cited_work(real, text)
    assert not citations._is_the_cited_work(other, text)


def _work(title: str, author: str, year: int, **more: Any) -> dict[str, Any]:
    return {
        "title": [title],
        "author": [{"family": author}],
        "issued": {"date-parts": [[year]]},
        **more,
    }


@pytest.mark.parametrize(
    "reference",
    [
        "Li, X. (2019, September 12). Peer networks shaping identity. Journal of Examples, 4(2), 1-9.",
        "Li, Xu. 2019. \u201cPeer networks shaping identity.\u201d Journal of Examples 4 (2): 1-9.",
        'Li, Xu. 2019. "Peer networks shaping identity." Journal of Examples 4 (2): 1-9.',
        "Li, X. (2019), \u2018Peer networks shaping identity\u2019, Journal of Examples, 4(2), pp. 1-9.",
        "X. Li, \u201cPeer networks shaping identity,\u201d J. Examples, vol. 4, no. 2, pp. 1-9, 2019.",
        "Li X, Chen Y. Peer networks shaping identity. J Examples. 2019;4(2):1-9.",
        "Li, X. (in press). Peer networks shaping identity. Journal of Examples.",
    ],
)
def test_the_cited_work_is_found_in_every_style(reference: str) -> None:
    real = _work("Peer networks shaping identity", "Li", 2019)
    assert citations._is_the_cited_work(real, reference)
    longer = reference.replace("shaping identity", "shaping identity with adaptive feedback")
    assert not citations._is_the_cited_work(real, longer)


@pytest.mark.parametrize(
    "start",
    [
        "Li, X. (2019). {}. Journal of Examples, 4(2), 1-9.",
        "Li, X. (2019, September 12). {}. Journal of Examples, 4(2), 1-9.",
        "Li, Xu. 2019. \u201c{}.\u201d Journal of Examples 4 (2): 1-9.",
        'Li, Xu. 2019. "{}." Journal of Examples 4 (2): 1-9.',
        "Li, X. (2019), \u2018{}\u2019, Journal of Examples, 4(2), pp. 1-9.",
    ],
)
def test_a_title_may_differ_a_little(start: str) -> None:
    text = start.format("Initial side effects of the pandemic on prejudice: Evidence from searches")
    title = "Initial Effects of the Pandemic on Prejudice: Evidence from Searches"
    assert citations._is_the_cited_work(_work(title, "Li", 2019), text)
    other = start.format("Initial side effects of remote teaching on prejudice: Evidence from schools")
    assert not citations._is_the_cited_work(_work(title, "Li", 2019), other)


def test_a_real_title_inside_an_invented_one_is_not_enough() -> None:
    real = _work("Peer networks shaping identity", "Li", 2019)
    for title in (
        "How strong are peer networks shaping identity",
        "Peer networks shaping identity with adaptive feedback",
    ):
        text = f"Li X, Chen Y. {title}. J Examples. 2019;4(2):1-9."
        assert not citations._is_the_cited_work(real, text), title


@pytest.mark.parametrize(
    ("text", "title", "author", "year"),
    [
        # an invented chapter in a real book
        ("Smith J. Lunar phases and spelling accuracy. In: Brenner DC, Calder RC, editors. Handbook of classroom psychology. New York: Example Press; 1996. p. 10-30.", "Handbook of Classroom Psychology", "Brenner", 1996),
        ("Hoxley, R. H. (2012). Lunar phases and model fit. In R. H. Hoxley (Ed.), Handbook of latent path modeling (pp. 3-16). Example Press.", "Handbook of latent path modeling", "Hoxley", 2012),
        ("Smith J. Learning to read and write. In: Brenner DC, editor. Handbook of classroom psychology. New York: Example Press; 1996. p. 10-30.", "Learning to read and write", "Brenner", 1996),
        # a journal that is named like a book of the same author
        ("Karlow, D. (2001). Lunar phases and latent growth in spelling. Latent Path Modeling, 22(3), 300-315.", "Latent Path Modeling", "Karlow", 2000),
        # a short real title at the start of an invented one
        ("Wang, L. (2021). Student engagement in online learning, dropout, and persistence: A Bayesian analysis of 42 courses. Journal of Platforms, 14(2), 101-129.", "Student engagement in online learning", "Wang", 2004),
        ("Wang, L. (in press). Student engagement in online learning: A Bayesian survival analysis of 42 courses. Journal of Platforms.", "Student engagement in online learning", "Wang", 2004),
        # a phrase in quotation marks is not the title
        ("Wang, L. (2021). \u201cLearning to read\u201d in online platforms: A Bayesian survival analysis of 42 courses. Journal of Platforms, 14(2), 101-129.", "Learning to read online", "Wang", 2019),
        ("Wang, L. (2021). A Bayesian survival analysis of \u201clearning to read and write.\u201d Journal of Platforms, 14(2), 101-129.", "Learning to read and write", "Wang", 2021),
        ("Wang, L. (2021). \u201cLearning to read and write\u201d in online platforms: A survival analysis of 42 courses. Journal of Platforms, 14(2), 101-129.", "Learning to read and write", "Wang", 2021),
    ],
)  # fmt: skip
def test_parts_of_a_reference_are_not_the_cited_work(
    text: str, title: str, author: str, year: int
) -> None:
    assert not citations._is_the_cited_work(_work(title, author, year), text)


def test_a_chapter_and_a_title_with_a_comma_are_found() -> None:
    chapter = (
        "Smith J. Lunar phases and spelling accuracy. In: Brenner DC, Calder RC, editors. "
        "Handbook of classroom psychology. New York: Example Press; 1996. p. 10-30."
    )
    assert citations._is_the_cited_work(
        _work("Lunar phases and spelling accuracy", "Smith", 1996), chapter
    )
    comma = "Li, X. (2019) Peer networks shaping identity, Journal of Examples, 4(2), pp. 1-9."
    assert citations._is_the_cited_work(_work("Peer networks shaping identity", "Li", 2018), comma)
    phrase = "Li, X. (2019). \u201cI can\u2019t do it\u201d: Peer networks shaping identity. Examples, 4, 1-9."
    real = _work("\u201cI can't do it\u201d: Peer networks shaping identity", "Li", 2019)
    assert citations._is_the_cited_work(real, phrase)


def test_another_subtitle_is_another_work() -> None:
    text = (
        "Li, X. (2019). Peer networks shaping identity: A survival analysis of 42 courses. "
        "Journal of Examples, 4(2), 11-20."
    )
    title = "Peer networks shaping identity"
    for year, other, own in (
        (2019, "A review of the literature", "A survival analysis of 42 courses"),
        (2004, "A review of the literature", "A survival analysis of 42 courses"),
    ):
        assert not citations._is_the_cited_work(_work(title, "Li", year, subtitle=[other]), text)
        assert citations._is_the_cited_work(_work(title, "Li", year, subtitle=[own]), text)


@pytest.mark.parametrize(
    ("cited", "registered", "same"),
    [
        ("Garc\u00eda-P\u00e9rez", "Garc\u00eda P\u00e9rez", True),
        ("Garcia Perez", "Garc\u00eda-P\u00e9rez", True),
        ("Garc\u00eda", "Garc\u00eda P\u00e9rez", True),
        ("Mueller", "M\u00fcller", True),
        ("M\u00fcller", "Mueller", True),
        ("Muller", "M\u00fcller", True),
        ("O\u2019Neil", "O'Neil", True),
        ("O'Neil", "O\u2019Neil", True),
        ("Fos- ter", "Foster", True),
        ("von Foster", "Foster", True),
        ("Garcia", "Garc\u00eda-Li", True),
        ("Neil", "O'Neil", False),
        ("Foster", "Fos", False),
        ("Lopez", "Garc\u00eda P\u00e9rez", False),
    ],
)
def test_names_are_compared_in_any_spelling(cited: str, registered: str, same: bool) -> None:
    text = f"{cited}, X. (2019). Peer networks shaping identity. Journal of Examples, 4(2), 11-20."
    work = _work("Peer networks shaping identity", registered, 2019)
    assert citations._is_the_cited_work(work, text) is same


def test_a_long_list_of_authors_does_not_hide_the_title(monkeypatch: pytest.MonkeyPatch) -> None:
    others = ", ".join(f"Coauthorname{chr(65 + i)}, B. C." for i in range(24))
    text = f"Li, X., {others}, & Young, P. (2019). Peer networks shaping identity. Examples, 4, 1-9."
    assert text.index("2019") > 400
    works = [("Peer networks shaping identity", "Li", 2019)]
    monkeypatch.setattr(httpx, "get", _crossref({}, works))
    assert citations._cited_work_exists("10.1/x", text, {}) is True


def test_the_reference_that_the_doi_follows_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """The PDF conversion can join two entries. Only the last one before the DOI has to exist."""
    works = [("Peer networks shaping identity", "Li", 2019)]
    monkeypatch.setattr(httpx, "get", _crossref({}, works))
    real = "Li, X. (2019). Peer networks shaping identity. Examples, 4, 1-9."
    invented = "Quill, Q. (2021). Lunar phases and spelling accuracy. Nothing, 3, 1-9."
    for entry, found in ((f"{invented} {real}", True), (f"{real} {invented}", False)):
        joined = f"{entry} https://doi.org/10.1234/abcd"
        assert citations._cited_work_exists("10.1234/abcd", joined, {}) is found
    first = "Karne, T., & Olsen, A. (2014). Reading slower: Notes on attention. Example University."
    for second in (
        "Li, X., & Chen, Y. (2019). Peer networks shaping identity. Examples, 4, 1-9.",
        "van der Li, X. (2019, May 4). Peer networks shaping identity. Examples, 4, 1-9.",
        "*Li, X. (2019). Peer networks shaping identity. Examples, 4, 1-9.",
    ):
        joined = f"{first} {second} https://doi.org/10.1234/abcd"
        own = citations._own_reference(joined, "10.1234/abcd")
        second = second.lstrip("*")
        assert own.startswith(second)
        assert citations._is_the_cited_work(_work("Peer networks shaping identity", "Li", 2019), own)
        assert not citations._is_the_cited_work(_work("Reading slower", "Karne", 2014), own)
    for single in (
        f"{first} https://doi.org/10.1234/abcd",
        "Karne, T. (2014). Reading slower (2018). Journal (2019), 3, 1-9. doi:10.1234/abcd",
        "https://doi.org/10.1234/abcd " + first,
    ):
        assert citations._own_reference(single, "10.1234/abcd") == single


def test_references_without_a_year_are_searched_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """`n.d.` or `in press` must not protect an invented reference."""
    short = [
        f"{n}, J. ({d}). {t}. https://doi.org/10.5555/short.{i}"
        for i, (n, t, d) in enumerate(
            (("Quill", "Grading habits", "n.d."), ("Rusk", "Seating charts", "in press"), ("Tolm", "Spelling bees", "n. d."))
        )
    ]  # fmt: skip
    without_doi = [r.split(" https")[0] for r in REFS[:3]]
    refs = [x for pair in zip(without_doi, short, strict=True) for x in pair] + REFS[3:]
    found, metrics = _audit_dois(monkeypatch, 8, WORKS, refs)
    assert found["HALLUCINATED_NONRESOLVING_DOIS"].severity == "HARD_FAIL"
    assert metrics["n_invalid_dois"] == 3


def test_an_invented_entry_that_starts_with_its_doi_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its DOI could have slipped over from the entry before. So both works have to exist."""
    invented = [
        f"https://doi.org/10.5555/made.{i} {n}, Q. ({2018 + i}). {t}. Journal of Nothing, 3(1), 1-9."
        for i, (n, t) in enumerate(
            (
                ("Quill", "Lunar phases and spelling accuracy in rural schools"),
                ("Rusk", "Seating charts and the growth of algebra skills"),
                ("Tolm", "Recess rules and oral reading in island schools"),
            )
        )
    ]
    without_doi = [r.split(" https")[0] for r in REFS[:3]]
    refs = [x for pair in zip(without_doi, invented, strict=True) for x in pair] + REFS[3:]
    found, metrics = _audit_dois(monkeypatch, 8, WORKS, refs)
    assert found["HALLUCINATED_NONRESOLVING_DOIS"].severity == "HARD_FAIL"
    assert metrics["n_invalid_dois"] == 3 and "Quill (2018)" in found["HALLUCINATED_NONRESOLVING_DOIS"].evidence


def test_a_reference_without_a_journal_is_read_like_the_others() -> None:
    text = "Li, X. (2020). Initial side effects of the pan- demic on prejudice: Evidence from searches ."
    title = "Initial Effects of the Pandemic on Prejudice: Evidence from Searches"
    item = {"title": [title], "author": [{"family": "Li"}], "issued": {"date-parts": [[2020, 3]]}}
    assert citations._is_the_cited_work(item, text)


def test_short_invented_references_next_to_real_ones_are_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    short = [
        f"{n}, J. ({2018 + i}). {t}. Journal of Education, 3, 1-9. https://doi.org/10.5555/short.{i}"
        for i, (n, t) in enumerate(
            (("Quill", "Grading habits"), ("Rusk", "Seating charts"), ("Tolm", "Spelling bees"))
        )
    ]
    refs = [x for pair in zip(REFS[:3], short, strict=True) for x in pair] + REFS[3:5]
    found, metrics = _audit_dois(monkeypatch, 8, WORKS, refs)
    assert found["HALLUCINATED_NONRESOLVING_DOIS"].severity == "HARD_FAIL"
    assert metrics["n_invalid_dois"] == 3


def test_a_doi_on_its_own_line_belongs_to_the_reference_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refs = [*REFS[:6], *REFS[6].split("2016). "), REFS[7].split(" https")[0], REFS[7].split("10-27. ")[1]]
    refs[6:8] = [" ".join([refs[6] + "2016).", refs[7]])]
    found, metrics = _audit_dois(monkeypatch, 7, WORKS, refs)
    assert metrics["n_misprinted_dois"] == 1 and "UNVERIFIED_DOI_REFERENCE" not in found
    assert found["MISPRINTED_DOI"].evidence == "Harlow (2017) DOI:10.1234/example.1007"


def test_a_failed_search_says_nothing_and_answers_belong_to_one_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache: dict[str, Any] = {}

    def _down(*_: Any, **__: Any) -> FakeResponse:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "get", _down)
    assert citations._cited_work_exists("10.1/x", REFS[0], cache) is None and cache == {}
    monkeypatch.setattr(httpx, "get", _crossref({}, WORKS[:1]))
    assert citations._cited_work_exists("10.1/x", REFS[0], cache) is True
    # another paper puts the same wrong DOI on a work that nobody knows
    assert citations._cited_work_exists("10.1/x", REFS[1], cache) is False
    monkeypatch.setattr(httpx, "get", _down)
    assert citations._cited_work_exists("10.1/x", REFS[0], cache) is True
    assert citations._cited_work_exists("10.1/x", REFS[1], cache) is False


# --- reading references -----------------------------------------------------------------------


@pytest.mark.parametrize("bullet", ["", "- ", "* ", "\u2022 "])
def test_references_are_read_with_and_without_list_markers(bullet: str) -> None:
    md = BODY + "## References\n\n" + "\n\n".join(bullet + r for r in REFS)
    assert defingerprint_markdown(md).references_raw == REFS


def test_deep_heading_and_plain_heading_after_acknowledgments_keep_the_reference_list() -> None:
    deep = BODY + "##### **References**\n\n" + "\n\n".join(REFS)
    assert len(defingerprint_markdown(deep).references_raw) == 8
    plain = (
        BODY
        + "## Acknowledgments\nFunded by Grant 12345.\n\nReferences\n\n"
        + "\n\n".join(REFS)
    )
    blinded = defingerprint_markdown(plain)
    assert "Grant 12345" not in blinded.blinded_markdown
    assert len(blinded.references_raw) == 8


# --- title comparison -------------------------------------------------------------------------


def test_real_dois_attached_to_other_papers_are_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    unrelated = {doi: f"Superconducting magnet cooling design variant {i}" for i, doi in enumerate(REGISTERED)}
    monkeypatch.setattr(httpx, "get", _crossref(unrelated))
    findings, metrics = audit_citation_entailment(BODY, REFS, crossref_enabled=True)
    hit = [f for f in findings if f.code == "DOI_BELONGS_TO_ANOTHER_WORK"]
    assert hit and hit[0].severity == "HARD_FAIL"
    assert metrics["n_title_mismatches"] == 8


def test_one_mismatch_is_a_warning_that_lowers_no_score(monkeypatch: pytest.MonkeyPatch) -> None:
    titles = dict(REGISTERED)
    titles["10.1234/example.1003"] = "Superconducting magnet cooling design"
    monkeypatch.setattr(httpx, "get", _crossref(titles))
    findings, _ = audit_citation_entailment(BODY, REFS, crossref_enabled=True)
    hit = [f for f in findings if f.code == "DOI_BELONGS_TO_ANOTHER_WORK"]
    assert [f.severity for f in hit] == ["MAJOR_WARNING"]
    assert hit[0].dimension_cap is None


def test_title_comparison_tolerates_pdf_text_and_skips_fragments() -> None:
    matches = citations._registered_title_matches
    title = "Meta-Analysis with Robust Variance Estimation: Expanding the Range of Working Models"
    broken = "Pusto, J. (2022). Meta-analy- sis with robust vari- ance estimation: Expanding the range. Prev Sci."
    assert matches(title, broken) is True
    assert matches(title, "Lee, A. J. (1993). Generating random binary deviates having fixed margins.") is False
    # A stranded DOI says nothing by itself, and a title split off into the next entry still counts.
    assert matches(title, "[217701836](https://doi.org/10.1177/0016986217701836)") is None
    assert matches(title, "Pusto, J. and Tipton, E. (2022). Prevention Science volume pages.", broken) is True


# --- statistics in APA italics ----------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "We found t(238) = 1.02, p = .001, and F(1, 236) = 0.85, p = .002.",
        "We found _t_ (238) = 1.02, _p_ = .001, and _F_ (1, 236) = 0.85, _p_ = .002.",
        "We found *t*(238) = 1.02, *p* = .001, and **_F_** (1, 236) = 0.85, **_p_** = .002.",
        "We found _\u03c7_ [2] (4) = 1.02, _p_ = .001, and \u03c7\u00b2(6) = 0.85, _p_ = .002.",
    ],
)
def test_italic_statistics_are_recalculated_like_plain_ones(text: str) -> None:
    findings, metrics = audit_statistical_consistency(text)
    assert metrics["n_test_tuples_audited"] == 2
    assert [f.code for f in findings] == ["STAT_DECISION_INVERSION"]


def test_interval_with_a_lost_minus_sign_is_a_warning_and_wrong_ones_still_fail() -> None:
    lost, _ = audit_statistical_consistency("Overall _g_ = \u22120.05, 95% CI [0.32, 0.23].")
    assert [(f.code, f.severity) for f in lost] == [("CI_SIGN_UNCLEAR", "MAJOR_WARNING")]
    wrong, _ = audit_statistical_consistency(
        "Overall _g_ = 0.35, 95% CI [0.42, 0.68]. Later _g_ = 0.90, 95% CI [0.20, 0.40]."
    )
    assert [(f.code, f.severity) for f in wrong] == [("CI_EXCLUDES_POINT_ESTIMATE", "HARD_FAIL")]


INTRO = "## Introduction\n\n"  # what stands before it counts as the part with the abstract
IMPOSSIBLE = "Overall _g_ = 0.35, 95% CI [0.42, 0.68]."


def _interval_codes(text: str, abstract: str = "") -> list[tuple[str, str]]:
    findings, _ = audit_statistical_consistency(text, abstract=abstract)
    return [(f.code, f.severity) for f in findings if f.code.startswith("CI_")]


def test_one_impossible_interval_in_the_main_text_is_a_warning() -> None:
    # A published meta-analysis prints `OR = 1.00, 95% CI [0.00, 0.00]` for a side result.
    side = "The odds didn't differ (_OR_ = 1.00, 95% CI [0.00, 0.00])."
    warning = [("CI_SINGLE_MISMATCH", "MAJOR_WARNING")]
    assert _interval_codes(INTRO + side, "Overall, g = 0.35.") == warning
    # The same misprint twice is still one, also if it is printed in another way.
    for again in (side, "OR = 1.0, _SE_ = 0.2, 95% CI [0, 0]", "OR = 1.00; 95% CI [.00, .00]"):
        assert _interval_codes(f"{INTRO}{side}\n\nAgain: {again}") == warning
    assert _interval_codes(f"{INTRO}{side} {IMPOSSIBLE}") == [
        ("CI_EXCLUDES_POINT_ESTIMATE", "HARD_FAIL")
    ]


@pytest.mark.parametrize(
    "start",
    [
        "## Abstract\n\n",
        "**Abstract** ",
        # no heading above the abstract, and a first paragraph that isn't the abstract
        "Journal of Examples, Vol. 3\n\n" + "Copyright and licence. " * 20 + "\n\n",
    ],
)
@pytest.mark.parametrize("heading", [INTRO, "**1. Introduction**\n\n", "", "## Method\n\n"])
def test_an_impossible_interval_in_the_abstract_rejects(start: str, heading: str) -> None:
    """The main results stand there. The abstract is often read wrongly, so its place decides."""
    text = f"# A Title\n\n{start}{IMPOSSIBLE}\n\n{heading}" + "We study reading. " * 900
    assert _interval_codes(text, "Copyright and licence.") == [
        ("CI_EXCLUDES_POINT_ESTIMATE", "HARD_FAIL")
    ]
    later = f"# A Title\n\n{start}{heading}" + "We study reading. " * 900 + IMPOSSIBLE
    assert _interval_codes(later) == [("CI_SINGLE_MISMATCH", "MAJOR_WARNING")]
    # An interval that the abstract gives counts wherever the text repeats it.
    assert _interval_codes(later, "Overall, g = .35 (95% CI [.42, .68]).") == [
        ("CI_EXCLUDES_POINT_ESTIMATE", "HARD_FAIL")
    ]


@pytest.mark.parametrize(
    "start",
    [
        # a structured abstract with an introduction of its own
        "**Introduction**\n\nWe study reading.\n\n**Results**\n\n{}\n\n## Introduction\n\n",
        "**Introduction**\n\nWe study reading.\n\n**Results**\n\n{}\n\n",
        "**Introduction**\n\nWe study reading.\n\n**Main results**\n\n{}\n\n",
        "**1. Introduction**\n\nWe study.\n\n**3. Results**\n\n{}\n\n",
        # the same after long cover pages
        "Terms of use. " * 330 + "\n\n**Introduction**\n\nWe study reading.\n\n**Method**\n\n"
        + "We tested 240 pupils. " * 20 + "\n\n**Results**\n\n{}\n\n## Introduction\n\n",
        "Terms of use. " * 400 + "\n\n**Introduction**\n\nWe study reading.\n\n**Results**\n\n{}"
        "\n\n## Introduction\n\n",
        # a table of contents above the abstract
        "Introduction\n\nMethod\n\nReferences\n\n**Summary**\n\n{}\n\n## Introduction\n\n",
        # long cover pages
        "Terms of use. " * 400 + "\n\n{}\n\n## Introduction\n\n",
    ],
)
def test_the_abstract_is_found_in_unusual_front_matter(start: str) -> None:
    body = "We study reading. " * 900
    text = f"# A Title\n\n{start.format(IMPOSSIBLE)}{body}"
    assert _interval_codes(text) == [("CI_EXCLUDES_POINT_ESTIMATE", "HARD_FAIL")]
    later = f"# A Title\n\n{start.format('It works.')}{body}{IMPOSSIBLE}"
    assert _interval_codes(later) == [("CI_SINGLE_MISMATCH", "MAJOR_WARNING")]


@pytest.mark.parametrize(
    "text",
    [
        "r = 0.35," + "\n= 1 + 1," * 40,
        "r = 0.35," + "\n\n= 1 + 1, " * 40,
        "r = 0.35," + "\n" * 5000,
        "g = 0.35, " + "\n<\n" * 300,
    ],
)
def test_line_breaks_do_not_make_the_interval_check_hang(text: str) -> None:
    started = time.perf_counter()
    audit_statistical_consistency(INTRO + text + "\n\nThe end.")
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize(
    ("interval", "codes"), [("[0.47, 0.59]", []), ("[0.57, 0.69]", ["CI_SINGLE_MISMATCH"])]
)
def test_a_line_may_break_before_a_sign(interval: str, codes: list[str]) -> None:
    """Double-spaced manuscripts put blank lines between the lines, also inside `p < .001`."""
    text = f"The overall estimate was _g_ = 0.53, _p_\n\n\n< .001, 95% _CI_ {interval}, 95% _PI_"
    findings, metrics = audit_statistical_consistency(INTRO + text)
    assert metrics["n_confidence_intervals_audited"] == 1
    assert [f.code for f in findings] == codes


# --- statistics in LaTeX papers ---------------------------------------------------------------
# LaTeX takes decimal points and minus signs from an italic font, so PDF conversion turns `0.37`
# into `0 _._ 37`. The audit used to skip every statistic in such a paper and still say `CLEAN`.


@pytest.mark.parametrize(
    ("text", "n_tests", "n_intervals"),
    [
        ("_g_ = 0 _._ 37, _SE_ CR2 = 0 _._ 10, 95%\n\n\nCI [0 _._ 16, 0 _._ 58], _p_ = _._ 002.", 0, 1),
        ("_\u00b5_ \u02c6PEESE = 0 _._ 36,\n\n\n_SE_ CR2 = 0 _._ 11, 95% CI [0 _._ 13, 0 _._ 59].", 0, 1),
        ("_\u03b2_ [\u02c6] year = _\u2212_ 0 _._ 04, 95% CI [ _\u2212_ 0 _._ 09, 0 _._ 01].", 0, 1),
        ("_F_ (2 _,_ 97) = 7 _._ 49 _, p < ._ 001; _t_ (38) = 2 _._ 10 ( _p_ = _._ 042).", 2, 0),
    ],
)
def test_latex_statistics_are_recalculated(text: str, n_tests: int, n_intervals: int) -> None:
    findings, metrics = audit_statistical_consistency(text)
    assert findings == []
    assert metrics["n_test_tuples_audited"] == n_tests
    assert metrics["n_confidence_intervals_audited"] == n_intervals


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("_g_ = 0 _._ 97, _SE_ CR2 = 0 _._ 10, 95% CI [0 _._ 16, 0 _._ 58].", "CI_EXCLUDES_POINT_ESTIMATE"),
        ("_\u00b5_ \u02c6 = _\u2212_ 0 _._ 40 (95% CI [ _\u2212_ 0 _._ 20, 0 _._ 10]).", "CI_EXCLUDES_POINT_ESTIMATE"),
        ("_t_ (38) = 0 _._ 40, _p < ._ 001; _t_ (38) = 0 _._ 50, _p < ._ 001.", "STAT_DECISION_INVERSION"),
        ("_g_ = 0 _._ 37, _SE_ = 0 _._ 01, 95% CI [0 _._ 16, 0 _._ 58].", "CI_SE_WIDTH_INCONSISTENT"),
    ],
)
def test_errors_in_latex_statistics_are_caught(text: str, code: str) -> None:
    findings, _ = audit_statistical_consistency(text)
    assert [f.code for f in findings] == [code]


@pytest.mark.parametrize(
    "text",
    [
        "The effect was reliable, g = 0.42, z = 3.51, 95% CI [0.19, 0.65].",
        "The effect was reliable (z = 3.51, 95% CI [0.19, 0.65]).",
        "Bias was low (R = 1900 replications, 95% CI [0.01, 0.03]).",
        "Naive pooling gave g = 0.80, but ours was g = 0.37, 95% CI [0.16, 0.58].",
        "At d = 0.50 the bias was 0.02, 95% CI [0.01, 0.03].",
    ],
)
def test_a_number_that_is_not_the_estimate_never_fails_a_paper(text: str) -> None:
    assert audit_statistical_consistency(text)[0] == []


def test_statistics_that_cannot_be_recalculated_are_reported() -> None:
    text = " ".join(f"Predictor {i} mattered (b = 0.{i}1, p = .00{i})." for i in range(1, 8))
    findings, metrics = audit_statistical_consistency(text)
    assert [(f.code, f.severity) for f in findings] == [("STATISTICS_NOT_RECALCULATED", "NOT_CHECKED")]
    assert metrics["n_statistics_reported"] == 7
    table_notes = "Note. * p < .05. ** p < .01. *** p < .001. " * 3
    assert audit_statistical_consistency(table_notes)[0] == []


def test_abstract_and_body_are_compared_in_latex_papers() -> None:
    abstract = "The pooled effect was _g_ = 0 _._ 37."
    paper = f"## Abstract\n{abstract}\n\n## Results\nWe found _g_ = 0 _._ 37 overall.\n"
    assert audit_statistical_consistency(paper, abstract=abstract)[0] == []
    changed = paper.replace("0 _._ 37 overall", "0 _._ 73 overall")
    findings, _ = audit_statistical_consistency(changed, abstract=abstract)
    assert [f.code for f in findings] == ["ABSTRACT_BODY_ESTIMATE_MISMATCH"]


# --- gate, panel and report -------------------------------------------------------------------


def _draw(index: int, verdict: str, *, fatal: bool = False) -> RefereeDraw:
    dims = {d.id: 9.0 for d in get_track_dimensions("meta_analysis")}
    return RefereeDraw(
        draw_index=index,
        persona_id=f"referee_{index}",
        persona_label=f"Referee {index}",
        judge_provider="claude-cli",
        judge_model="claude-sonnet-5-6",
        categorical_verdict=verdict,
        raw_categorical_verdict=verdict,
        prose_verdict_override=False,
        summary="Ready.",
        strengths=["Clear."],
        weaknesses=["Minor."],
        blocking_defects=(
            [BlockingDefect("X", "FATAL", "Section 2", "a fatal flaw", "fix it")] if fatal else []
        ),
        dimension_scores=dims,
        dimension_justifications={},
        questions_for_authors=[],
        suggestions=[],
        overall_raw_mean=9.0,
    )


def _veto(status: str, draws: list[RefereeDraw], fraction: float = 2.0 / 3.0):
    dims = {d.id: 9.0 for d in get_track_dimensions("meta_analysis")}
    return evaluate_editorial_veto(
        track="meta_analysis",
        draws=draws,
        forensics=ForensicReport(status=status),  # type: ignore[arg-type]
        dim_medians=dims,
        min_accept_or_minor_fraction=fraction,
    )[0]


def test_an_unfinished_check_is_no_evidence_against_the_paper() -> None:
    draws = [_draw(1, "ACCEPT", fatal=True), _draw(2, "ACCEPT"), _draw(3, "ACCEPT")]
    assert _veto("INCOMPLETE", draws).cleared
    assert not _veto("MAJOR_WARNING", draws).cleared


def test_two_of_three_accepts_meets_the_shipped_threshold() -> None:
    shipped = yaml.safe_load((ROOT / "qmar_config.yaml").read_text(encoding="utf-8"))
    fraction = float(shipped["veto"]["min_accept_or_minor_fraction"])
    two = [_draw(1, "ACCEPT"), _draw(2, "MINOR_REVISION"), _draw(3, "MAJOR_REVISION")]
    one = [_draw(1, "ACCEPT"), _draw(2, "MAJOR_REVISION"), _draw(3, "MAJOR_REVISION")]
    assert _veto("CLEAN", two, fraction).cleared
    assert not _veto("CLEAN", one, fraction).cleared


def test_cross_family_judge_is_used_in_a_normal_three_draw_review() -> None:
    panel = JudgePanelClient({"claude_backend": "cli", "panel": {"secondary_provider": "deepseek"}})
    specs = panel.resolve_panel_specs(5, panel_mode="cross-family", n_initial=3)
    assert [s.provider for s in specs[:3]] == ["claude-cli", "claude-cli", "deepseek"]
    default = panel.resolve_panel_specs(5, n_initial=3)
    assert {s.provider for s in default} == {"claude-cli"}


def test_cli_prints_what_was_checked_and_valid_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(httpx, "get", _crossref(REGISTERED))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(_config(tmp_path)), encoding="utf-8")
    paper = str(_manuscript(tmp_path, REFS))
    assert qmar_cli_main(["forensics", paper, "--config", str(cfg)]) == 0
    assert "Checked: 8 references read, 8 DOIs looked up" in capsys.readouterr().out
    assert qmar_cli_main(["forensics", paper, "--config", str(cfg), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["forensics"]["status"] == "CLEAN"


def test_verify_gate_rejects_clean_with_unchecked_items(tmp_path: Path) -> None:
    report = {
        "schema_version": "qmar-gate-report/v2.0.0",
        "passed": True,
        "forensics": {"status": "CLEAN", "not_checked_codes": ["REFERENCES_NOT_READ"]},
        "veto": {"cleared": True},
        "mfrm": {"venue_calibrated": True, "clears_cutoff": True},
        "billing": {"calls": []},
    }
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert qmar_cli_main(["verify-gate", "--report", str(path)]) == 2
    report["forensics"]["status"] = "INCOMPLETE"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert qmar_cli_main(["verify-gate", "--report", str(path)]) == 0


def test_findings_of_unchecked_items_are_labelled() -> None:
    finding = ForensicFinding("REFERENCES_NOT_READ", "citation_entailment", "NOT_CHECKED", "why")
    assert ForensicReport(status="INCOMPLETE", findings=[finding]).not_checked_codes == [
        "REFERENCES_NOT_READ"
    ]
