"""Published articles that gate 1 rejected or warned about without a good reason.

An appendix may describe a procedure again, captions and the notes under tables may be worded alike,
and a subscript from a formula is no placeholder. A cited work must be found in any spelling and
place, and a meta-analysis lists works that it doesn't cite. Repetition in the main text, real
placeholders and lists of uncited works still count.
"""

import pytest

from qmar.forensics.artifact_scanner import audit_drafting_artifacts
from qmar.forensics.citation_entailment import audit_citation_entailment

_TOPICS = (
    "attendance", "feedback", "homework", "reading", "tutoring", "grouping", "testing", "writing",
    "planning", "coaching", "practice", "recall",
)  # fmt: skip


def _paragraph(topic: str) -> str:
    words = [f"{topic}{chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(60)]
    return " ".join(words) + "."


def _article(heading: str) -> str:
    """Four sections, then a fifth one that repeats most of them under `heading`."""
    parts = [
        f"## Section {name}\n\n" + "\n\n".join(_paragraph(t) for t in _TOPICS[3 * i : 3 * i + 3])
        for i, name in enumerate(("One", "Two", "Three", "Four"))
    ]
    return "\n\n".join([*parts, f"{heading}\n\n" + "\n\n".join(_paragraph(t) for t in _TOPICS[:9])])


def _codes(text: str) -> list[str]:
    return [f.code for f in audit_drafting_artifacts(text)[0]]


def test_repetition_in_the_main_text_still_rejects() -> None:
    assert _codes(_article("## Further Results")) == ["SEVERE_CROSS_SECTION_BOILERPLATE"]


@pytest.mark.parametrize(
    "heading",
    [
        "## Appendix",
        "**8 Appendices**",
        "## APPENDICES",
        "## A. APPENDIX: MACHINE LEARNING MODEL",
        "## 7. Appendix A: Protocol",
        "## Online Appendix B",
        "**Supplemental Appendix**",
        "## Supplementary Material",
        "**A Supplementary Information I**",
        "## **8 Appendices**",
        "## **References**",
        "## Supplement S1",
        "## Supplementary Materials: Code",
    ],
)
def test_an_appendix_may_repeat_the_main_text(heading: str) -> None:
    assert _codes(_article(heading)) == []


@pytest.mark.parametrize(
    "heading",
    [
        "## Supplemental Instruction and Course Grades",
        "## Supplemental Pay",
        "## Supplementary Analyses",
        "## Appended Courses",
    ],
)
def test_a_main_section_with_a_similar_name_still_counts(heading: str) -> None:
    assert _codes(_article(heading)) == ["SEVERE_CROSS_SECTION_BOILERPLATE"]


@pytest.mark.parametrize(
    "heading", ["Supplemental Material", "Online Appendix", "Appendix", "A. Online Appendix"]
)
@pytest.mark.parametrize("main", ["## Introduction", "## **1. Introduction**", "## Background"])
def test_an_early_note_on_supplements_does_not_hide_the_main_text(heading: str, main: str) -> None:
    note = f"## {heading}\n\nThe supplement is available online.\n\n"
    article = _article("## Further Results")
    assert _codes(f"{note}{main}\n\nWe study this.\n\n{article}") == [
        "SEVERE_CROSS_SECTION_BOILERPLATE"
    ]
    first, rest = article.split("## Section Four")
    late = f"{first}{note}## Discussion\n\nWe found this.\n\n## Section Four{rest}"
    assert _codes(late) == ["SEVERE_CROSS_SECTION_BOILERPLATE"]


@pytest.mark.parametrize(
    "last",
    [
        "## 4 Conclusion and Future Work",
        "## Summary and Conclusions",
        "**5. Concluding Remarks**",
        "## Results and Discussion",
        "## Limitations",
        "## General Discussion",
        "## What We Learned",
    ],
)
@pytest.mark.parametrize("heading", ["## Appendix A: Pilot Study", "## Online Appendix A"])
def test_an_appendix_with_its_own_sections_follows_any_last_section(last: str, heading: str) -> None:
    main, repeats = _article("## Further Results").split("## Further Results")
    study = f"## Introduction\n\nWe tried it.\n\n## Method{repeats}\n\n## Discussion\n\nIt worked."
    text = f"## 1 Introduction\n\nWe study this.\n\n{main}{last}\n\nWe found this.\n\n{heading}\n\n{study}"
    unusual = "Learned" in last and "Online" in heading  # could be a note on an online appendix
    assert _codes(text) == (["SEVERE_CROSS_SECTION_BOILERPLATE"] if unusual else [])
    note = f"{heading}\n\nIt is available online.\n\n"
    early = f"{note}## 1 Introduction\n\nWe study this.\n\n{_article('## Further Results')}\n\n{last}\n\nDone."
    assert _codes(early) == ["SEVERE_CROSS_SECTION_BOILERPLATE"]


@pytest.mark.parametrize("note", ["**Online Appendix**", "## Supplementary Appendix"])
def test_the_conclusion_of_an_abstract_does_not_end_the_main_text(note: str) -> None:
    front = f"**Conclusions**\n\nIt works.\n\n{note}\n\nThe appendix is available online.\n\n"
    for main in ("## Introduction", "## Background"):
        text = f"# A Title\n\n{front}{main}\n\nWe study this.\n\n{_article('## Further Results')}"
        assert _codes(text) == ["SEVERE_CROSS_SECTION_BOILERPLATE"]


def test_a_long_appendix_ends_the_main_text() -> None:
    """All of its sections are left out, also if they take up more than half of the text."""
    sections = [f"## A.{i} Details\n\n{_paragraph(a)}\n\n{_paragraph(b)}" for i, (a, b) in
                enumerate(zip(_TOPICS[:6], _TOPICS[6:], strict=True))]  # fmt: skip
    assert _codes("\n\n".join([_article("## Appendix"), *sections])) == []


@pytest.mark.parametrize("heading", ["## Appendix A: Pilot Study", "## Online Appendix A"])
@pytest.mark.parametrize("before", [0, 3])
def test_an_appendix_after_the_discussion_may_have_sections_of_its_own(
    before: int, heading: str
) -> None:
    """A pilot study has an introduction and a discussion too. A long appendix can start early."""
    main, repeats = _article("## Further Results").split("## Further Results")
    parts = main.split("## Section ")
    main = "## Introduction\n\nWe study this.\n\n" + "## Section ".join(
        parts[: before + 1] if before else parts
    )
    end = "## Discussion\n\nWe found this.\n\n"
    study = f"### Introduction\n\nWe tried it.\n\n### Method{repeats}\n\n### Discussion\n\nIt worked."
    extra = "\n\n".join(f"### Table notes {i}\n\n{_paragraph(f'x{i}')}" for i in range(20 if before else 1))
    assert _codes(f"{main}{end}{heading}\n\n{study}\n\n{extra}") == []
    assert _codes(f"{main}{end}## A Pilot Study\n\n{study}") != [] or before


@pytest.mark.parametrize(
    "start",
    [
        "**Figure 1**: Panel A displays",
        "_Note._ MLS = mean length of sentence;",
        "_Notes_ . School clustered standard errors:",
        "Note. Forest plot of the model:",
        "TABLE 2. Means of",
        "Table 2\n_means of_",
        "**Table A.3** _Means of_",
        "Table 3-1 Means of",
        "Figure 2 (continued)",
        "Figure 4b | means of",
    ],
)
def test_captions_and_notes_may_be_worded_alike(start: str) -> None:
    sections = [
        f"## Section {name}\n\n{_paragraph(a)}\n\n{_paragraph(b)}\n\n"
        f"{start} {_paragraph('caption')}"
        for name, a, b in (
            ("One", "reading", "recall"),
            ("Two", "testing", "writing"),
            ("Three", "coaching", "planning"),
            ("Four", "practice", "feedback"),
            ("Five", "homework", "grouping"),
        )
    ]
    assert _codes("\n\n".join(sections)) == []
    # A paragraph of the text can start with the name of a table as well.
    for plain in ("We display", "Table 2 shows", "**Table 2** presents", "Figure 2 Panel B shows",
                  "Table 6, although long, gives", "Note that we find", "Table 4.1 presents",
                  "Figure 3.2 shows", "Table 4\u20131 shows", "Table 3 (Panel A) presents",
                  "Table 3 (Panels A and B) documents", "Table A.2 reports"):  # fmt: skip
        text = "\n\n".join(s.replace(start, plain) for s in sections)
        assert _codes(text) == ["CROSS_SECTION_REPETITION"], plain


def test_running_text_after_a_caption_counts() -> None:
    """The PDF conversion can join a caption and the paragraph below it."""
    body = " ".join(_paragraph(t) for t in _TOPICS[:4])
    sections = [
        f"## Section {i}\n\nTable {i}. Means of {_paragraph(f'n{i}')} {body}" for i in range(1, 13)
    ]
    assert _codes("\n\n".join(sections)) == ["SEVERE_CROSS_SECTION_BOILERPLATE"]


def test_a_subscript_is_no_placeholder() -> None:
    formula = (
        "_D_ [\u2212][1] = (1\u2212 _\u03c1YY_ ) \u2212 _\u03c1YX_ _[ \u03c1][XX]_ [)] and _B_"
    )
    assert _codes(formula) == []


@pytest.mark.parametrize(
    "text",
    [
        "We included [XX] studies.",
        "The mean was ([TBD]).",
        "[TODO: cite]",
        "The sample had _N_ = _[XX]_ pupils.",
        "We included **[XX]** studies.",
        "We followed Smith[TBD] here.",
        "We followed Smith (2020)[TBD] here.",
        "The result was _p_ = .03[TBD].",
        "We refer to earlier work [12][TBD] for details.",
    ],
)
def test_a_real_placeholder_still_rejects(text: str) -> None:
    assert _codes(text) == ["UNRESOLVED_TEMPLATE_PLACEHOLDER"]


# --- works in the reference list that the text doesn't cite -----------------------------------------

_LISTED = [
    "Schröder, U. (2012). Modeling multiple response processes. Journal A.",
    "Bråthen, K. (2018). Reading on screens and on paper. Journal B.",
    "Winter-Lindell, V. (2022). Reading medium and comprehension. Journal C.",
    "Van den Oosterhuis, W. (2013). Three-level models of effect sizes. Journal D.",
    *(f"{name}, A. (2001). A study of learning in schools. Journal E." for name in (
        "Abbott", "Castel", "Dorsey", "Ellery", "Foster", "Gibson", "Harlow", "Ingram",
    )),
]  # fmt: skip


def _uncited(body: str, appendix: str = "") -> tuple[int, bool]:
    """Number of uncited works and whether gate 1 warns about them."""
    text = "\n\n".join([body, "## References", *_LISTED, appendix])
    findings, metrics = audit_citation_entailment(text, _LISTED)
    codes = [f.code for f in findings]
    return metrics["n_uncited_refs"], "UNCITED_BIBLIOGRAPHY_ENTRIES" in codes


_CITED = (
    "We follow Abbott (2001), Castel (2001), Dorsey (2001), Ellery (2001), Foster (2001), Gibson "
    "(2001), Harlow (2001) and Ingram (2001), who studied learning in many schools."
)


@pytest.mark.parametrize(
    "spelling",
    [
        "Schröder (2012), Bråthen (2018), Winter-Lindell (2022), van den Oosterhuis (2013)",
        "Schro¨der (2012), Bra˚then (2018), Winter-\nLindell (2022), Van den\nOosterhuis (2013)",
        "Schroder, 2012a; Brathen, 2018; Winter\u2010Lindell, 2022; Van den Oosterhuis, 2013",
    ],
)
def test_a_cited_work_is_found_in_any_spelling_and_place(spelling: str) -> None:
    assert _uncited(f"{_CITED}\n\n| Study | {spelling} |") == (0, False)
    assert _uncited(_CITED, f"## Appendix A\n\n{spelling}") == (0, False)
    assert _uncited(_CITED) == (4, True), "each of the four names can be missing"


def test_uncited_works_still_give_a_warning() -> None:
    assert _uncited(_CITED[:60] + " and others, who studied learning in many schools.")[1]


def test_a_meta_analysis_may_list_works_that_it_does_not_cite() -> None:
    body = _CITED[:60] + " and others. " + "This meta-analysis combines studies. " * 10
    n, warns = _uncited(body)
    assert n >= 5 and not warns
