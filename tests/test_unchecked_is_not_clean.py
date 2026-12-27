"""A check that could not run must never be reported as a pass.

Before these tests existed, a fresh install read 1 of 53 references in a paper, looked nothing up and
still printed `status=CLEAN`. Everything here runs offline: network calls are replaced by fakes.
"""

from __future__ import annotations

import json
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


def _crossref(titles: dict[str, str]):
    """Fake Crossref that knows exactly the DOIs in `titles`."""

    def _get(url: str, **_: Any) -> FakeResponse:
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
    monkeypatch.setattr(httpx, "get", _crossref({}))  # every DOI is unknown everywhere
    report, _ = run_forensic_pregate(_manuscript(tmp_path, REFS), config=_config(tmp_path))
    assert report.status == "HARD_FAIL"
    assert "HALLUCINATED_NONRESOLVING_DOIS" in report.hard_fail_codes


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


def test_interval_with_a_lost_minus_sign_is_a_warning_and_a_wrong_one_still_fails() -> None:
    lost, _ = audit_statistical_consistency("Overall _g_ = \u22120.05, 95% CI [0.32, 0.23].")
    assert [(f.code, f.severity) for f in lost] == [("CI_SIGN_UNCLEAR", "MAJOR_WARNING")]
    wrong, _ = audit_statistical_consistency("Overall _g_ = 0.35, 95% CI [0.42, 0.68].")
    assert [(f.code, f.severity) for f in wrong] == [("CI_EXCLUDES_POINT_ESTIMATE", "HARD_FAIL")]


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
