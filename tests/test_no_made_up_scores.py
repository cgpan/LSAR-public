"""A score or a comment that no model gave must never appear in a review.

Before v2.1.1 both engines filled gaps:

* `lsar` answered a failed scoring call with a 5 on every dimension, and a missing dimension with a
  5. The report then looked like an ordinary review with an overall score of 5.0.
* `qmar` turned a missing score into 5.0, missing strengths or weaknesses into stock sentences, a
  missing verdict into MAJOR_REVISION, and a missing list of blocking defects into "none". When
  gate 1 stopped a paper, the report showed 5.00 on every dimension although no referee had read it.

No saved review contains such a score or sentence. Everything here runs offline with fake models.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

import qmar.pipeline as qmar_pipeline
from lsar.models import PaperMetadata, RelatedWork, ReviewOutput, VenueClassification
from lsar.stage5_scoring import ScoringFailedError
from lsar.stage5_scoring.dimensional_scorer import DIMENSIONS, DimensionalScorer
from qmar.cli import main as qmar_main
from qmar.forensics import BlindedManuscript
from qmar.models import ForensicReport
from qmar.pipeline import IncompleteRefereeAnswerError, QMARPipeline
from qmar.rubrics import get_track_dimensions
from qmar.veto import evaluate_editorial_veto

ROOT = Path(__file__).resolve().parents[1]

# --- lsar ---------------------------------------------------------------------------------------

NAMES = [name for name, _ in DIMENSIONS]
COMPLETE = {"dimensions": [{"name": n, "score": 7, "justification": "j"} for n in NAMES]}
REVIEW = ReviewOutput(strengths=["s"], weaknesses=["w"])


def _score(answer: Any) -> Any:
    client = MagicMock()
    client.generate_json.return_value = answer
    return DimensionalScorer(client, {}).score(
        "text",
        PaperMetadata(title="T", abstract="A"),
        VenueClassification(venue="EDM", confidence=1.0, reasoning="given"),
        REVIEW,
    )


@pytest.mark.parametrize(
    ("answer", "named"),
    [
        ({}, "Relevance, Novelty"),
        ({"dimensions": []}, "Relevance, Novelty"),
        ({"dimensions": [{"name": n, "rating": 7} for n in NAMES]}, "Relevance, Novelty"),
        ({"dimensions": [{"name": n + "!", "score": 7} for n in NAMES]}, "Relevance, Novelty"),
        ({"dimensions": COMPLETE["dimensions"][1:]}, "no score for Relevance$"),
        ({"dimensions": [{"name": n, "score": None} for n in NAMES]}, "the scoring call failed"),
        ({"dimensions": [{"name": n, "score": "N/A"} for n in NAMES]}, "the scoring call failed"),
        ("not a dictionary", "the scoring call failed"),
    ],
)
def test_lsar_gives_no_score_for_an_unusable_answer(answer: Any, named: str) -> None:
    with pytest.raises(ScoringFailedError, match=named):
        _score(answer)


def test_lsar_sends_the_scoring_request_its_thresholds_were_computed_with() -> None:
    """The hash was taken from v2.1.0, before this change."""
    client = MagicMock()
    client.generate_json.return_value = COMPLETE
    DimensionalScorer(client, {}).score(
        "text",
        PaperMetadata(title="A title", abstract="An abstract. " * 60),
        VenueClassification(venue="EDM", confidence=1.0, reasoning="r"),
        ReviewOutput(strengths=["s1", "s2"], weaknesses=["w1", "w2", "w3"]),
    )
    sent = client.generate_json.call_args.kwargs
    digest = hashlib.sha256((sent["system_prompt"] + "\n" + sent["prompt"]).encode()).hexdigest()
    assert digest == "813e160d371c9f024b7f7dc8ecf651695b0cdd80c23407922aa4e0297020bea6"
    assert (sent["max_tokens"], sent["temperature"]) == (2048, 0.2)


@pytest.fixture
def lsar(monkeypatch: pytest.MonkeyPatch):
    """The shipped pipeline with stages 1 to 4 replaced; `scoring` is the fake scoring model."""
    import anthropic

    from lsar.pipeline import LSARPipeline

    monkeypatch.setattr(anthropic, "Anthropic", lambda **_: MagicMock())
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("lsar.utils.file_io._load_credentials", lambda path: None)
    pipe = LSARPipeline(config_path=ROOT / "config.yaml")
    scoring = MagicMock()
    scoring.generate_json.side_effect = RuntimeError("provider down")
    venue = VenueClassification(venue="EDM", confidence=1.0, reasoning="given")
    parts = SimpleNamespace(pipe=pipe, scoring=scoring, review=REVIEW)
    pipe._run_or_load_stage1 = lambda *a: ("# paper", PaperMetadata(title="T", abstract="A"))
    pipe._run_or_load_stage2 = lambda *a: venue
    pipe._run_or_load_stage3 = lambda *a: RelatedWork()
    pipe._run_or_load_stage4 = lambda *a: (parts.review, "# review")
    pipe._stage_client = lambda stage: scoring
    return parts


def test_lsar_failed_scoring_leaves_a_reason_and_no_score(lsar, tmp_path: Path) -> None:
    with pytest.raises(ScoringFailedError, match="provider down.*--output-dir"):
        lsar.pipe.run(tmp_path / "paper.pdf", venue="EDM", output_dir=tmp_path)
    assert not (tmp_path / "scores.json").exists()
    assert not (tmp_path / "LSAR_Review_Report.md").exists()
    record = json.loads((tmp_path / "scoring_failed.json").read_text(encoding="utf-8"))
    assert record["failed"] is True and "provider down" in record["reason"]


def test_lsar_refusal_to_score_half_a_review_is_not_overruled(lsar, tmp_path: Path) -> None:
    lsar.review = ReviewOutput(strengths=["s"], weaknesses=[])
    with pytest.raises(ScoringFailedError, match="weaknesses"):
        lsar.pipe.run(tmp_path / "paper.pdf", venue="EDM", output_dir=tmp_path)
    lsar.scoring.generate_json.assert_not_called()


def test_lsar_failure_does_not_leave_an_older_result_in_its_place(lsar, tmp_path: Path) -> None:
    names = ["scores.json"] + [f"LSAR_Review_Report.{kind}" for kind in ("json", "md", "pdf")]
    for name in names:
        (tmp_path / name).write_text("the older 7.4", encoding="utf-8")
    with pytest.raises(ScoringFailedError):
        lsar.pipe.run(tmp_path / "paper.pdf", venue="EDM", force=True, output_dir=tmp_path)
    for name in names:
        assert not (tmp_path / name).exists()
        assert (tmp_path / f"older_{name}").read_text(encoding="utf-8") == "the older 7.4"


def test_lsar_success_is_scored_as_before_and_clears_an_old_failure(lsar, tmp_path: Path) -> None:
    (tmp_path / "scoring_failed.json").write_text('{"failed": true}', encoding="utf-8")
    lsar.scoring.generate_json.side_effect = None
    lsar.scoring.generate_json.return_value = COMPLETE
    _, report = lsar.pipe.run(tmp_path / "paper.pdf", venue="EDM", output_dir=tmp_path)
    assert report["scores"]["overall_score"] == 7.0
    assert (tmp_path / "scores.json").exists()
    assert not (tmp_path / "scoring_failed.json").exists()


@pytest.mark.parametrize("command", ["lsar", "scripts/run_review.py"])
def test_lsar_commands_say_that_there_is_no_score(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import lsar.pipeline as lsar_pipeline

    def no_score(*_: Any, **__: Any) -> None:
        raise ScoringFailedError("No score for this review: provider down.")

    fake = SimpleNamespace(run=no_score)
    monkeypatch.setattr(lsar_pipeline, "LSARPipeline", lambda **_: fake)
    paper = tmp_path / "paper.pdf"
    paper.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(sys, "argv", [command, str(paper)])
    if command == "lsar":
        main = lsar_pipeline.main
    else:
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            from run_review import main
        finally:
            sys.path.pop(0)
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 1
    shown = capsys.readouterr()
    assert "No score for this review: provider down." in shown.err
    assert "Overall score" not in shown.out and "Unexpected" not in shown.err


# --- qmar ---------------------------------------------------------------------------------------

TRACK = "empirical"
DIM_IDS = [d.id for d in get_track_dimensions(TRACK)]
ANSWER: dict[str, Any] = {
    "categorical_verdict": "MINOR_REVISION",
    "summary": "A sound study.",
    "strengths": ["Clear design"],
    "weaknesses": ["Short discussion"],
    "blocking_defects": [],
    "dimensions": {d: {"score": 7.3, "justification": "j"} for d in DIM_IDS},
}


def _answer(**changes: Any) -> dict[str, Any]:
    """The complete answer with some keys changed. `None` removes a key; a dimension id changes it."""
    answer = copy.deepcopy(ANSWER)
    for key, value in changes.items():
        place = answer["dimensions"] if key in DIM_IDS else answer
        if value is None:
            del place[key]
        else:
            place[key] = value
    return answer


class _Panel:
    """Answers each call with the next prepared answer, then repeats the last one."""

    def __init__(self, *answers: dict[str, Any]) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def generate_json(self, prompt: str, **_: Any) -> dict[str, Any]:
        self.prompts.append(prompt)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]

    def resolve_panel_specs(self, n: int = 3, **_: Any) -> list[Any]:
        return [SimpleNamespace(provider="claude-cli", model="claude-sonnet-5-6")] * n

    def reset_ledger(self) -> None: ...

    def drain_ledger(self) -> list[dict[str, Any]]:
        return []

    def billing_summary(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {"n_calls": len(self.prompts), "billed_cost_usd": 0.0}


@pytest.fixture
def gate_one(monkeypatch: pytest.MonkeyPatch):
    """Replace gates 1 and 2. Set `status` to choose what gate 1 reports."""
    gate = SimpleNamespace(status="CLEAN")

    def fake(path: Path, **_: Any) -> tuple[ForensicReport, BlindedManuscript]:
        codes = ["BAD_MATH"] if gate.status == "HARD_FAIL" else []
        return ForensicReport(status=gate.status, hard_fail_codes=codes), BlindedManuscript(
            title="T",
            abstract="A",
            sections=[],
            page_count=20,
            word_count=9000,
            blinded_markdown="Blinded text.",
            raw_pdf_sha256="0" * 64,
        )

    monkeypatch.setattr(qmar_pipeline, "run_forensic_pregate", fake)
    return gate


def _review(panel: _Panel, out: Path):
    return QMARPipeline().run(
        "paper.pdf",
        venue="AERA_OPEN",
        track=TRACK,
        output_dir=out,
        n_samples=3,
        adaptive_max_samples=3,
        injected_panel=panel,  # type: ignore[arg-type]
    )


def test_qmar_asks_once_and_keeps_a_complete_answer(gate_one, tmp_path: Path) -> None:
    panel = _Panel(ANSWER)
    _, report = _review(panel, tmp_path)
    assert len(panel.prompts) == 3
    assert not any("CRITICAL" in prompt for prompt in panel.prompts)
    for draw in report.draws:
        assert draw.dimension_scores == dict.fromkeys(DIM_IDS, 7.3)
        assert (draw.strengths, draw.weaknesses) == (["Clear design"], ["Short discussion"])
    scores = json.loads((tmp_path / "scores.json").read_text(encoding="utf-8"))
    assert scores["scored_by_referees"] is True and scores["overall_score"] == 7.3


INCOMPLETE = [
    (_answer(dimensions=None), f"{DIM_IDS[0]} score, {DIM_IDS[1]} score"),
    (_answer(dimensions=[7, 7, 7, 7, 7, 7, 7, 7]), f"{DIM_IDS[0]} score"),
    (_answer(**{DIM_IDS[2]: None}), f"{DIM_IDS[2]} score"),
    (_answer(**{DIM_IDS[2]: {"justification": "j"}}), f"{DIM_IDS[2]} score"),
    (_answer(**{DIM_IDS[2]: {"score": "N/A"}}), f"{DIM_IDS[2]} score"),
    (_answer(**{DIM_IDS[2]: {"score": float("nan")}}), f"{DIM_IDS[2]} score"),
    (_answer(**{DIM_IDS[2]: {"score": True}}), f"{DIM_IDS[2]} score"),
    (_answer(categorical_verdict=None), "categorical_verdict"),
    (_answer(summary="  "), "summary"),
    (_answer(strengths=None), "strengths"),
    (_answer(weaknesses=[]), "weaknesses"),
    (_answer(weaknesses=3), "weaknesses"),
    (_answer(blocking_defects=None), "blocking_defects"),
    (_answer(blocking_defects={}), "blocking_defects"),
    (_answer(blocking_defects=["Nested data treated as independent"]), "blocking_defects"),
    (_answer(blocking_defects=[{"code": "NO_TEXT", "severity": "FATAL"}]), "blocking_defects"),
]


@pytest.mark.parametrize(("answer", "missing"), INCOMPLETE)
def test_qmar_stops_without_a_report_when_a_referee_twice_leaves_something_out(
    gate_one, tmp_path: Path, answer: dict[str, Any], missing: str
) -> None:
    panel = _Panel(answer)
    with pytest.raises(IncompleteRefereeAnswerError) as stopped:
        _review(panel, tmp_path)
    assert f"no usable {missing}" in str(stopped.value)
    assert len(panel.prompts) == 2
    assert f"no usable {missing}" in panel.prompts[1]
    assert panel.prompts[1].startswith(panel.prompts[0])
    assert not list(tmp_path.glob("*Report*")) and not (tmp_path / "scores.json").exists()


def test_qmar_keeps_every_blocking_defect_a_referee_names(gate_one, tmp_path: Path) -> None:
    defect = {"code": "NESTED", "severity": "FATAL", "description": "Nested data, no clusters"}
    _, report = _review(_Panel(_answer(blocking_defects=[defect])), tmp_path)
    assert [d.description for d in report.draws[0].blocking_defects] == ["Nested data, no clusters"]
    assert not report.veto.cleared


def test_qmar_failure_does_not_leave_an_older_result_in_its_place(gate_one, tmp_path: Path) -> None:
    _review(_Panel(ANSWER), tmp_path)
    first = {p.name: p.read_bytes() for p in tmp_path.glob("*Report.*")}
    first["scores.json"] = (tmp_path / "scores.json").read_bytes()
    assert len(first) == 5
    with pytest.raises(IncompleteRefereeAnswerError):
        _review(_Panel(_answer(summary=None)), tmp_path)
    for name, content in first.items():
        assert not (tmp_path / name).exists()
        assert (tmp_path / f"older_{name}").read_bytes() == content
    _review(_Panel(ANSWER), tmp_path)
    assert all((tmp_path / name).exists() for name in first)


def test_qmar_uses_the_second_answer_when_it_is_complete(gate_one, tmp_path: Path) -> None:
    panel = _Panel(_answer(**{DIM_IDS[0]: None}), ANSWER)
    _, report = _review(panel, tmp_path)
    assert len(panel.prompts) == 4  # the first referee was asked twice
    assert report.draws[0].dimension_scores[DIM_IDS[0]] == 7.3


def test_qmar_reports_no_score_when_gate_one_stops_the_paper(gate_one, tmp_path: Path) -> None:
    gate_one.status = "HARD_FAIL"
    panel = _Panel(ANSWER)
    markdown, report = _review(panel, tmp_path)
    assert panel.prompts == [] and not report.passed
    assert "**Weighted Overall Score**: none, because no referee read the manuscript" in markdown
    assert "No referee read the manuscript." in markdown
    for made_up in ("5.00", "theta =", "Consensus Editorial", "Capped Dimension Medians"):
        assert made_up not in markdown
    data = json.loads((tmp_path / "QMAR_Gate_Report.json").read_text(encoding="utf-8"))
    assert data["scores"]["scored_by_referees"] is False
    assert data["veto"]["failed_dimension_floors"] == []


def test_qmar_cannot_pass_a_paper_that_no_referee_read() -> None:
    veto, verdict = evaluate_editorial_veto(
        track=TRACK,
        draws=[],
        forensics=ForensicReport(status="CLEAN"),
        dim_medians=dict.fromkeys(DIM_IDS, 9.0),
    )
    assert not veto.cleared and verdict == "MAJOR_REVISION"
    assert veto.veto_reasons == [
        "No referee read the manuscript, so it has no scores and cannot pass."
    ]


def test_qmar_commands_report_a_missing_result(
    gate_one, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    papers = tmp_path / "papers"
    papers.mkdir()
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        (papers / name).write_bytes(b"%PDF-1.4")
    incomplete = _answer(weaknesses=None)
    panel = _Panel(incomplete)
    monkeypatch.setattr(qmar_pipeline, "JudgePanelClient", lambda *a, **k: panel)

    review = ["review", str(papers / "a.pdf"), "--venue", "AERA_OPEN", "--output-dir"]
    assert qmar_main([*review, str(tmp_path / "one")]) == 1
    shown = capsys.readouterr()
    assert "Error: Referee 1" in shown.err and "has no result" in shown.err and not shown.out

    # Paper a has a complete review (3 answers), b fails (2 answers), c is complete again.
    panel.answers = [ANSWER, ANSWER, ANSWER, incomplete, incomplete, ANSWER]
    batch = ["batch-review", str(papers), "--venue", "AERA_OPEN", "--output-dir", str(tmp_path)]
    assert qmar_main(batch) == 0
    shown = capsys.readouterr()
    assert "[2/3] NO RESULT: b:" in shown.err
    assert "Batch complete: 2/3 processed." in shown.out
    saved = (tmp_path / "batch_checkpoint.json").read_text(encoding="utf-8")
    assert '"a"' in saved and '"c"' in saved and '"b"' not in saved

    gate_one.status = "HARD_FAIL"
    assert qmar_main([*review, str(tmp_path / "two")]) == 0
    assert "score=none" in capsys.readouterr().out
