"""A host must be able to see how many related-work summaries were real.

When a summary call fails, Stage 3 stores "[Summary unavailable: <error>]"
in its place and carries on, and the review prompt is built from that.
Nothing recorded how often it happened: in six gate reviews of an August
EDM-ARS run, 18 of 30 summary slots were failures and 9 had no abstract,
so the reviews saw 3 real summaries between them, and no file said so.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from lsar.models import CandidatePaper, PaperMetadata, RelatedWork
from lsar.stage3_related_work import run_stage3
from lsar.stage3_related_work.summarizer import Summarizer
from lsar.utils.llm_client import _guard_response
from lsar.utils.retry import TruncatedResponseError


def _empty_answer() -> TruncatedResponseError:
    try:
        _guard_response("", "length", "deepseek-flash", 512, "OpenAI-compatible")
    except TruncatedResponseError as exc:
        return exc
    raise AssertionError("the guard accepted an empty answer")


def _cut_off() -> TruncatedResponseError:
    try:
        _guard_response("half a summ", "length", "deepseek-flash", 512, "OpenAI-compatible")
    except TruncatedResponseError as exc:
        return exc
    raise AssertionError("the guard accepted a truncated answer")


def _papers() -> list[tuple[CandidatePaper, float]]:
    return [
        (CandidatePaper(title="A", abstract="about a"), 9.0),
        (CandidatePaper(title="B", abstract="about b"), 8.0),
        (CandidatePaper(title="C", abstract=""), 7.0),
        (CandidatePaper(title="D", abstract="about d"), 6.0),
        (CandidatePaper(title="E", abstract="about e"), 5.0),
    ]


def test_the_summarizer_counts_what_it_could_not_summarize() -> None:
    llm = MagicMock()
    llm.generate.side_effect = [_empty_answer(), "Summary of B.", _cut_off(), "Summary of E."]
    summarizer = Summarizer(llm)

    summaries = summarizer.summarize_top_papers(_papers(), "context", top_k_detailed=5)

    assert summarizer.health == {
        "requested": 5,
        "summarized": 2,
        "failed": 2,
        "empty_answers": 1,
        "no_abstract": 1,
        "degraded": 3,
    }
    # What is stored in place of a failed summary is unchanged.
    assert summaries["A"].startswith("[Summary unavailable: empty response")
    assert summaries["C"] == "[No abstract available for: C]"


def test_only_an_answer_with_no_text_counts_as_empty() -> None:
    assert _empty_answer().empty is True
    assert _cut_off().empty is False


def test_stage3_writes_the_counts_to_related_works_json(tmp_path: Path) -> None:
    llm = MagicMock()
    llm.generate_json.side_effect = [
        {"queries": ["q1", "q2"]},
        {"scores": [{"index": i, "score": 9 - i} for i in range(5)]},
    ]
    llm.generate.side_effect = [_empty_answer(), "Summary of B.", _cut_off(), "Summary of E."]
    search = MagicMock()
    search.search_all.return_value = [paper for paper, _ in _papers()]
    config = {"search": {"top_k_relevant": 5, "top_k_detailed_summary": 5}}

    related = run_stage3(
        "# paper", PaperMetadata(title="T", abstract="abs"), tmp_path, config, llm, search
    )

    assert related.summary_health["degraded"] == 3
    saved = json.loads((tmp_path / "related_works.json").read_text(encoding="utf-8"))
    assert saved["summary_health"] == related.summary_health
    assert RelatedWork.from_dict(saved).summary_health == related.summary_health


def test_the_report_json_carries_the_counts() -> None:
    from lsar.stage6_report.report_assembler import ReportAssembler
    from tests.test_stage6 import _make_test_data

    metadata, venue, related_work, review, scores = _make_test_data()
    related_work.summary_health = {"requested": 5, "summarized": 1, "degraded": 4}
    _, report = ReportAssembler({}).assemble(metadata, venue, related_work, review, scores)
    assert report["related_work"]["summary_health"] == {
        "requested": 5, "summarized": 1, "degraded": 4,
    }


def test_a_related_works_json_from_before_the_counts_still_loads() -> None:
    assert RelatedWork.from_dict({"scored_papers": []}).summary_health == {}
