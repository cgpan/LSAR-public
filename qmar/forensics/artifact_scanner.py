"""AI-Drafting Artifact, Cross-Section Redundancy & Self-Contradiction Scanner (`artifact_scanner.py`).

Detects structural signatures of multi-agent / LLM drafting defects and unpublishable
manuscript state at `$0.00` LLM cost:
  1. Self-reported unverified computations or possible computational errors printed in prose.
  2. Unresolved LaTeX/template placeholders (`\\val{`, `[XX]`, `??`, `TODO`), leaked
     editorial comments, and duplicate equation/table labels.
  3. Cross-section paragraph-level boilerplate repetition across non-adjacent sections.
  4. Confirmatory-vs-exploratory framing contradictions.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from qmar.models import ForensicFinding

#: Phrases where a manuscript itself admits a printed primary output is unverified or broken.
_SELF_UNVERIFIED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:cause|discrepancy|aggregate|estimate|value|computation)\s+has\s+not\s+been\s+verified\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwould\s+require\s+recomputing\s+(?:it\s+and\s+)?all\s+dependent\s+outputs\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\blies\s+below\s+every\s+constituent\s+effect[^.]{0,120}?(?:not\s+been\s+verified|computational\s+error)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:executed\s+source|estimator\s+code)\s+was\s+not\s+inspected\b",
        re.IGNORECASE,
    ),
)

_PLACEHOLDER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unresolved_val_macro", re.compile(r"\\val\{[^}]*\}")),
    # `[XX]` right after another bracket is a subscript from a formula, such as `_[\u03c1][XX]_`.
    (
        "bracket_placeholder_xx",
        re.compile(r"(?<![\]}])\[XX\]|\[TBD\]|\[TODO[^\]]*\]", re.IGNORECASE),
    ),
    ("latex_double_qmark", re.compile(r"(?:Table|Figure|Section|Equation|Eq\.)\s*\?\?")),
    ("todo_fixme_token", re.compile(r"\b(?:TODO|FIXME|INSERT_HERE|CITATION_NEEDED)\b")),
)


_HEADING_NUMBER = r"(?:(?:\d+|[A-Z])(?:\.\d+)*[.)]?\s+)?"
_APPENDIX = r"(?:Online\s+|Supplement\w*\s+)?Append(?:ix|ices)\b"
_END_OF_MAIN_TEXT_RE = re.compile(rf"^{_HEADING_NUMBER}(?:References|Bibliography)", re.IGNORECASE)
#: Headings of an appendix, with or without a number (`8 Appendices`, `A. APPENDIX: CODE`). It often
#: describes a procedure again, which is no sign of padding. After a discussion or conclusion it ends
#: the main text as well. Without one it does so too, unless it stands in the first third or a section
#: such as the introduction still follows: that is a note on an online appendix.
_APPENDIX_RE = re.compile(rf"^{_HEADING_NUMBER}{_APPENDIX}", re.IGNORECASE)
#: `Conclusion and Future Work`, `Summary and Conclusions` and the like count as well.
_LAST_SECTION = (
    r"(?:(?:General|Overall|Final|Results|Findings|Summary)\s+(?:(?:and|&)\s+)?)?"
    r"(?:Discussion|Conclusions?|Concluding\s+Remarks|Limitations)"
    r"(?:(?:\s+and|\s+&|,)\s+\w+(?:\s+\w+){0,3})?"
)
_LAST_SECTION_RE = re.compile(rf"^{_HEADING_NUMBER}(?:{_LAST_SECTION})\s*$", re.IGNORECASE)
_INTRODUCTION_RE = re.compile(rf"^{_HEADING_NUMBER}Introduction\b", re.IGNORECASE)
_MAIN_SECTION_RE = re.compile(
    rf"^{_HEADING_NUMBER}(?:Introduction(?:\s+and\s+\w+)?|{_LAST_SECTION})\s*$", re.IGNORECASE
)
#: Not `Online Appendix`, which can be a note.
_PLAIN_APPENDIX_RE = re.compile(rf"^{_HEADING_NUMBER}Append(?:ix|ices)\b", re.IGNORECASE)
#: Supplements, of which only this one section is left out. `Supplemental Instruction` and
#: `Supplementary Analyses` belong to the main text.
_SUPPLEMENT_RE = re.compile(
    rf"^{_HEADING_NUMBER}(?:Online\s+)?Supplement(?:s|al|ary)?"
    r"(?:\s+(?:Online\s+)?(?:Materials?|Information|Files?|Data|Tables?|Figures?))?"
    r"\s*(?:$|[:.(]|(?-i:[A-Z]?\d+|[A-Z]|[IVX]+)\b)",
    re.IGNORECASE,
)


#: Captions of similar figures and tables, and the notes under them, share their wording, which is no
#: sign of padding either. `Table 2 shows ...` and `Figure 2 Panel B shows ...` are running text.
_CAPTION_RE = re.compile(
    r"^[#*_\s]*(?:(?i:Figure|Fig\.|Table)\s+[A-Z]?[.-]?\d+(?:[.\u2013-]\d+)*[A-Za-z]?[*_]*"
    r"(?:\s*(?:[.:|\u2013\u2014](?!\d)|\(cont)|[ \t]*(?:\n|$)"
    r"|\s+(?![*_]*Panel\s+[A-Z]\s+[a-z])[*_\"\u201c\[]*[A-Z])"
    r"|(?i:Notes?)[*_\s]*[.:])"
)


def _word_shingles(text: str, k: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z]{3,}", text.lower())
    if len(words) < k:
        return set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _chunk_paragraph_windows(text: str, *, min_words: int = 45, max_words: int = 180) -> list[str]:
    """Split oversized PDF-extracted blocks into ~150-word windows so whole sections are never 1 block."""
    out: list[str] = []
    for raw_p in re.split(r"\n\s*\n", text):
        p_s = raw_p.strip()
        if not p_s or p_s.startswith("|"):
            continue
        words = p_s.split()
        if _CAPTION_RE.search(p_s):
            words = words[max_words:]  # what follows such a long caption is running text
        if len(words) < min_words:
            continue
        if len(words) <= max_words:
            out.append(" ".join(words))
        else:
            step = max_words
            for start in range(0, len(words), step):
                chunk_w = words[start : start + max_words]
                if len(chunk_w) >= min_words:
                    out.append(" ".join(chunk_w))
    return out


def _split_into_section_paragraphs(body_text: str) -> list[tuple[int, str, str]]:
    """Return list of (section_idx, section_title, paragraph_window) for prose windows >= 45 words."""
    hdr_re = re.compile(
        r"^(?:#{1,3}\s+(.+)|\*{2}(\d+(?:\.\d+)*\.?\s+[A-Z][^*\n]{2,80}|[A-Z][A-Za-z0-9 ,:\-&/]{4,70})\*{2})\s*$",
        re.MULTILINE,
    )
    matches = list(hdr_re.finditer(body_text))
    records: list[tuple[int, str, str]] = []
    if len(matches) < 3:
        windows = _chunk_paragraph_windows(body_text)
        for idx, w in enumerate(windows):
            records.append((idx // 4, f"Segment_{idx // 4}", w))
        return records

    # PDF conversion often sets headings in bold as well: `## **8 Appendices**`.
    names = [
        (m.group(1) or m.group(2) or f"Section_{idx}").strip("*_ \t")
        for idx, m in enumerate(matches)
    ]
    last_main = max((i for i, n in enumerate(names) if _MAIN_SECTION_RE.search(n)), default=-1)
    # A structured abstract has a conclusion as well, so only a later one counts.
    intro = next((i for i, n in enumerate(names) if _INTRODUCTION_RE.search(n)), len(names))
    ends = [i for i, n in enumerate(names) if _LAST_SECTION_RE.search(n)]
    late_ends = [i for i in ends if i > intro or matches[i].start() > len(body_text) / 3]
    first_end = late_ends[0] if late_ends else len(names)
    for idx, (sec_name, m) in enumerate(zip(names, matches, strict=True)):
        is_appendix = bool(_APPENDIX_RE.search(sec_name))
        at_the_end = (
            idx > first_end
            or (idx > intro and bool(_PLAIN_APPENDIX_RE.search(sec_name)))
            or (idx > last_main and m.start() > len(body_text) / 3)
        )
        if _END_OF_MAIN_TEXT_RE.search(sec_name) or (is_appendix and at_the_end):
            break
        if is_appendix or _SUPPLEMENT_RE.search(sec_name):
            continue
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body_text)
        chunk = body_text[start:end]
        for w in _chunk_paragraph_windows(chunk):
            records.append((idx, sec_name, w))
    return records


def audit_drafting_artifacts(
    markdown_text: str,
    *,
    bundle_dir: Path | None = None,
    redundancy_warn_threshold: float = 0.24,
    redundancy_fail_threshold: float = 0.42,
) -> tuple[list[ForensicFinding], dict[str, Any]]:
    """Scan manuscript (and optional bundle `.tex`) for AI-drafting defects and redundancy."""
    findings: list[ForensicFinding] = []
    text = markdown_text or ""

    # 1. Self-reported unverified computation / broken output admission
    unverified_hits: list[str] = []
    for pat in _SELF_UNVERIFIED_PATTERNS:
        m = pat.search(text)
        if m:
            unverified_hits.append(m.group(0).strip())
    if unverified_hits:
        findings.append(
            ForensicFinding(
                code="SELF_REPORTED_UNVERIFIED_COMPUTATION",
                module="artifact_scanner",
                severity="HARD_FAIL",
                message=(
                    "Manuscript explicitly states that a displayed aggregate or executed "
                    "computation has not been verified or may require recomputing outputs."
                ),
                evidence=" | ".join(unverified_hits[:2]),
                capped_dimension="communication_clarity_and_reproducibility",
                dimension_cap=3.5,
            )
        )

    # 2. Unresolved template / macro placeholders
    placeholder_hits: list[str] = []
    for label, pat in _PLACEHOLDER_PATTERNS:
        m = pat.search(text)
        if m:
            placeholder_hits.append(f"{label}: `{m.group(0)}`")
    if placeholder_hits:
        findings.append(
            ForensicFinding(
                code="UNRESOLVED_TEMPLATE_PLACEHOLDER",
                module="artifact_scanner",
                severity="HARD_FAIL",
                message="Rendered manuscript contains unresolved LaTeX or template placeholders.",
                evidence=" | ".join(placeholder_hits[:4]),
                capped_dimension="communication_clarity_and_reproducibility",
                dimension_cap=3.0,
            )
        )

    # 3. Optional LaTeX source check when bundle_dir carries paper.tex
    dup_tex_labels: list[str] = []
    leaked_editor_notes: list[str] = []
    if bundle_dir is not None and (bundle_dir / "paper.tex").is_file():
        try:
            tex = (bundle_dir / "paper.tex").read_text(encoding="utf-8", errors="replace")
            labels = re.findall(r"\\label\{([^}]+)\}", tex)
            label_counts = Counter(labels)
            dup_tex_labels = sorted(k for k, cnt in label_counts.items() if cnt > 1)
            for m in re.finditer(
                r"^\s*%\s*(?:EDITOR[ _-]?NOTE|FIXME|CONTRADICTION|UNRESOLVED)\b.*$",
                tex,
                re.IGNORECASE | re.MULTILINE,
            ):
                leaked_editor_notes.append(m.group(0).strip()[:120])
        except OSError:
            pass

    if dup_tex_labels:
        findings.append(
            ForensicFinding(
                code="DUPLICATE_LATEX_LABELS",
                module="artifact_scanner",
                severity="MAJOR_WARNING",
                message=f"LaTeX source defines duplicate label(s): {', '.join(dup_tex_labels[:5])}.",
                evidence=", ".join(dup_tex_labels[:5]),
                capped_dimension="communication_clarity_and_reproducibility",
                dimension_cap=5.5,
            )
        )
    if leaked_editor_notes:
        findings.append(
            ForensicFinding(
                code="UNRESOLVED_SOURCE_EDITOR_NOTES",
                module="artifact_scanner",
                severity="MAJOR_WARNING",
                message=f"LaTeX source retains {len(leaked_editor_notes)} unresolved editor-note comment(s).",
                evidence=" | ".join(leaked_editor_notes[:2]),
                capped_dimension="communication_clarity_and_reproducibility",
                dimension_cap=5.5,
            )
        )

    # 4. Cross-section boilerplate repetition
    ref_hdr = re.search(
        r"^(?:#{1,3}\s*)?\*{0,2}(?:References|Bibliography|Literature\s+Cited)\*{0,2}\s*$",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    body_text = text[: ref_hdr.start()] if ref_hdr else text
    sec_paras = _split_into_section_paragraphs(body_text)
    shingle_sets = [
        (sec_idx, sec_name, _word_shingles(p, k=6)) for sec_idx, sec_name, p in sec_paras
    ]

    redundant_para_indices: set[int] = set()
    redundant_examples: list[str] = []
    for i in range(len(shingle_sets)):
        s_i, name_i, sh_i = shingle_sets[i]
        if len(sh_i) < 25:
            continue
        for j in range(i + 1, len(shingle_sets)):
            s_j, name_j, sh_j = shingle_sets[j]
            if s_i == s_j or len(sh_j) < 25:
                continue
            inter = len(sh_i & sh_j)
            if inter == 0:
                continue
            jacc = inter / len(sh_i | sh_j)
            if jacc >= 0.26:
                redundant_para_indices.add(i)
                redundant_para_indices.add(j)
                if len(redundant_examples) < 3:
                    redundant_examples.append(
                        f"'{name_i}' <-> '{name_j}' (6-gram Jaccard={jacc:.2f})"
                    )

    n_paras = len(shingle_sets)
    redundancy_rate = (len(redundant_para_indices) / n_paras) if n_paras >= 6 else 0.0
    if n_paras >= 8 and redundancy_rate >= redundancy_fail_threshold:
        findings.append(
            ForensicFinding(
                code="SEVERE_CROSS_SECTION_BOILERPLATE",
                module="artifact_scanner",
                severity="HARD_FAIL",
                message=(
                    f"{len(redundant_para_indices)}/{n_paras} ({redundancy_rate:.0%}) body paragraphs "
                    "repeat near-duplicate 4-gram phrasing across distinct sections."
                ),
                evidence=" | ".join(redundant_examples),
                capped_dimension="communication_clarity_and_reproducibility",
                dimension_cap=3.5,
            )
        )
    elif n_paras >= 8 and (
        redundancy_rate >= redundancy_warn_threshold or len(redundant_examples) >= 3
    ):
        findings.append(
            ForensicFinding(
                code="CROSS_SECTION_REPETITION",
                module="artifact_scanner",
                severity="MAJOR_WARNING",
                message=(
                    f"Detected cross-section paragraph repetition across {len(redundant_para_indices)} "
                    f"paragraphs ({redundancy_rate:.0%})."
                ),
                evidence=" | ".join(redundant_examples),
                capped_dimension="communication_clarity_and_reproducibility",
                dimension_cap=5.8,
            )
        )

    # 5. Confirmatory vs. Exploratory Moderator/Hypothesis Contradiction
    has_confirmatory_hyp = bool(
        re.search(
            r"\b(?:Hypothesis\s+[123]|H1\s*:|confirmatory\s+moderator\s+hypothes[ei]s)\b",
            body_text,
            re.IGNORECASE,
        )
    )
    claims_all_exploratory = bool(
        re.search(
            r"\b(?:all\s+moderator\s+(?:analyses|tests|contrasts)\s+are\s+(?:treated\s+as\s+)?(?:purely\s+|strictly\s+)?exploratory)\b",
            body_text,
            re.IGNORECASE,
        )
    )
    if has_confirmatory_hyp and claims_all_exploratory:
        findings.append(
            ForensicFinding(
                code="CONFIRMATORY_EXPLORATORY_CONTRADICTION",
                module="artifact_scanner",
                severity="MAJOR_WARNING",
                message=(
                    "Manuscript states numbered confirmatory hypotheses while elsewhere "
                    "declaring all moderator analyses exploratory."
                ),
                capped_dimension="communication_clarity_and_reproducibility",
                dimension_cap=5.8,
            )
        )

    metrics = {
        "n_body_paragraphs": n_paras,
        "n_redundant_paragraphs": len(redundant_para_indices),
        "cross_section_redundancy_rate": round(redundancy_rate, 4),
        "n_unverified_self_reports": len(unverified_hits),
        "n_unresolved_placeholders": len(placeholder_hits),
        "n_duplicate_tex_labels": len(dup_tex_labels),
        "confirmatory_exploratory_contradiction": has_confirmatory_hyp and claims_all_exploratory,
    }
    return findings, metrics
