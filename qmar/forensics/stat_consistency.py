"""Internal Statistical, Table & PRISMA Arithmetic Consistency Auditor (`stat_consistency.py`).

Operates directly on extracted PDF text (plus optional bundle JSONs when present) at
`$0.00` LLM cost, catching fabricated or inconsistent statistics across both human/external
AI PDFs and automated research bundles. Numbers spread over table columns are not read. If
most reported statistics cannot be recalculated, that is reported as `NOT_CHECKED`:
  1. Test-statistic vs. p-value recalculation (`t`, `F`, `z`, `chi2`) via `scipy.stats`.
  2. Point-estimate, SE, and 95% CI containment, symmetry (linear or log-ratio), and
     critical-value plausibility. An interval that excludes its own estimate is a `HARD_FAIL` in the
     abstract or if there are several; a single one elsewhere is a warning for the referees.
  3. PRISMA 2020 stage arithmetic conservation and fake-search contradictions on
     declared secondary table reanalyses.
  4. Abstract-vs-Body numeric parity on primary estimates and sample sizes (`N, K, M`).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from scipy import stats

from qmar.models import ForensicFinding

_MINUS_CHARS = "\u2212\u2013\u2014"


def _norm_num_str(s: str) -> str:
    out = s.strip()
    for ch in _MINUS_CHARS:
        out = out.replace(ch, "-")
    out = out.replace(",", "")
    if out.startswith("."):
        out = "0" + out
    elif out.startswith("-."):
        out = "-0" + out[1:]
    return out


def _parse_float(s: str) -> float | None:
    try:
        v = float(_norm_num_str(s))
        return v if math.isfinite(v) else None
    except ValueError:
        return None


_NUM = r"[-+\u2212\u2013]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"

# Inline APA/medical test tuples:
# e.g., t(14.53) = 3.79, p = .0019 | F(2, 14.1) = 4.12, p = .039 | z = -2.45, p = .014
_T_TUPLE_RE = re.compile(
    rf"\bt\s*\(\s*(?P<df>{_NUM})\s*\)\s*=\s*(?P<stat>{_NUM})\s*[,;(]\s*p\s*(?P<op>[=<>≤≥])\s*(?P<p>{_NUM})",
    re.IGNORECASE,
)
_F_TUPLE_RE = re.compile(
    rf"\bF\s*\(\s*(?P<df1>{_NUM})\s*,\s*(?P<df2>{_NUM})\s*\)\s*=\s*(?P<stat>{_NUM})\s*[,;(]\s*p\s*(?P<op>[=<>≤≥])\s*(?P<p>{_NUM})",
    re.IGNORECASE,
)
_Z_TUPLE_RE = re.compile(
    rf"\bz\s*=\s*(?P<stat>{_NUM})\s*[,;(]\s*p\s*(?P<op>[=<>≤≥])\s*(?P<p>{_NUM})",
    re.IGNORECASE,
)
_CHI2_TUPLE_RE = re.compile(
    rf"(?:\bchi(?:-?square|\^2|2)|\u03c7\^?2?)\s*\(\s*(?:df\s*=\s*)?(?P<df>{_NUM})(?:\s*,\s*N\s*=\s*{_NUM})?\s*\)\s*=\s*(?P<stat>{_NUM})\s*[,;(]\s*p\s*(?P<op>[=<>≤≥])\s*(?P<p>{_NUM})",
    re.IGNORECASE,
)

# Estimate, then 95% CI [L, U], with only other statistics or plain words between them:
# e.g., g = 0.368, SE = 0.097, 95% CI [0.160, 0.575] or beta = -0.24 (95% CI [-0.41, -0.07]).
# Upper and lower case differ on purpose: `r` is a correlation, `R = 1,900` a number of replications.
_LETTER = r"[A-Za-z\u00b5\u0391-\u03c9]"
_ESTIMATE = (
    r"(?:g|d|r|beta|\u03b2|OR|RR|HR|ATE|ATT|[Ee]stimate|[Mm]ean|[Dd]iff"
    # any letter with a hat, which LaTeX puts beside it, and its subscript: `\u00b5 \u02c6PEESE`, `\u03b2 [\u02c6] 0`
    rf"|(?:\u02c6\s*{_LETTER}|{_LETTER}\s*(?:\u02c6|\[\u02c6\]))(?:\s?[A-Za-z0-9-]{{1,9}}|\s?\([^()\n]{{1,8}}\))?)"
)
_EST_CI_RE = re.compile(
    rf"(?<!\w)(?P<label>{_ESTIMATE}|z)\s*=\s*(?P<est>{_NUM})"
    # a line may end after a comma, bracket or equals sign, or before a sign as in `p < .001`
    # (double-spaced manuscripts)
    rf"(?P<between>(?:(?!(?<!\w){_ESTIMATE}\s*=)"
    rf"(?:[^.\n;{{}}]|\.(?=\d)|(?<=[,(= ])\n+(?!\n)|(?<![,(= \n])\n+(?=[<>=\u2264\u2265]))){{0,160}}?)"
    rf"\b95\s?%\s*(?i:CI)\s*[:=]?\s*[\[\(]\s*(?P<lo>{_NUM})\s*(?:,|to|;)\s*(?P<hi>{_NUM})\s*[\]\)]"
)
# Statistics that may stand between an estimate and its interval, such as `SE_CR2 = 0.10, p = .002`.
_COMPANION_RE = re.compile(
    rf"\b(?P<name>SE|SD|df|t|z|p|k|n|N|K|M)\b\s*(?:[A-Za-z0-9]{{1,8}}\s*)?(?:\(\s*{_NUM}\s*\)\s*)?"
    rf"[=<>\u2264\u2265]\s*(?P<value>{_NUM})"
)
# Reported intervals and p-values, whether or not they can be recalculated. Asking for a comma or
# bracket before `p` leaves out table notes such as `* p < .05. ** p < .01.`
_REPORTED_RE = re.compile(
    rf"\bCI\b[^\[(\n]{{0,12}}[\[(]\s*{_NUM}\s*(?:,|to|;|\u2013)\s*{_NUM}\s*[\])]"
    rf"|[,;(]\s*p\s*[=<>\u2264\u2265]\s*{_NUM}"
)
#: The audit counts as not run when it recalculated less than this share of the reported statistics,
#: unless the text reports only a few of them.
MIN_RECALCULATED_SHARE: float = 0.2
MIN_REPORTED_STATISTICS: int = 5


def _plain_statistics(text: str) -> str:
    """Undo Markdown emphasis, superscripts and LaTeX spacing so that statistics can be read.

    APA style sets test letters in italics, which PDF conversion renders as `_t_ (38) = 2.10,
    _p_ = .04` or `_\u03c7_ [2] (4) = 20.18`. LaTeX also takes decimal points and minus signs from an
    italic font, so `g = 0.37, p < .001` arrives as `_g_ = 0 _._ 37, _p < ._ 001`. The underscores
    count as letters in a regular expression, so without this step the audit silently skipped
    every italic statistic and every LaTeX paper.
    """
    out = re.sub(r"(?<=\d)[ \t]*_\._[ \t]*(?=\d)", ".", text or "")
    out = re.sub(r"_?\._[ \t]+(?=\d)", ".", out)
    out = re.sub(r"([=<>\u2264\u2265][ \t]*)\.[ \t]+(?=\d{2})", r"\1.", out)
    out = re.sub(r"(?<![A-Za-z0-9*_])[*_]{1,3}(?=\S)", "", out)
    out = re.sub(r"(?<=\S)[*_]{1,3}(?![A-Za-z0-9])", "", out)
    out = re.sub(r"([=<>\u2264\u2265(\[,;][ \t]*)([\u2212\u2013-])[ \t]+(?=\.?\d)", r"\1\2", out)
    return re.sub(r"\u03c7\s*(?:\u00b2|\[\s*2\s*\]|\^\s*\{?2\}?)", "\u03c72", out)


def _join_wrapped_lines(text: str) -> str:
    """Join lines that a PDF only wrapped, leaving paragraphs, headings, lists and tables alone."""
    return re.sub(r"(?<![\n|])\n(?![\n|#>]|[-*\u2022] )", " ", text)


def _lost_minus_sign_explains(est: float, lo: float, hi: float) -> bool:
    """Would restoring minus signs turn this into an ordinary interval centred on the estimate?

    PDF text often drops the minus glyph (`[\u22120.32, 0.23]` becomes `[0.32, 0.23]`). Only a repair that
    is symmetric within rounding counts, so an interval that is simply wrong is still reported as one.
    """
    for s_est in (1, -1):
        for s_lo in (1, -1):
            for s_hi in (1, -1):
                e, a, b = s_est * est, s_lo * lo, s_hi * hi
                half = 0.5 * (b - a)
                if half > 0 and abs(e - 0.5 * (a + b)) <= 0.05 * half + 0.0051:
                    return True
    return False


def _check_p_consistency(
    kind: str,
    raw_match: str,
    p_calc_two_sided: float,
    op: str,
    p_rep: float,
    p_str: str,
) -> tuple[str | None, str]:
    """Compare reported p-value against recalculated two-sided (and one-sided) p-value.

    Returns (None | 'WARN' | 'DECISION_INVERSION', diagnostic_message).
    """
    if not (0.0 <= p_rep <= 1.0) or not math.isfinite(p_calc_two_sided):
        return ("DECISION_INVERSION", f"Invalid reported p={p_rep} in `{raw_match}`")

    norm_op = op.replace("≤", "<").replace("≥", ">")
    decimals = len(p_str.split(".")[1]) if "." in p_str else 2
    round_unit = 0.5 * (10 ** (-max(2, min(decimals, 5))))

    # Decision-inversion check around alpha = .05
    p_one_sided = 0.5 * p_calc_two_sided
    if norm_op == "<" and p_rep <= 0.05 or (norm_op == "=" and p_rep < 0.048):
        # Claimed statistically significant at .05
        if p_calc_two_sided > 0.105 and p_one_sided > 0.055:
            return (
                "DECISION_INVERSION",
                f"{kind} decision inversion in `{raw_match.strip()}`: reported significant "
                f"(p {op} {p_rep}), but recalculated two-sided p={p_calc_two_sided:.4f}.",
            )
    if (norm_op == ">" and p_rep >= 0.05) or (norm_op == "=" and p_rep > 0.12):
        if p_calc_two_sided < 0.008:
            return (
                "DECISION_INVERSION",
                f"{kind} decision inversion in `{raw_match.strip()}`: reported non-significant "
                f"(p {op} {p_rep}), but recalculated two-sided p={p_calc_two_sided:.4f}.",
            )

    if norm_op == "=":
        diff_two = abs(p_calc_two_sided - p_rep)
        diff_one = abs(p_one_sided - p_rep)
        tol = max(0.025, 3.0 * round_unit)
        if min(diff_two, diff_one) > tol:
            return (
                "WARN",
                f"{kind} p-value arithmetic drift in `{raw_match.strip()}`: "
                f"reported p={p_rep}, recalculated two-sided p={p_calc_two_sided:.4f}.",
            )
    return (None, "")


#: Abstracts end within the first 5,000 characters in all journals of the calibration set.
_FRONT_PART_LENGTH = 5000
_INTRODUCTION_RE = re.compile(
    r"^(?:#{1,4}[ \t]*)?[*_]{0,3}(?:(?:\d+|I)\.?[ \t]+)?Introduction[*_]{0,3}[:.]?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)


#: A structured abstract can have an `Introduction` of its own. Its results follow soon.
_RESULTS_RE = re.compile(
    r"^[#*_ \t]*(?:\d+\.?[ \t]+)?(?:Main[ \t]+)?(?:Results?|Findings|Conclusions?)\b",
    re.IGNORECASE | re.MULTILINE,
)
_LONGEST_ABSTRACT = 2500


def _end_of_front_part(text: str) -> int:
    """Where the part with the abstract ends. Many journals print no heading above the abstract, so
    everything before the introduction counts, also after long cover pages."""
    starts = [
        m.start()
        for m in _INTRODUCTION_RE.finditer(text[: 3 * _FRONT_PART_LENGTH])
        if not _RESULTS_RE.search(text, m.end(), m.end() + _LONGEST_ABSTRACT)
    ]
    early = [x for x in starts if x < _FRONT_PART_LENGTH]
    return early[-1] if early else starts[0] if starts else _FRONT_PART_LENGTH


def _interval_numbers(m: re.Match[str]) -> tuple[float | None, ...]:
    return tuple(_parse_float(m.group(g)) for g in ("est", "lo", "hi"))


def audit_statistical_consistency(
    markdown_text: str,
    *,
    abstract: str = "",
    bundle_dir: Path | None = None,
) -> tuple[list[ForensicFinding], dict[str, Any]]:
    """Run deterministic internal statistical, CI, and PRISMA arithmetic checks."""
    findings: list[ForensicFinding] = []
    raw_text = markdown_text or ""  # keeps the heading markers that section lookups rely on
    text = _join_wrapped_lines(_plain_statistics(raw_text))

    n_tests_checked = 0
    decision_inversions: list[str] = []
    p_warnings: list[str] = []

    # 1. t-tests
    for m in _T_TUPLE_RE.finditer(text):
        df = _parse_float(m.group("df"))
        t_val = _parse_float(m.group("stat"))
        p_rep = _parse_float(m.group("p"))
        if df is None or t_val is None or p_rep is None or df <= 0.05:
            continue
        n_tests_checked += 1
        p_calc = float(2.0 * stats.t.sf(abs(t_val), df))
        sev, msg = _check_p_consistency(
            f"t({df:g})", m.group(0), p_calc, m.group("op"), p_rep, _norm_num_str(m.group("p"))
        )
        if sev == "DECISION_INVERSION":
            decision_inversions.append(msg)
        elif sev == "WARN":
            p_warnings.append(msg)

    # 2. F-tests
    for m in _F_TUPLE_RE.finditer(text):
        df1 = _parse_float(m.group("df1"))
        df2 = _parse_float(m.group("df2"))
        f_val = _parse_float(m.group("stat"))
        p_rep = _parse_float(m.group("p"))
        if df1 is None or df2 is None or f_val is None or p_rep is None:
            continue
        if df1 <= 0.05 or df2 <= 0.05 or f_val < 0:
            continue
        n_tests_checked += 1
        p_calc = float(stats.f.sf(f_val, df1, df2))
        sev, msg = _check_p_consistency(
            f"F({df1:g},{df2:g})",
            m.group(0),
            p_calc,
            m.group("op"),
            p_rep,
            _norm_num_str(m.group("p")),
        )
        if sev == "DECISION_INVERSION":
            decision_inversions.append(msg)
        elif sev == "WARN":
            p_warnings.append(msg)

    # 3. z-tests
    for m in _Z_TUPLE_RE.finditer(text):
        z_val = _parse_float(m.group("stat"))
        p_rep = _parse_float(m.group("p"))
        if z_val is None or p_rep is None:
            continue
        n_tests_checked += 1
        p_calc = float(2.0 * stats.norm.sf(abs(z_val)))
        sev, msg = _check_p_consistency(
            "z", m.group(0), p_calc, m.group("op"), p_rep, _norm_num_str(m.group("p"))
        )
        if sev == "DECISION_INVERSION":
            decision_inversions.append(msg)
        elif sev == "WARN":
            p_warnings.append(msg)

    # 4. chi2-tests
    for m in _CHI2_TUPLE_RE.finditer(text):
        df = _parse_float(m.group("df"))
        c_val = _parse_float(m.group("stat"))
        p_rep = _parse_float(m.group("p"))
        if df is None or c_val is None or p_rep is None or df <= 0 or c_val < 0:
            continue
        n_tests_checked += 1
        p_calc = float(stats.chi2.sf(c_val, df))
        sev, msg = _check_p_consistency(
            f"chi2({df:g})",
            m.group(0),
            p_calc,
            m.group("op"),
            p_rep,
            _norm_num_str(m.group("p")),
        )
        if sev == "DECISION_INVERSION":
            decision_inversions.append(msg)
        elif sev == "WARN":
            p_warnings.append(msg)

    if len(decision_inversions) >= 2:
        findings.append(
            ForensicFinding(
                code="STAT_DECISION_INVERSION",
                module="stat_consistency",
                severity="HARD_FAIL",
                message=(
                    f"Detected {len(decision_inversions)} statistical significance decision "
                    "inversions between reported test statistics and p-values."
                ),
                evidence=" | ".join(decision_inversions[:3]),
                capped_dimension="empirical_or_synthesis_rigor",
                dimension_cap=3.0,
            )
        )
    elif len(decision_inversions) == 1:
        findings.append(
            ForensicFinding(
                code="STAT_SINGLE_DECISION_MISMATCH",
                module="stat_consistency",
                severity="MAJOR_WARNING",
                message="Detected a test-statistic vs. p-value significance contradiction.",
                evidence=decision_inversions[0],
                capped_dimension="empirical_or_synthesis_rigor",
                dimension_cap=5.0,
            )
        )
    if p_warnings:
        findings.append(
            ForensicFinding(
                code="STAT_PVALUE_DRIFT",
                module="stat_consistency",
                severity="MAJOR_WARNING",
                message=f"Detected {len(p_warnings)} recalculated p-value discrepancies.",
                evidence=" | ".join(p_warnings[:3]),
            )
        )

    # 5. Point-Estimate, SE & 95% CI Consistency
    n_cis_checked = 0
    ci_exclusions: list[str] = []
    impossible: set[tuple[float | None, ...]] = set()  # one misprint can be printed twice
    in_abstract = False
    front_end = _end_of_front_part(text)
    lost_minus: list[str] = []
    se_mismatches: list[str] = []
    for m in _EST_CI_RE.finditer(text):
        label = m.group("label").upper()
        est = _parse_float(m.group("est"))
        lo = _parse_float(m.group("lo"))
        hi = _parse_float(m.group("hi"))
        if est is None or lo is None or hi is None:
            continue
        between = m.group("between")
        if "." in _COMPANION_RE.sub("", between):
            continue  # an unknown number stands in between, so the interval may belong to that one
        if label == "Z" and not lo <= est <= hi:
            continue  # a test statistic (`z = 3.51, 95% CI [0.19, 0.65]`), not the estimate
        se = next(
            (
                _parse_float(c.group("value"))
                for c in _COMPANION_RE.finditer(between)
                if c.group("name") == "SE"
            ),
            None,
        )
        n_cis_checked += 1
        if lo > hi + 1e-6 or est < lo - 0.015 or est > hi + 0.015:
            if label not in {"OR", "RR", "HR"} and _lost_minus_sign_explains(est, lo, hi):
                lost_minus.append(m.group(0).strip())
            else:
                ci_exclusions.append(m.group(0).strip())
                impossible.add(_interval_numbers(m))
                in_abstract = in_abstract or m.start() < front_end
            continue
        if se is not None and se > 1e-6 and label not in {"OR", "RR", "HR"}:
            half_width = 0.5 * (hi - lo)
            crit_ratio = half_width / se
            # Plausible 95% critical multiplier: z=1.96 down to ~1.64 (one-sided) up to t(df=1)=12.71
            if crit_ratio < 1.45 or crit_ratio > 14.5:
                se_mismatches.append(
                    f"`{m.group(0).strip()}` has implied t_crit=(U-L)/(2*SE)={crit_ratio:.2f}"
                )

    # One impossible interval is usually a misprint, and published articles have them too. It
    # rejects a paper only in the abstract, where the main results stand, or together with others.
    for m in _EST_CI_RE.finditer(_join_wrapped_lines(_plain_statistics(abstract))):
        in_abstract = in_abstract or _interval_numbers(m) in impossible
    if len(impossible) == 1 and not in_abstract:
        findings.append(
            ForensicFinding(
                code="CI_SINGLE_MISMATCH",
                module="stat_consistency",
                severity="MAJOR_WARNING",
                message=(
                    "One confidence interval excludes its own reported point estimate or inverts "
                    "its bounds. Check whether it is a misprint and whether a main result depends on it."
                ),
                evidence=ci_exclusions[0],
                capped_dimension="empirical_or_synthesis_rigor",
                dimension_cap=5.0,
            )
        )
    elif ci_exclusions:
        findings.append(
            ForensicFinding(
                code="CI_EXCLUDES_POINT_ESTIMATE",
                module="stat_consistency",
                severity="HARD_FAIL",
                message=(
                    f"Detected {len(ci_exclusions)} confidence interval(s) that exclude their "
                    "own reported point estimate or invert lower/upper bounds."
                ),
                evidence=" | ".join(ci_exclusions[:3]),
                capped_dimension="empirical_or_synthesis_rigor",
                dimension_cap=2.5,
            )
        )
    if lost_minus:
        findings.append(
            ForensicFinding(
                code="CI_SIGN_UNCLEAR",
                module="stat_consistency",
                severity="MAJOR_WARNING",
                message=(
                    f"{len(lost_minus)} confidence interval(s) fit their estimate only if a minus "
                    "sign is missing. It may have been lost in the PDF text or misprinted: check by eye."
                ),
                evidence=" | ".join(lost_minus[:3]),
            )
        )
    if se_mismatches:
        findings.append(
            ForensicFinding(
                code="CI_SE_WIDTH_INCONSISTENT",
                module="stat_consistency",
                severity="MAJOR_WARNING",
                message=f"Detected {len(se_mismatches)} 95% CI width vs. SE inconsistency(ies).",
                evidence=" | ".join(se_mismatches[:3]),
                capped_dimension="empirical_or_synthesis_rigor",
                dimension_cap=5.0,
            )
        )

    # 6. PRISMA 2020 Flow Arithmetic & Secondary-Reanalysis Contradiction
    is_secondary_reanalysis = bool(
        re.search(
            r"\b(?:no\s+(?:de\s+novo\s+)?(?:database|literature)\s+search\s+was\s+conducted|"
            r"secondary\s+reanalysis\s+of\s+(?:a\s+)?curated\s+table|"
            r"without\s+de\s+novo\s+screening)\b",
            text,
            re.IGNORECASE,
        )
    )
    if bundle_dir is not None and (bundle_dir / "prisma_flow.json").is_file():
        try:
            pf = json.loads((bundle_dir / "prisma_flow.json").read_text(encoding="utf-8"))
            ident = int(pf.get("records_identified_total", pf.get("databases_identified", 0)) or 0)
            dups = int(pf.get("duplicates_removed", 0) or 0)
            scr = int(pf.get("records_screened", 0) or 0)
            excl_ta = int(pf.get("records_excluded_title_abstract", 0) or 0)
            ft = int(
                pf.get("full_text_assessed", pf.get("reports_assessed_for_eligibility", 0)) or 0
            )
            if ident > 0 and scr > 0 and (ident - dups) != scr:
                findings.append(
                    ForensicFinding(
                        code="PRISMA_ARITHMETIC_VIOLATION",
                        module="stat_consistency",
                        severity="HARD_FAIL",
                        message=(
                            f"PRISMA flow conservation violated: identified ({ident}) - "
                            f"duplicates ({dups}) != screened ({scr})."
                        ),
                        capped_dimension="prisma_mars_transparency_and_coding_provenance",
                        dimension_cap=3.0,
                    )
                )
            elif scr > 0 and ft > 0 and (scr - excl_ta) != ft:
                findings.append(
                    ForensicFinding(
                        code="PRISMA_ARITHMETIC_VIOLATION",
                        module="stat_consistency",
                        severity="HARD_FAIL",
                        message=(
                            f"PRISMA flow conservation violated: screened ({scr}) - "
                            f"excluded_title_abs ({excl_ta}) != full_text_assessed ({ft})."
                        ),
                        capped_dimension="prisma_mars_transparency_and_coding_provenance",
                        dimension_cap=3.0,
                    )
                )
            db_ident = int(pf.get("databases_identified", 0) or 0)
            if is_secondary_reanalysis and db_ident > 0:
                findings.append(
                    ForensicFinding(
                        code="PRISMA_SECONDARY_REANALYSIS_CONTRADICTION",
                        module="stat_consistency",
                        severity="MAJOR_WARNING",
                        message=(
                            f"Prose declares no database search (secondary reanalysis), "
                            f"but prisma_flow.json records databases_identified={db_ident}."
                        ),
                        capped_dimension="prisma_mars_transparency_and_coding_provenance",
                        dimension_cap=5.5,
                    )
                )
        except (OSError, ValueError, TypeError):
            pass

    # Prose-level PRISMA conservation check (for external non-QMARS synthesis PDFs)
    pr_m = re.search(
        r"identified\s+(?P<ident>\d[\d,]*)\s+records[^.]{0,140}?"
        r"removed?\s+(?P<dups>\d[\d,]*)\s+duplicates?[^.]{0,140}?"
        r"screen(?:ed|ing)\s+(?P<scr>\d[\d,]*)",
        text,
        re.IGNORECASE,
    )
    if pr_m:
        ident = int(pr_m.group("ident").replace(",", ""))
        dups = int(pr_m.group("dups").replace(",", ""))
        scr = int(pr_m.group("scr").replace(",", ""))
        if (ident - dups) != scr:
            findings.append(
                ForensicFinding(
                    code="PRISMA_PROSE_ARITHMETIC_VIOLATION",
                    module="stat_consistency",
                    severity="HARD_FAIL",
                    message=(
                        f"In-text PRISMA arithmetic mismatch: {ident} identified - "
                        f"{dups} duplicates != {scr} screened."
                    ),
                    evidence=pr_m.group(0)[:200],
                    capped_dimension="prisma_mars_transparency_and_coding_provenance",
                    dimension_cap=3.0,
                )
            )

    # 7. Abstract-vs-Body Primary Point-Estimate Check
    abs_mismatch = 0
    if abstract:
        # Exclude the Abstract section itself when searching body/tables
        abs_hdr = re.search(
            r"^(?:#{1,3}\s*)?\*{0,2}Abstract\*{0,2}[:.]?\s*$",
            raw_text,
            re.IGNORECASE | re.MULTILINE,
        )
        if abs_hdr:
            after_hdr = raw_text[abs_hdr.end() :]
            next_sec = re.search(
                r"\n(?:#{1,3}\s+\S|\*{2}(?:\d+\.?\s+)?[A-Z][^*\n]{2,70}\*{2})",
                after_hdr,
            )
            body_after_abs = after_hdr[next_sec.start() :] if next_sec else after_hdr
        elif abstract[:30] in raw_text:
            body_after_abs = raw_text[raw_text.find(abstract[:30]) + len(abstract) :]
        else:
            body_after_abs = raw_text
        body_after_abs = _plain_statistics(body_after_abs)
        for am in re.finditer(
            rf"\b(?P<lbl>g|d|r|OR|RR|HR|ATE|ATT)\s*=\s*(?P<val>{_NUM})",
            _plain_statistics(abstract),
        ):
            raw_val = _norm_num_str(am.group("val"))
            fval = _parse_float(raw_val)
            if fval is None or "." not in raw_val or len(raw_val.split(".")[1]) < 2:
                continue
            # Check if exact value or 2-decimal rounded equivalent appears in body
            rounded_2 = f"{fval:.2f}".lstrip("0") if 0 < abs(fval) < 1 else f"{fval:.2f}"
            if (
                raw_val not in body_after_abs
                and f"{fval:.2f}" not in body_after_abs
                and rounded_2 not in body_after_abs
            ):
                abs_mismatch += 1
                findings.append(
                    ForensicFinding(
                        code="ABSTRACT_BODY_ESTIMATE_MISMATCH",
                        module="stat_consistency",
                        severity="MAJOR_WARNING",
                        message=(
                            f"Abstract reports primary estimate `{am.group(0)}`, "
                            "which does not appear in the manuscript body or tables."
                        ),
                        evidence=am.group(0),
                        capped_dimension="communication_clarity_and_reproducibility",
                        dimension_cap=5.0,
                    )
                )

    n_recalculated = n_tests_checked + n_cis_checked
    n_reported = max(n_recalculated, sum(1 for _ in _REPORTED_RE.finditer(text)))
    if (
        n_reported >= MIN_REPORTED_STATISTICS
        and n_recalculated < MIN_RECALCULATED_SHARE * n_reported
    ):
        findings.append(
            ForensicFinding(
                code="STATISTICS_NOT_RECALCULATED",
                module="stat_consistency",
                severity="NOT_CHECKED",
                message=(
                    f"Only {n_recalculated} of about {n_reported} reported p-values and confidence "
                    "intervals came with enough detail to be recalculated."
                ),
            )
        )

    metrics = {
        "n_statistics_reported": n_reported,
        "n_test_tuples_audited": n_tests_checked,
        "n_decision_inversions": len(decision_inversions),
        "n_pvalue_warnings": len(p_warnings),
        "n_confidence_intervals_audited": n_cis_checked,
        "n_ci_exclusions": len(ci_exclusions),
        "n_abstract_body_mismatches": abs_mismatch,
    }
    return findings, metrics
