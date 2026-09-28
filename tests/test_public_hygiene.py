"""Nothing published from this repository may carry a credential or a path.

This exists because it nearly failed. ``.env.example`` is a TRACKED file,
and four live API keys were pasted into it instead of into ``.env``:
MiniMax, Tavily, SerpAPI and Semantic Scholar. The private repo held them
committed. Publishing that file would have leaked all four.

The scan in use at the time was ``sk-[A-Za-z0-9]{16,}``. It could not
match the MiniMax key, whose real form contains hyphens and underscores,
and it could not match the SerpAPI or Semantic Scholar keys, which have
no vendor prefix at all -- they are bare hex and bare base62. Guessing
prefixes does not generalise. What does is shape in context: a
credential-NAMED variable assigned a long value.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_public_paths import (  # noqa: E402
    PATTERNS,
    scan,
    tracked_files,
)

BS = chr(92)


def _labels(text: str) -> set[str]:
    return {label for label, pattern in PATTERNS if pattern.search(text)}


def _origin_url() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


#: Whole-tree and whole-history assertions describe PUBLICATION. The
#: private development repo legitimately tracks the review corpus -- it is
#: the evidence behind the calibration -- and its history still holds the
#: leaked keys, which rotation rather than rewriting is addressing. Gate on
#: the remote: what makes those facts dangerous is that this one is public.
_IS_PUBLIC_MIRROR = "LSAR-public" in _origin_url()

_public_only = pytest.mark.skipif(
    not _IS_PUBLIC_MIRROR,
    reason="whole-tree hygiene applies to the public mirror; this checkout is private",
)


@_public_only
def test_no_tracked_file_carries_a_credential_or_a_path() -> None:
    """The property that actually matters for a public repository."""
    hits = scan(tracked_files(REPO_ROOT), REPO_ROOT)
    rendered = "\n".join(f"  [{lbl}] {p}:{n}: {t}" for lbl, p, n, t in hits)
    assert not hits, f"findings in tracked files:\n{rendered}"


def test_env_example_holds_no_real_values() -> None:
    """The specific file that held four live keys.

    Asserted as a property rather than by pinning the leaked strings:
    writing them here would republish the thing being removed.
    """
    example = REPO_ROOT / ".env.example"
    assert example.exists(), ".env.example should ship so users know what to set"
    hits = scan([example], REPO_ROOT)
    assert not hits, f".env.example carries real values: {hits}"

    text = example.read_text(encoding="utf-8")
    assigned = [
        line for line in text.splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    ]
    assert assigned, ".env.example should list the variables LSAR reads"
    for line in assigned:
        _, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        # Empty, not "your-key-here": .env is made by copying this file,
        # and a placeholder left in an optional key is sent to that
        # service as a credential on every query.
        assert value == "", f"non-empty value: {line}"


#: The four shapes the old scan missed. Values are fabricated -- repeated
#: character runs. Never express a shape by copying a real credential,
#: even truncated: a prefix of a live key is still live key material.
#: They must also avoid the words "fake"/"dummy"/"example", or
#: is_obvious_fixture would filter them and this test would pass on nothing.
_SHAPES = [
    ('MINIMAX_API_KEY= "sk-api-z-AAAABBBBCCCCDDDD_EEEEFFFFGGGG-HHHH"', "hyphen-underscore"),  # audit-allow-path
    ('TAVILY_API_KEY= "tvly-dev-AAAABBBBCCCCDDDDEEEEFFFF"', "vendor-prefix"),  # audit-allow-path
    ('SERPAPI_API_KEY= "0123456789abcdef0123456789abcdef01234567"', "bare-hex"),  # audit-allow-path
    ('SEMANTIC_SCHOLAR_API_KEY= "AAAABBBBCCCCDDDDEEEEFFFFGGGGHHHH"', "bare-base62"),  # audit-allow-path
]


@pytest.mark.parametrize(("line", "shape"), _SHAPES, ids=[s for _, s in _SHAPES])
def test_credential_is_caught_whatever_its_shape(line: str, shape: str) -> None:
    assert _labels(line), f"missed a {shape} credential"


@pytest.mark.parametrize(
    "line",
    [
        "ANTHROPIC_API_KEY=your-key-here",
        "OPENAI_API_KEY=${OPENAI_API_KEY}",
        'api_key = os.environ.get("DEEPSEEK_API_KEY")',
        'MINIMAX_API_KEY = ""',
    ],
    ids=["placeholder", "env-interp", "env-lookup", "empty"],
)
def test_no_false_alarm_on_non_secrets(line: str) -> None:
    """A scanner that flags every .env.example gets switched off, and then
    it is not running on the day a real key lands."""
    assert "credential-assignment" not in _labels(line)


@pytest.mark.parametrize(
    "separator", [BS, BS + BS, "/"], ids=["backslash", "yaml-escaped", "slash"]
)
def test_machine_paths_are_caught_at_every_escaping(separator: str) -> None:
    assert "drive-path" in _labels(f'path: "H:{separator}My Drive{separator}LSAR"')


def test_personal_email_is_caught_but_placeholders_are_not() -> None:
    """A scraper User-Agent used to hardcode the operator's address."""
    assert "personal-email" in _labels("contact: someone@gmail.com")  # audit-allow-path
    assert "personal-email" not in _labels("contact: you@example.com")


def test_scraper_contact_is_configurable_not_hardcoded() -> None:
    """Identifying yourself to an academic index is correct etiquette;
    doing it with a hardcoded personal inbox in a published file is not."""
    src = (REPO_ROOT / "scripts" / "calibration_fetch_aera_open.py").read_text(
        encoding="utf-8"
    )
    assert "LSAR_CONTACT" in src, "contact should come from the environment"


@_public_only
def test_review_corpus_is_not_published() -> None:
    """LSAR reviews other people's published papers and extracts their full
    text. Those extractions are copyrighted work and must never ship."""
    forbidden = ("outputs_minimax_era", "outputs_aborted_j1", "Papers")
    published = {p.relative_to(REPO_ROOT).as_posix() for p in tracked_files(REPO_ROOT)}
    offenders = [f for f in published if any(f.startswith(d) for d in forbidden)]
    assert not offenders, f"review corpus leaked into the release: {offenders[:10]}"

    paper_dumps = [f for f in published if f.endswith("paper.md")]
    assert not paper_dumps, f"extracted paper text in the release: {paper_dumps[:10]}"


@_public_only
def test_git_history_is_clean_of_credentials() -> None:
    """Sanitising the working tree does not unpublish anything.

    A key removed at HEAD is still served by ``git show <older>:file``.
    """
    from scripts.audit_public_paths import CREDENTIAL_LABELS, scan_history

    creds = [h for h in scan_history(REPO_ROOT) if h[0] in CREDENTIAL_LABELS]
    rendered = "\n".join(f"  [{lbl}] {p}:{n}" for lbl, p, n, _ in creds)
    assert not creds, f"credentials reachable in git history:\n{rendered}"


def _run_git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def test_env_itself_is_ignored() -> None:
    """.env holds the real values, so it must never become trackable."""
    out = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "check-ignore", "-v", ".env"],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, ".env is not gitignored"
