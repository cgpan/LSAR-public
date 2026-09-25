"""Credentials must be found regardless of where the config file lives.

load_config looked for .env beside the CONFIG FILE only. Pass --config for
a config kept anywhere other than the project root -- a calibration
variant, a per-experiment override -- and no .env was found, so every key
was silently absent.

What made it expensive was the symptom. The provider answers an empty key
with an authentication error, and DeepSeek phrases it "Authentication
Fails (governor)", which reads like a rate limit on a valid key. The
diagnosis went to quota exhaustion, burst rate limiting, token
throughput, prompt size and concurrency before reaching the missing file
-- while direct probes with an explicitly-loaded .env succeeded every
time and made the provider look healthy, which it was.

So: find the file, and refuse to build a client without a key.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from lsar.utils.credentials import PROVIDER_KEY_ENV
from lsar.utils.file_io import _load_credentials
from lsar.utils.llm_client import OpenAIClient

KEY = "DEEPSEEK_API_KEY"


@pytest.fixture(autouse=True)
def _clean_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # Every provider's key, not just DeepSeek's: with no provider named,
    # any key in the environment silences the no-.env warning, so a
    # developer's own ANTHROPIC_API_KEY would otherwise change results.
    for name in PROVIDER_KEY_ENV.values():
        monkeypatch.delenv(name, raising=False)


def _write_env(directory: Path, value: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ".env").write_text(f"{KEY}={value}\n", encoding="utf-8")


def test_a_env_beside_the_config_is_used(tmp_path: Path) -> None:
    _write_env(tmp_path, "beside-the-config")
    _load_credentials(tmp_path / "config.yaml")
    assert os.environ[KEY] == "beside-the-config"


def test_the_project_root_is_the_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The defect: a config in a subdirectory found no .env at all.

    The project root is faked rather than using the real one. Depending on
    the actual repository having a .env passes in a private checkout and
    fails in a public clone, where its absence is correct -- which is
    exactly how this test failed when the mirror first ran it.
    """
    import lsar.utils.file_io as file_io

    _write_env(tmp_path, "at-the-project-root")
    monkeypatch.setattr(file_io, "get_project_root", lambda: tmp_path)

    subdir = tmp_path / "calibration"
    subdir.mkdir()
    # No .env beside the config; only at the root.
    file_io._load_credentials(subdir / "variant.yaml")
    assert os.environ.get(KEY) == "at-the-project-root"


def test_a_env_beside_the_config_wins_over_the_root(tmp_path: Path) -> None:
    """Per-config environments must still be possible."""
    subdir = tmp_path / "experiment"
    _write_env(subdir, "config-specific")
    _load_credentials(subdir / "variant.yaml")
    assert os.environ[KEY] == "config-specific"


def _no_env_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str | None = None
) -> list:
    """Records _load_credentials logs when there is no .env anywhere.

    Attach a handler to LSAR's own logger. caplog sees nothing because
    LSAR's loggers do not propagate to root.
    """
    import logging

    import lsar.utils.file_io as file_io

    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _Collect()
    logger = logging.getLogger("lsar.file_io")
    logger.addHandler(handler)
    try:
        monkeypatch.setattr(file_io, "get_project_root", lambda: tmp_path / "nowhere")
        file_io._load_credentials(tmp_path / "sub" / "cfg.yaml", provider=provider)
    finally:
        logger.removeHandler(handler)
    return records


def _warnings(records: list) -> list[str]:
    import logging

    return [r.getMessage() for r in records if r.levelno >= logging.WARNING]


def test_finding_nothing_is_warned_about(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Silence here is what turned a missing file into an auth mystery."""
    warnings = _warnings(_no_env_records(tmp_path, monkeypatch))
    assert any("No .env found" in w for w in warnings)


def test_no_env_but_the_key_in_the_environment_is_not_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EDM-ARS loads its own .env and imports LSAR in-process. Warning that
    every call will fail, in the middle of a review that then succeeds,
    sends people chasing nothing."""
    monkeypatch.setenv(KEY, "sk-fake-for-unit-testing-0123456789")
    assert _warnings(_no_env_records(tmp_path, monkeypatch, provider="deepseek")) == []


def test_another_providers_key_does_not_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-fake-for-unit-testing-0123456789")
    warnings = _warnings(_no_env_records(tmp_path, monkeypatch, provider="deepseek"))
    assert any(KEY in w for w in warnings)


def test_a_placeholder_key_still_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(KEY, "your-key-here")
    warnings = _warnings(_no_env_records(tmp_path, monkeypatch, provider="deepseek"))
    assert any("No .env found" in w for w in warnings)


# --- the client must refuse an empty key --------------------------------

def test_an_empty_key_raises_before_any_request() -> None:
    with pytest.raises(ValueError) as excinfo:
        OpenAIClient(
            model="deepseek-v4-pro",
            base_url="https://api.deepseek.com",
            api_key_env=KEY,
        )
    assert KEY in str(excinfo.value)


def test_the_error_names_the_variable_and_the_fix() -> None:
    """A message that does not say what to do sends you to the provider."""
    with pytest.raises(ValueError) as excinfo:
        OpenAIClient(api_key_env=KEY)
    message = str(excinfo.value)
    assert ".env" in message
    assert "authentication error" in message


def test_the_env_example_placeholder_counts_as_no_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An .env copied from the old .env.example holds "your-key-here"."""
    monkeypatch.setenv(KEY, "your-key-here")
    with pytest.raises(ValueError, match=KEY):
        OpenAIClient(api_key_env=KEY)


def test_a_supplied_key_still_builds_a_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(KEY, "sk-fake-for-unit-testing-0123456789")
    client = OpenAIClient(
        model="deepseek-v4-pro",
        base_url="https://api.deepseek.com",
        api_key_env=KEY,
    )
    assert client.model == "deepseek-v4-pro"


def test_an_explicit_key_beats_an_absent_env_var() -> None:
    client = OpenAIClient(api_key="sk-fake-explicit-0123456789", api_key_env=KEY)
    assert client.api_key == "sk-fake-explicit-0123456789"


# --- optional search keys ------------------------------------------------


def test_a_placeholder_search_key_is_not_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    """The old .env.example put "your-key-here" in every optional key, and
    the S2 searcher sent it as x-api-key on every query."""
    from lsar.utils.search_client import SemanticScholarSearcher, WebSearcher

    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "your-key-here")
    monkeypatch.setenv("TAVILY_API_KEY", "your-key-here")
    assert "x-api-key" not in SemanticScholarSearcher().headers
    tavily = WebSearcher(provider="tavily")
    assert tavily.api_key == ""
    assert tavily.search("anything") == []  # skipped, no request made


def test_a_real_search_key_is_still_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    from lsar.utils.search_client import SemanticScholarSearcher

    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "s2-fake-for-unit-testing-0123")
    assert SemanticScholarSearcher().headers["x-api-key"] == "s2-fake-for-unit-testing-0123"


@pytest.mark.parametrize(
    "value", ["your-key-here", "your_api_key", "<your key>", " YOUR-KEY-HERE "]
)
def test_placeholder_shapes(value: str) -> None:
    from lsar.utils.credentials import is_placeholder

    assert is_placeholder(value)


@pytest.mark.parametrize(
    "value", ["sk-fake-for-unit-testing-0123", "tvly-fake", "yourself-not-a-prefix"]
)
def test_real_looking_keys_are_not_placeholders(value: str) -> None:
    from lsar.utils.credentials import is_placeholder

    assert not is_placeholder(value)
