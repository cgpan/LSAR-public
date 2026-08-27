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

from lsar.utils.file_io import _load_credentials
from lsar.utils.llm_client import OpenAIClient

KEY = "DEEPSEEK_API_KEY"


@pytest.fixture(autouse=True)
def _clean_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY, raising=False)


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


def test_finding_nothing_is_warned_about(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Silence here is what turned a missing file into an auth mystery.

    Attach a handler to LSAR's own logger. caplog sees nothing because
    the logger does not propagate to root, and capsys sees nothing
    because its stream handler captured sys.stdout at import time.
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
        file_io._load_credentials(tmp_path / "sub" / "cfg.yaml")
    finally:
        logger.removeHandler(handler)

    assert any("No .env found" in r.getMessage() for r in records)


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
