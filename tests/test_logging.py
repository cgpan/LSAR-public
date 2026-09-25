"""LSAR's console output must be quiet-able by a host and safe on any console.

Two defects, both seen from EDM-ARS, which runs LSAR in-process as its
review gate:

- Every module logger had its own stdout handler, its own level and
  ``propagate = False``. The host could not turn LSAR down through the
  logging API or catch it in its own log, and the ``logging:`` block in
  config.yaml was never read. A gated review printed hundreds of INFO
  lines, nearly all of a run's stdout.
- On Windows a redirected stdout is cp1252. A search query or title with
  θ or ≥ made logging print "--- Logging error ---" and a traceback that
  looks like a crash, and the message was lost.
"""

from __future__ import annotations

import ast
import io
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import lsar.utils.logger as lsar_logger

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def restore_lsar_logger():
    """Put the shared ``lsar`` logger back the way the test found it."""
    root = logging.getLogger("lsar")
    level, handlers = root.level, list(root.handlers)
    state = {k: (set(v) if isinstance(v, set) else v) for k, v in lsar_logger._state.items()}
    yield root
    for handler in list(root.handlers):
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    for handler in handlers:
        if handler not in root.handlers:
            root.addHandler(handler)
    root.setLevel(level)
    lsar_logger._state.clear()
    lsar_logger._state.update(state)


def _run(*code: str, **env: str) -> subprocess.CompletedProcess:
    """Run the code parts in a fresh interpreter, where import-time setup
    happens (each part is dedented on its own, then joined)."""
    full_env = {k: v for k, v in os.environ.items()
                if k not in ("LSAR_LOG_LEVEL", "LSAR_QUIET")}
    full_env.update(env)
    full_env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-c", "".join(textwrap.dedent(c) for c in code)],
        cwd=str(REPO_ROOT), env=full_env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=120,
    )


_EMIT = """
    from lsar.utils.logger import get_logger
    log = get_logger("lsar.probe")
    log.info("probe-info")
    log.warning("probe-warning")
"""


# --- one handler, one level ---------------------------------------------


def test_lsar_loggers_share_the_parent_handler() -> None:
    child = lsar_logger.get_logger("lsar.some.module")
    assert child.handlers == []
    assert child.level == logging.NOTSET
    assert child.propagate
    consoles = [h for h in logging.getLogger("lsar").handlers
                if isinstance(h, lsar_logger._ConsoleHandler)]
    assert len(consoles) == 1


def test_default_standalone_output_is_unchanged() -> None:
    result = _run(_EMIT)
    assert "probe-info" in result.stdout
    assert "probe-warning" in result.stdout


def test_lsar_quiet_keeps_only_problems() -> None:
    result = _run(_EMIT, LSAR_QUIET="1")
    assert "probe-info" not in result.stdout
    assert "probe-warning" in result.stdout


def test_lsar_log_level_beats_lsar_quiet() -> None:
    result = _run(_EMIT, LSAR_QUIET="1", LSAR_LOG_LEVEL="INFO")
    assert "probe-info" in result.stdout


def test_a_host_can_quiet_lsar_through_the_logging_api() -> None:
    result = _run("""
        import logging
        import lsar.pipeline  # imports every stage's logger
        logging.getLogger("lsar").setLevel(logging.WARNING)
        from lsar.utils.logger import get_logger
        log = get_logger("lsar.probe")
        log.info("probe-info")
        log.warning("probe-warning")
    """)
    assert result.returncode == 0, result.stderr
    assert "probe-info" not in result.stdout
    assert "probe-warning" in result.stdout


def test_configure_logging_sets_the_level_unless_the_environment_did(
    restore_lsar_logger: logging.Logger, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LSAR_QUIET", raising=False)
    monkeypatch.delenv("LSAR_LOG_LEVEL", raising=False)
    lsar_logger.configure_logging(level="WARNING")
    assert restore_lsar_logger.level == logging.WARNING

    monkeypatch.setenv("LSAR_LOG_LEVEL", "DEBUG")
    lsar_logger.configure_logging(level="ERROR")
    assert restore_lsar_logger.level == logging.DEBUG  # the person's env wins


def test_configure_logging_can_detach_the_console_and_write_a_file(
    restore_lsar_logger: logging.Logger, tmp_path: Path
) -> None:
    log_file = tmp_path / "lsar.log"
    lsar_logger.configure_logging(console=False, log_file=log_file)
    lsar_logger.configure_logging(log_file=log_file)  # same path: no second handler
    assert not any(isinstance(h, lsar_logger._ConsoleHandler)
                   for h in restore_lsar_logger.handlers)
    assert sum(isinstance(h, logging.FileHandler) for h in restore_lsar_logger.handlers) == 1
    restore_lsar_logger.setLevel(logging.INFO)
    lsar_logger.get_logger("lsar.probe").info("to the file θ")
    for handler in restore_lsar_logger.handlers:
        handler.flush()
    assert "to the file θ" in log_file.read_text(encoding="utf-8")


# --- config.yaml's logging block ----------------------------------------


def _config(tmp_path: Path, level: str, log_file: str = "null") -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(f"logging:\n  level: {level}\n  file: {log_file}\n", encoding="utf-8")
    return path


def test_config_level_is_applied(tmp_path: Path) -> None:
    cfg = _config(tmp_path, "WARNING")
    result = _run(f"""
        from pathlib import Path
        from lsar.utils.file_io import load_config
        load_config(Path(r"{cfg}"))
    """, _EMIT)
    assert result.returncode == 0, result.stderr
    assert "probe-info" not in result.stdout
    assert "probe-warning" in result.stdout


def test_config_level_does_not_undo_the_environment(tmp_path: Path) -> None:
    cfg = _config(tmp_path, "INFO")
    result = _run(f"""
        from pathlib import Path
        from lsar.utils.file_io import load_config
        load_config(Path(r"{cfg}"))
    """, _EMIT, LSAR_QUIET="1")
    assert "probe-info" not in result.stdout


def test_config_level_does_not_undo_a_host(tmp_path: Path) -> None:
    """EDM-ARS builds a new pipeline -- and so loads the config again --
    for every review sample. The shipped config says INFO."""
    cfg = _config(tmp_path, "INFO")
    result = _run(f"""
        import logging
        from pathlib import Path
        import lsar.pipeline
        logging.getLogger("lsar").setLevel(logging.WARNING)
        from lsar.utils.file_io import load_config
        load_config(Path(r"{cfg}"))
    """, _EMIT)
    assert result.returncode == 0, result.stderr
    assert "probe-info" not in result.stdout


def test_a_level_set_before_the_first_import_is_kept(tmp_path: Path) -> None:
    """The README's advice, followed before importing LSAR: the level was
    overwritten with INFO at import, and config.yaml's INFO then counted
    as LSAR's own setting."""
    cfg = _config(tmp_path, "INFO")
    result = _run(f"""
        import logging
        logging.getLogger("lsar").setLevel(logging.WARNING)
        from pathlib import Path
        import lsar.pipeline
        assert logging.getLogger("lsar").level == logging.WARNING, "import"
        from lsar.utils.file_io import load_config
        load_config(Path(r"{cfg}"))
        assert logging.getLogger("lsar").level == logging.WARNING, "config"
    """, _EMIT)
    assert result.returncode == 0, result.stderr
    assert "probe-info" not in result.stdout
    assert "probe-warning" in result.stdout


def test_the_environment_still_beats_a_level_set_before_import() -> None:
    result = _run("""
        import logging
        logging.getLogger("lsar").setLevel(logging.WARNING)
    """, _EMIT, LSAR_LOG_LEVEL="INFO")
    assert result.returncode == 0, result.stderr
    assert "probe-info" in result.stdout


def test_lsar_quiet_set_after_the_first_import_applies_to_the_next_pipeline(
    tmp_path: Path,
) -> None:
    """A host may import LSAR once (a pre-flight check) before deciding
    to quiet it; the next config load must pick the variable up."""
    cfg = _config(tmp_path, "INFO")
    result = _run(f"""
        import os
        from pathlib import Path
        import lsar.pipeline
        os.environ["LSAR_QUIET"] = "1"
        from lsar.utils.file_io import load_config
        load_config(Path(r"{cfg}"))
    """, _EMIT)
    assert result.returncode == 0, result.stderr
    assert "probe-info" not in result.stdout
    assert "probe-warning" in result.stdout


def test_config_file_is_written_relative_to_the_config(tmp_path: Path) -> None:
    cfg = _config(tmp_path, "INFO", log_file="logs/lsar.log")
    result = _run(f"""
        from pathlib import Path
        from lsar.utils.file_io import load_config
        load_config(Path(r"{cfg}"))
    """, _EMIT)
    assert result.returncode == 0, result.stderr
    written = (tmp_path / "logs" / "lsar.log").read_text(encoding="utf-8")
    assert "probe-info" in written


# --- encoding -----------------------------------------------------------


def test_unencodable_characters_do_not_become_logging_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = io.BytesIO()
    console = io.TextIOWrapper(raw, encoding="cp1252", newline="\n")
    monkeypatch.setattr(sys, "stdout", console)

    def _fail(self, record):  # noqa: ANN001
        raise AssertionError("logging reported an error instead of writing")

    monkeypatch.setattr(logging.Handler, "handleError", _fail)

    handler = lsar_logger._ConsoleHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    record = logging.LogRecord("lsar.t", logging.INFO, __file__, 1,
                               "query: %s", ("IRT θ ≥ 0 — DIF",), None)
    handler.emit(record)
    console.flush()
    written = raw.getvalue().decode("cp1252")
    assert "IRT \\u03b8 \\u2265 0 — DIF" in written


def test_log_format_strings_are_ascii() -> None:
    """The format string is ours; only the data should ever need escaping."""
    offenders = []
    for path in (REPO_ROOT / "lsar").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in {"debug", "info", "warning", "error",
                                           "exception", "critical"}
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "logger" and node.args):
                continue
            for sub in ast.walk(node.args[0]):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) \
                        and not sub.value.isascii():
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert not offenders, offenders
