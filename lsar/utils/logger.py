"""Structured logging setup for LSAR.

Every LSAR logger is a child of one ``lsar`` logger, which owns the
single console handler. That used to be one stdout handler per module,
each with its own level and ``propagate = False``, so a host that runs
LSAR in-process (EDM-ARS's review gate) could neither quiet it nor catch
it: hundreds of INFO lines per review went to stdout, and none reached
the host's log.

The level is decided in this order, first match wins:

1. ``LSAR_LOG_LEVEL`` (DEBUG, INFO, WARNING, ERROR); the CLIs' ``-v``
   sets it to DEBUG.
2. ``LSAR_QUIET`` set to 1/true/yes/on, which means WARNING.
3. A host's own choice: :func:`configure_logging` with a level, or
   ``logging.getLogger("lsar").setLevel(...)``.
4. ``logging.level`` in config.yaml (applied by ``load_config``).
5. INFO, as before.

The environment wins over the host so a person can always get the
detail back without editing the host's code.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional, Union

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_initialized_loggers: set[str] = set()

#: The logger every ``lsar.*`` logger propagates to.
ROOT_LOGGER = "lsar"

_TRUE = {"1", "true", "yes", "on"}

# Module state for the ``lsar`` logger. ``applied_level`` is the level
# this module last set, so a level the host set directly through the
# logging API can be told apart from ours and left alone.
_state: dict = {
    "installed": False,
    "applied_level": None,
    "host_level": False,
    "file_paths": set(),
}


class _ConsoleHandler(logging.StreamHandler):
    """A stdout handler that never fails on a character the console lacks.

    On Windows a redirected or piped stdout is usually cp1252. A search
    query or paper title containing θ or ≥ (common in psychometrics)
    raised UnicodeEncodeError inside logging, which printed "--- Logging
    error ---" and a traceback that reads like a crash, and dropped the
    message. Such characters are now written as backslash escapes.

    It writes to whatever ``sys.stdout`` is when a record is emitted, not
    the object that existed at import, so a host that redirects stdout
    captures LSAR's output too.
    """

    def __init__(self) -> None:
        super().__init__(sys.stdout)

    @property  # type: ignore[override]
    def stream(self):  # noqa: ANN201 - a text stream or None
        return sys.stdout

    @stream.setter
    def stream(self, value) -> None:  # noqa: ANN001 - always the live sys.stdout
        pass

    def emit(self, record: logging.LogRecord) -> None:
        try:
            stream = self.stream
            if stream is None:  # pythonw and similar: no console at all
                return
            msg = self.format(record) + self.terminator
            try:
                stream.write(msg)
            except UnicodeEncodeError:
                encoding = getattr(stream, "encoding", None) or "ascii"
                stream.write(
                    msg.encode(encoding, "backslashreplace").decode(encoding, "replace")
                )
            self.flush()
        except RecursionError:
            raise
        except Exception:  # noqa: BLE001 - logging's own contract
            self.handleError(record)


def _to_level(level: Union[str, int]) -> int:
    """A logging level from a name or number; unknown names mean INFO."""
    if isinstance(level, int):
        return level
    return getattr(logging, str(level).strip().upper(), logging.INFO)


def _env_level() -> Optional[int]:
    """The level the environment asks for, or None when it asks nothing."""
    raw = os.environ.get("LSAR_LOG_LEVEL", "").strip()
    if raw:
        return _to_level(raw)
    if os.environ.get("LSAR_QUIET", "").strip().lower() in _TRUE:
        return logging.WARNING
    return None


def _set_root_level(root: logging.Logger, level: int) -> None:
    root.setLevel(level)
    _state["applied_level"] = level


def _root_logger() -> logging.Logger:
    """The ``lsar`` logger, given its console handler exactly once.

    Once, not whenever the handler is missing: a host that removed it on
    purpose must not see it come back on the next import.
    """
    root = logging.getLogger(ROOT_LOGGER)
    if not _state["installed"]:
        handler = _ConsoleHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        root.addHandler(handler)
        # Not to the root logger: with no handler there, Python's
        # last-resort handler would print every warning a second time.
        root.propagate = False
        env = _env_level()
        if env is not None:
            _set_root_level(root, env)
        elif root.level != logging.NOTSET:
            # A host set a level on "lsar" before its first LSAR import.
            # That is the host's choice (step 3 above): keep it, and keep
            # config.yaml's level from replacing it later.
            _state["host_level"] = True
        else:
            _set_root_level(root, logging.INFO)
        _state["installed"] = True
    return root


def _host_changed_level(root: logging.Logger) -> bool:
    return _state["host_level"] or (
        _state["applied_level"] is not None and root.level != _state["applied_level"]
    )


def _add_file_handler(root: logging.Logger, log_file: Path) -> None:
    path = Path(log_file).expanduser().resolve()
    if path in _state["file_paths"]:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(str(path), encoding="utf-8")
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    root.addHandler(handler)
    _state["file_paths"].add(path)


def configure_logging(
    level: Union[str, int, None] = None,
    *,
    console: Optional[bool] = None,
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """Configure LSAR's logging from a host program.

    Args:
        level: Level for every LSAR logger, e.g. "WARNING" to keep only
            problems. Ignored while LSAR_LOG_LEVEL or LSAR_QUIET is set.
        console: False detaches the stdout handler (for a host that
            records LSAR through its own handler or ``log_file``); True
            reattaches it.
        log_file: Also write LSAR's records to this file, UTF-8. Adding
            the same path twice is a no-op.

    Returns:
        The ``lsar`` logger, for hosts that want to attach handlers.
    """
    root = _root_logger()
    if level is not None:
        _state["host_level"] = True
        env = _env_level()
        _set_root_level(root, env if env is not None else _to_level(level))
    if console is not None:
        consoles = [h for h in root.handlers if isinstance(h, _ConsoleHandler)]
        if not console:
            for handler in consoles:
                root.removeHandler(handler)
        elif not consoles:
            handler = _ConsoleHandler()
            handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
            root.addHandler(handler)
    if log_file is not None:
        _add_file_handler(root, Path(log_file))
    return root


def apply_config_logging(logging_config: Optional[dict], base_dir: Path) -> None:
    """Apply config.yaml's ``logging`` block (level and file).

    The level is the weakest setting: the environment and a host's own
    choice both win over it, and so does a level set on the ``lsar``
    logger directly. ``file`` is resolved against ``base_dir`` (the
    config file's directory) when relative.

    The environment is read again here, not only at import: a host that
    sets LSAR_QUIET after LSAR was first imported (a pre-flight import
    check, an earlier review) still gets it on the next pipeline.
    """
    root = _root_logger()
    env = _env_level()
    if env is not None:
        _set_root_level(root, env)
    if not isinstance(logging_config, dict):
        return
    level = logging_config.get("level")
    if level and env is None and not _host_changed_level(root):
        _set_root_level(root, _to_level(level))
    log_file = logging_config.get("file")
    if log_file:
        path = Path(log_file).expanduser()
        if not path.is_absolute():
            path = base_dir / path
        _add_file_handler(root, path)


def setup_logger(
    name: str,
    level: str = "INFO",
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """Create and configure a standalone named logger.

    For loggers OUTSIDE the ``lsar`` tree (a script's own logger, a
    test). ``lsar.*`` loggers come from :func:`get_logger` and share the
    ``lsar`` logger's handler instead.

    Args:
        name: Logger name.
        level: Log level string (DEBUG, INFO, WARNING, ERROR).
        log_file: Optional path to a log file for persistent logging.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    if name in _initialized_loggers:
        return logger

    log_level = _to_level(level)
    logger.setLevel(log_level)

    console_handler = _ConsoleHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    logger.addHandler(console_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_file), encoding="utf-8")
        file_handler.setLevel(log_level)
        file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(file_handler)

    logger.propagate = False
    _initialized_loggers.add(name)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a logger.

    ``lsar`` and ``lsar.*`` names return a plain child of the ``lsar``
    logger (no handler, no level of its own), so the level and handlers
    set on ``lsar`` govern all of LSAR. Other names get a standalone
    logger at LSAR_LOG_LEVEL, falling back to INFO, as before.

    Args:
        name: Logger name.

    Returns:
        Configured logging.Logger instance.
    """
    if name == ROOT_LOGGER or name.startswith(ROOT_LOGGER + "."):
        _root_logger()
        return logging.getLogger(name)
    level = os.environ.get("LSAR_LOG_LEVEL", "INFO")
    return setup_logger(name, level=level)
