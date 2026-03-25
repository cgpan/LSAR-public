"""Structured logging setup for LSAR.

Provides consistent logging across all pipeline stages with
both console and optional file output.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_initialized_loggers: set[str] = set()


def setup_logger(
    name: str,
    level: str = "INFO",
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """Create and configure a named logger.

    Args:
        name: Logger name (typically module path like 'lsar.stage1').
        level: Log level string (DEBUG, INFO, WARNING, ERROR).
        log_file: Optional path to a log file for persistent logging.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    if name in _initialized_loggers:
        return logger

    log_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(log_level)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    logger.addHandler(console_handler)

    # Optional file handler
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
    """Get or create a logger with default settings.

    Reads log level from LSAR_LOG_LEVEL environment variable,
    falling back to INFO.

    Args:
        name: Logger name.

    Returns:
        Configured logging.Logger instance.
    """
    level = os.environ.get("LSAR_LOG_LEVEL", "INFO")
    return setup_logger(name, level=level)
