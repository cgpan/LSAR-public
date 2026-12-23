"""QMAR - Quantitative Methods Auto-Reviewer (v2.0.0).

Strict, non-Goodhartable, specificity-calibrated external gatekeeper for
human-authored and AI-generated quantitative research manuscripts across
empirical, methodology, and meta_analysis tracks.

Maintains full backwards compatibility with legacy LSAR (v0.4) imports and CLI.
"""

from __future__ import annotations

SYSTEM_NAME = "QMAR"
SYSTEM_FULL_NAME = "Quantitative Methods Auto-Reviewer"
__version__ = "2.0.0"

__all__ = [
    "SYSTEM_FULL_NAME",
    "SYSTEM_NAME",
    "__version__",
]
