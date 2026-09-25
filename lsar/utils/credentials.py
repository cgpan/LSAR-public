"""Reading API keys from the environment.

.env.example used to give every key, required or optional, the value
``your-key-here``, and the README says to copy it to .env. A user who
filled in only DEEPSEEK_API_KEY therefore sent ``your-key-here`` to
Semantic Scholar (as ``x-api-key``) and to Tavily on every query; both
rejected it, each query was retried and then dropped, and related work
quietly lost its main source. .env.example now ships empty values, but
existing .env files still carry the placeholder, so a placeholder is
read as "not set".
"""

from __future__ import annotations

import os

from lsar.utils.logger import get_logger

logger = get_logger("lsar.credentials")

#: The env var holding each LLM provider's key.
PROVIDER_KEY_ENV: dict[str, str] = {
    "deepseek": "DEEPSEEK_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "minimax": "MINIMAX_API_KEY",
}

_warned: set[str] = set()


def is_placeholder(value: str) -> bool:
    """True for a template value rather than a key.

    Covers the value LSAR shipped (``your-key-here``) and the common
    shapes of the same idea (``your_api_key``, ``<your key>``). No real
    key starts with "your".
    """
    v = value.strip().strip("'\"").lower()
    return v.startswith(("your-", "your_", "<")) or v in {"changeme", "xxx", "..."}


def read_key(name: str) -> str:
    """The value of env var *name*, or "" when unset or a placeholder."""
    value = os.environ.get(name, "").strip()
    if value and is_placeholder(value):
        if name not in _warned:
            _warned.add(name)
            # The value itself is never logged: if this test ever misfired
            # on a real key, the log would publish it.
            logger.warning(
                "%s holds a template placeholder, not a key; treating it as "
                "unset. Leave optional keys empty in .env.",
                name,
            )
        return ""
    return value
