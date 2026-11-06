"""Search credentials that rotate.

The project has three Tavily keys. The .env file listed all three under the
SAME name, so os.environ exposed exactly one of them and the other two were
invisible -- a quota wall waiting to happen with two spare keys sitting in the
file. This module reads TAVILY_API_KEY, TAVILY_API_KEY_2, TAVILY_API_KEY_3 and
rotates on exhaustion.

When every key is spent, web search returns nothing and related work comes
from Semantic Scholar and arXiv. The DeepSeek search fallback that used to
take over here was removed in Phase 1j (WP7): it spent outside every LSAR
ledger and added a second provider to a pipeline pinned to one model.

Keys are never logged. A key is reported by its SLOT ("tavily[2]"), never by its
value, and the same rule holds in exceptions.
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

#: Environment variables holding Tavily keys, in preference order.
TAVILY_ENV_VARS = ("TAVILY_API_KEY", "TAVILY_API_KEY_2", "TAVILY_API_KEY_3")

#: HTTP statuses that mean "this key is not usable", as opposed to "the query
#: was bad" -- a 400 must not burn a key.
KEY_DEAD_STATUSES = frozenset({401, 402, 403, 429})

#: Substrings in an error body that mean quota rather than a malformed request.
QUOTA_MARKERS = (
    "usage limit",
    "quota",
    "credit",
    "exceeded",
    "rate limit",
    "too many requests",
    "unauthorized",
    "invalid api key",
)


@dataclass
class KeySlot:
    """One credential slot. Holds the key privately and reports by name."""

    name: str
    key: str
    exhausted: bool = False
    reason: str = ""

    def __repr__(self) -> str:  # never print the key
        state = "exhausted" if self.exhausted else "available"
        return f"KeySlot({self.name}, {state})"

    __str__ = __repr__


@dataclass
class TavilyKeyPool:
    """Rotate Tavily keys; report which slot is in use, never the value."""

    slots: list[KeySlot] = field(default_factory=list)
    _index: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def from_env(cls, environ: dict | None = None) -> "TavilyKeyPool":
        source = environ if environ is not None else os.environ
        slots: list[KeySlot] = []
        for position, name in enumerate(TAVILY_ENV_VARS, start=1):
            value = (source.get(name) or "").strip()
            if value:
                slots.append(KeySlot(name=f"tavily[{position}]", key=value))
        return cls(slots=slots)

    def __bool__(self) -> bool:
        return bool(self.slots)

    @property
    def size(self) -> int:
        return len(self.slots)

    def available(self) -> list[KeySlot]:
        return [slot for slot in self.slots if not slot.exhausted]

    def current(self) -> str | None:
        """The key to use now, or None when every slot is spent."""
        with self._lock:
            for offset in range(len(self.slots)):
                index = (self._index + offset) % len(self.slots)
                if not self.slots[index].exhausted:
                    self._index = index
                    return self.slots[index].key
            return None

    def current_name(self) -> str:
        with self._lock:
            if not self.slots:
                return "none"
            return self.slots[self._index % len(self.slots)].name

    def mark_exhausted(self, reason: str = "") -> str | None:
        """Retire the current slot and return the next key (or None)."""
        with self._lock:
            if not self.slots:
                return None
            slot = self.slots[self._index % len(self.slots)]
            slot.exhausted = True
            slot.reason = reason
            logger.warning("Tavily key %s retired: %s", slot.name, reason or "unknown")
            for offset in range(1, len(self.slots) + 1):
                index = (self._index + offset) % len(self.slots)
                if not self.slots[index].exhausted:
                    self._index = index
                    return self.slots[index].key
            return None


def is_key_failure(status_code: int | None, body: str) -> bool:
    """Does this response mean the KEY is dead, rather than the request bad?"""
    if status_code in KEY_DEAD_STATUSES:
        return True
    lowered = (body or "").lower()
    return any(marker in lowered for marker in QUOTA_MARKERS)
