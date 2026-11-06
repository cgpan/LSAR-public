"""Search credentials rotate, and a spent key pool calls no other engine.

The .env file listed three Tavily keys under one name, so only the last was
visible. Rotation makes them all usable.

Phase 1j WP7 removed the DeepSeek search fallback (POST /v1/tools/search): it
spent on the DeepSeek key outside every LSAR ledger. An exhausted pool now
means no web results, and the tests below hold that no request goes anywhere
else when the pool is spent or empty.

Nothing here touches the network: httpx is replaced by a fake client.
"""
from __future__ import annotations

import json

import httpx
import pytest

from lsar.utils.api_keys import TavilyKeyPool, is_key_failure
from lsar.utils.search_client import WebSearcher


class TestPool:
    def test_empty_values_are_skipped(self) -> None:
        pool = TavilyKeyPool.from_env(
            {"TAVILY_API_KEY": "a", "TAVILY_API_KEY_2": "", "TAVILY_API_KEY_3": "c"}
        )
        assert pool.size == 2
        assert [slot.name for slot in pool.slots] == ["tavily[1]", "tavily[3]"]

    def test_rotation_follows_the_slot_order(self) -> None:
        pool = TavilyKeyPool.from_env({"TAVILY_API_KEY": "a", "TAVILY_API_KEY_2": "b"})
        assert pool.current() == "a"
        assert pool.mark_exhausted("quota") == "b"
        assert pool.current() == "b"

    def test_a_spent_pool_returns_none(self) -> None:
        pool = TavilyKeyPool.from_env({"TAVILY_API_KEY": "a"})
        assert pool.mark_exhausted("quota") is None
        assert pool.current() is None

    def test_the_key_value_never_appears_in_repr(self) -> None:
        pool = TavilyKeyPool.from_env({"TAVILY_API_KEY": "SECRET-VALUE"})
        assert "SECRET-VALUE" not in repr(pool.slots[0])

    def test_the_slot_name_is_reported(self) -> None:
        pool = TavilyKeyPool.from_env({"TAVILY_API_KEY": "a", "TAVILY_API_KEY_2": "b"})
        pool.mark_exhausted("quota")
        assert pool.current_name() == "tavily[2]"


class TestKeyFailure:
    @pytest.mark.parametrize("status", [401, 402, 403, 429])
    def test_auth_and_quota_statuses_are_key_failures(self, status: int) -> None:
        assert is_key_failure(status, "")

    def test_a_bad_request_is_not_a_key_failure(self) -> None:
        assert not is_key_failure(400, "query too long")

    def test_a_quota_body_is_a_key_failure(self) -> None:
        assert is_key_failure(200, "You have exceeded your usage limit")

    def test_a_normal_body_is_not(self) -> None:
        assert not is_key_failure(200, json.dumps({"results": []}))


class _FakeResponse:
    def __init__(self, status: int, payload: dict | str):
        self.status_code = status
        self._payload = payload
        self.text = payload if isinstance(payload, str) else json.dumps(payload)

    def json(self) -> dict:
        if isinstance(self._payload, str):
            return json.loads(self._payload)
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("boom", request=None, response=None)


class _FakeClient:
    def __init__(self, script: list[_FakeResponse]):
        self.script = list(script)
        self.calls: list[tuple[str, dict]] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, json=None, headers=None):
        self.calls.append((url, json or {}))
        return self.script.pop(0)


class TestRotationInSearch:
    def test_a_dead_key_falls_through_to_the_next(self, monkeypatch) -> None:
        searcher = WebSearcher(provider="tavily", api_key="")
        searcher.pool = TavilyKeyPool.from_env(
            {"TAVILY_API_KEY": "a", "TAVILY_API_KEY_2": "b"}
        )
        fake = _FakeClient(
            [
                _FakeResponse(401, "unauthorized"),
                _FakeResponse(200, {"results": [{"title": "T", "url": "u", "content": "c"}]}),
            ]
        )
        monkeypatch.setattr(httpx, "Client", lambda *a, **k: fake)
        papers = searcher.search("learning analytics", 5)
        assert [p.title for p in papers] == ["T"]
        assert len(fake.calls) == 2
        assert fake.calls[0][1]["api_key"] == "a"
        assert fake.calls[1][1]["api_key"] == "b"

    def test_an_exhausted_pool_returns_nothing_and_calls_no_other_engine(
        self, monkeypatch
    ) -> None:
        searcher = WebSearcher(provider="tavily", api_key="")
        searcher.pool = TavilyKeyPool.from_env({"TAVILY_API_KEY": "a"})
        fake = _FakeClient(
            [
                _FakeResponse(401, "unauthorized"),
                # Would be served to a fallback; nothing may ask for it.
                _FakeResponse(200, {"results": [{"title": "D", "url": "u2", "summary": "s"}]}),
            ]
        )
        monkeypatch.setattr(httpx, "Client", lambda *a, **k: fake)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "dk")
        assert searcher.search("learning analytics", 5) == []
        assert len(fake.calls) == 1
        assert fake.calls[0][0] == "https://api.tavily.com/search"

    def test_no_keys_at_all_makes_no_request(self, monkeypatch) -> None:
        searcher = WebSearcher(provider="tavily", api_key="")
        searcher.pool = TavilyKeyPool.from_env({})
        fake = _FakeClient(
            [_FakeResponse(200, {"results": [{"title": "D", "url": "u", "summary": "s"}]})]
        )
        monkeypatch.setattr(httpx, "Client", lambda *a, **k: fake)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "dk")
        assert searcher.search("q", 3) == []
        assert fake.calls == []

    def test_no_keys_and_no_deepseek_key_returns_nothing(self, monkeypatch) -> None:
        searcher = WebSearcher(provider="tavily", api_key="")
        searcher.pool = TavilyKeyPool.from_env({})
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        assert searcher.search("q", 3) == []

    def test_the_deepseek_search_path_is_gone(self) -> None:
        """Guard against the unmetered fallback coming back."""
        import inspect

        import lsar.utils.search_client as search_client

        source = inspect.getsource(search_client)
        assert not hasattr(WebSearcher, "_search_deepseek")
        assert "/v1/tools/search" not in source
        assert "DEEPSEEK_API_KEY" not in source
