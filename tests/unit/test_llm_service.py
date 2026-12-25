"""LLMService: routing, caching, JSON safety, fallback and usage logging."""

from __future__ import annotations

from typing import Any

import pytest

from temutesenta.llm.base import LLMProvider
from temutesenta.llm.errors import LLMConfigError, LLMInvalidOutputError, LLMLimitError
from temutesenta.llm.service import LLMService, MemoryStore, extract_json, parse_route
from temutesenta.schemas import JobScoreResult

VALID = (
    '{"match_score": 85, "matched_must_haves": ["Python"], "missing_must_haves": [], '
    '"dealbreakers": [], "one_line_reason": "Strong backend fit."}'
)


class FakeProvider(LLMProvider):
    """Returns scripted outputs (or raises scripted exceptions)."""

    def __init__(self, provider: str, model: str, outputs: list[Any]) -> None:
        super().__init__(model)
        self.name = provider
        self.outputs = outputs
        self.calls: list[dict[str, Any]] = []

    async def complete(self, task, system, user, json_schema):
        self.calls.append({"task": task, "system": system, "user": user, "schema": json_schema})
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def make_service(settings, scripts: dict[str, list[Any]]):
    providers: dict[str, FakeProvider] = {}

    def factory(provider: str, model: str) -> LLMProvider:
        key = f"{provider}:{model}"
        providers[key] = FakeProvider(provider, model, scripts.get(key, []))
        return providers[key]

    store = MemoryStore()
    return LLMService(settings, store, factory), store, providers


def test_parse_route():
    assert parse_route("claude_code:haiku") == ("claude_code", "haiku")
    assert parse_route("api:claude-sonnet-5-5") == ("api", "claude-sonnet-5-5")
    with pytest.raises(LLMConfigError):
        parse_route("haiku")


def test_extract_json_tolerates_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": 2} hope this helps') == {"a": 2}


async def test_routing_follows_env(settings):
    settings.llm_cover_letter = "api:sonnet"
    svc, _, providers = make_service(settings, {"api:sonnet": ["letter"]})
    assert await svc.complete("cover_letter", "s", "u") == "letter"
    assert "api:sonnet" in providers and "claude_code:haiku" not in providers


async def test_unknown_task_rejected(settings):
    svc, _, _ = make_service(settings, {})
    with pytest.raises(KeyError):
        await svc.complete("nope", "s", "u")


async def test_cache_hit_avoids_second_call(settings):
    svc, store, providers = make_service(settings, {"claude_code:haiku": [VALID]})
    a = await svc.complete_json("job_scoring", "sys", "job 1", JobScoreResult)
    b = await svc.complete_json("job_scoring", "sys", "job 1", JobScoreResult)
    assert a == b and a.match_score == 85
    assert len(providers["claude_code:haiku"].calls) == 1
    assert [c.cache_hit for c in store.calls] == [False, True]
    assert store.calls[0].success and store.calls[0].output_chars == len(VALID)


async def test_cache_key_includes_input_and_model(settings):
    svc, _, providers = make_service(settings, {"claude_code:haiku": [VALID, VALID]})
    await svc.complete_json("job_scoring", "sys", "job 1", JobScoreResult)
    await svc.complete_json("job_scoring", "sys", "job 2", JobScoreResult)
    assert len(providers["claude_code:haiku"].calls) == 2


async def test_invalid_json_retried_once_with_error(settings):
    svc, store, providers = make_service(
        settings, {"claude_code:haiku": ['{"match_score": 150}', VALID]}
    )
    result = await svc.complete_json("job_scoring", "sys", "job", JobScoreResult)
    assert result.match_score == 85
    calls = providers["claude_code:haiku"].calls
    assert len(calls) == 2
    assert "previous answer was invalid" in calls[1]["user"]
    assert calls[1]["schema"]["properties"]["match_score"]["maximum"] == 100
    # the corrected answer is cached under the ORIGINAL key
    again = await svc.complete_json("job_scoring", "sys", "job", JobScoreResult)
    assert again.match_score == 85 and len(calls) == 2
    assert any(not c.success and "invalid output" in (c.error or "") for c in store.calls)


async def test_invalid_json_twice_fails_cleanly(settings):
    svc, store, _ = make_service(settings, {"claude_code:haiku": ["not json", "still not"]})
    with pytest.raises(LLMInvalidOutputError):
        await svc.complete_json("job_scoring", "sys", "job", JobScoreResult)
    assert store.cache == {}  # invalid output never cached


async def test_limit_error_propagates_without_fallback(settings):
    svc, store, _ = make_service(
        settings, {"claude_code:haiku": [LLMLimitError("usage limit reached")]}
    )
    with pytest.raises(LLMLimitError):
        await svc.complete_json("job_scoring", "sys", "job", JobScoreResult)
    assert store.calls[-1].limit_error is True and store.calls[-1].success is False


async def test_limit_error_uses_fallback_when_configured(settings):
    settings.llm_fallback = "api:haiku"
    svc, store, providers = make_service(
        settings,
        {"claude_code:haiku": [LLMLimitError("limit")], "api:haiku": [VALID]},
    )
    result = await svc.complete_json("job_scoring", "sys", "job", JobScoreResult)
    assert result.match_score == 85
    assert [(c.provider, c.success, c.limit_error) for c in store.calls] == [
        ("claude_code", False, True),
        ("api", True, False),
    ]
