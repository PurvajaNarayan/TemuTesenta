"""LLMService: the one entry point the rest of the app uses for LLM calls.

Responsibilities:
  * task → provider/model routing from .env (``LLM_<TASK>=provider:model``)
  * result cache keyed by hash(task, input text, model)
  * JSON validation with Pydantic and one corrective retry
  * optional fallback provider on usage limits (``LLM_FALLBACK``)
  * a usage-log row for every call (including cache hits)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from temutesenta.config import Settings
from temutesenta.llm.base import LLMProvider
from temutesenta.llm.errors import (
    LLMConfigError,
    LLMError,
    LLMInvalidOutputError,
    LLMLimitError,
)

T = TypeVar("T", bound=BaseModel)


@dataclass
class CallRecord:
    """One usage-log entry."""

    task: str
    provider: str
    model: str
    latency_ms: int
    success: bool
    limit_error: bool = False
    cache_hit: bool = False
    input_chars: int = 0
    output_chars: int = 0
    error: str | None = None


class LLMStore(Protocol):
    """Persistence used by the service (DB in the app, in-memory in tests)."""

    def cache_get(self, key: str) -> str | None: ...

    def cache_put(self, key: str, task: str, model: str, response: str) -> None: ...

    def log_call(self, record: CallRecord) -> None: ...


class MemoryStore:
    """In-memory LLMStore for tests and scripts."""

    def __init__(self) -> None:
        self.cache: dict[str, str] = {}
        self.calls: list[CallRecord] = []

    def cache_get(self, key: str) -> str | None:
        return self.cache.get(key)

    def cache_put(self, key: str, task: str, model: str, response: str) -> None:
        self.cache[key] = response

    def log_call(self, record: CallRecord) -> None:
        self.calls.append(record)


def parse_route(route: str) -> tuple[str, str]:
    """Split ``"claude_code:haiku"`` into ``("claude_code", "haiku")``."""
    provider, sep, model = route.strip().partition(":")
    if not sep or not provider or not model:
        raise LLMConfigError(f"Invalid LLM route '{route}', expected provider:model")
    return provider, model


def default_provider_factory(settings: Settings) -> Callable[[str, str], LLMProvider]:
    """Return a factory building providers from (provider, model)."""

    def build(provider: str, model: str) -> LLMProvider:
        if provider == "claude_code":
            from temutesenta.llm.claude_code import ClaudeCodeProvider

            return ClaudeCodeProvider(
                model,
                cli_path=settings.claude_cli_path,
                timeout_s=settings.claude_timeout_seconds,
                max_retries=settings.claude_max_retries,
                max_concurrency=settings.claude_max_concurrency,
            )
        if provider == "api":
            from temutesenta.llm.anthropic_api import AnthropicAPIProvider

            return AnthropicAPIProvider(
                model, api_key=settings.anthropic_api_key, max_tokens=settings.anthropic_max_tokens
            )
        raise LLMConfigError(f"Unknown LLM provider '{provider}'")

    return build


def cache_key(task: str, route: str, system: str, user: str, schema: dict[str, Any] | None) -> str:
    """Stable hash of (task, input text, model)."""
    h = hashlib.sha256()
    for part in (task, route, system, user, json.dumps(schema, sort_keys=True) if schema else ""):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(text: str) -> Any:
    """Parse a JSON object from model output, tolerating fences and stray prose."""
    cleaned = _FENCE.sub("", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(cleaned[start : end + 1])


class LLMService:
    """Routes, caches, validates and logs every LLM call."""

    def __init__(
        self,
        settings: Settings,
        store: LLMStore,
        provider_factory: Callable[[str, str], LLMProvider] | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self._factory = provider_factory or default_provider_factory(settings)
        self._providers: dict[str, LLMProvider] = {}

    # ---------------- routing ----------------

    def provider_for_route(self, route: str) -> LLMProvider:
        """Return (and memoize) the provider for a ``provider:model`` route."""
        if route not in self._providers:
            self._providers[route] = self._factory(*parse_route(route))
        return self._providers[route]

    def route_for(self, task: str) -> str:
        return self.settings.route_for(task)

    @property
    def fallback_route(self) -> str | None:
        fb = (self.settings.llm_fallback or "none").strip()
        return None if fb.lower() == "none" else fb

    # ---------------- public API ----------------

    async def complete(
        self,
        task: str,
        system: str,
        user: str,
        json_schema: dict[str, Any] | None = None,
        *,
        use_cache: bool = True,
    ) -> str:
        """Plain completion with caching. Raises LLMLimitError when paused work is needed."""
        return await self._complete(task, system, user, json_schema, use_cache=use_cache)

    async def complete_json(self, task: str, system: str, user: str, model_cls: type[T]) -> T:
        """Completion that must validate against ``model_cls``.

        On invalid output, retries once with the validation error; then raises
        :class:`LLMInvalidOutputError`. Only validated output is cached.
        """
        schema = model_cls.model_json_schema()

        def validate(text: str) -> T:
            return model_cls.model_validate(extract_json(text))

        try:
            return await self._complete(task, system, user, schema, validate=validate)
        except _InvalidOutput as first:
            retry_user = (
                f"{user}\n\n---\nYour previous answer was invalid.\nError: {first.error}\n"
                f"Previous answer:\n{first.raw[:2000]}\n"
                "Return ONLY a corrected JSON object that matches the schema."
            )
            try:
                return await self._complete(
                    task, system, retry_user, schema, validate=validate, cache_as=first.key
                )
            except _InvalidOutput as second:
                raise LLMInvalidOutputError(
                    f"{task}: invalid JSON after retry: {second.error}"
                ) from None

    # ---------------- internals ----------------

    async def _complete(
        self,
        task: str,
        system: str,
        user: str,
        schema: dict[str, Any] | None,
        *,
        use_cache: bool = True,
        validate: Callable[[str], Any] | None = None,
        cache_as: str | None = None,
    ) -> Any:
        route = self.route_for(task)
        provider = self.provider_for_route(route)
        key = cache_as or cache_key(task, route, system, user, schema)
        in_chars = len(system) + len(user)

        if use_cache and cache_as is None:
            cached = await asyncio.to_thread(self.store.cache_get, key)
            if cached is not None:
                try:
                    value = validate(cached) if validate else cached
                except (ValidationError, ValueError):
                    value = None  # stale/invalid cache entry → recompute
                if value is not None:
                    await self._log(
                        CallRecord(
                            task,
                            provider.name,
                            provider.model,
                            0,
                            True,
                            cache_hit=True,
                            input_chars=in_chars,
                            output_chars=len(cached),
                        )
                    )
                    return value

        try:
            raw = await self._invoke(task, provider, system, user, schema)
        except LLMLimitError:
            fb = self.fallback_route
            if fb is None:
                raise
            raw = await self._invoke(task, self.provider_for_route(fb), system, user, schema)

        if validate is not None:
            try:
                value = validate(raw)
            except (ValidationError, ValueError) as e:  # JSONDecodeError is a ValueError
                await self._log(
                    CallRecord(
                        task,
                        provider.name,
                        provider.model,
                        0,
                        False,
                        input_chars=in_chars,
                        output_chars=len(raw),
                        error=f"invalid output: {str(e)[:500]}",
                    )
                )
                raise _InvalidOutput(raw, str(e)[:1000], key) from None
        else:
            value = raw

        if use_cache:
            await asyncio.to_thread(self.store.cache_put, key, task, route, raw)
        return value

    async def _invoke(
        self,
        task: str,
        provider: LLMProvider,
        system: str,
        user: str,
        schema: dict[str, Any] | None,
    ) -> str:
        """Call one provider and log the attempt."""
        start = time.perf_counter()
        in_chars = len(system) + len(user)
        try:
            out = await provider.complete(task, system, user, schema)
        except LLMLimitError as e:
            await self._log(
                CallRecord(
                    task,
                    provider.name,
                    provider.model,
                    _ms(start),
                    False,
                    limit_error=True,
                    input_chars=in_chars,
                    error=str(e)[:1000],
                )
            )
            raise
        except LLMError as e:
            await self._log(
                CallRecord(
                    task,
                    provider.name,
                    provider.model,
                    _ms(start),
                    False,
                    input_chars=in_chars,
                    error=str(e)[:1000],
                )
            )
            raise
        await self._log(
            CallRecord(
                task,
                provider.name,
                provider.model,
                _ms(start),
                True,
                input_chars=in_chars,
                output_chars=len(out),
            )
        )
        return out

    async def _log(self, record: CallRecord) -> None:
        await asyncio.to_thread(self.store.log_call, record)


class _InvalidOutput(Exception):
    """Internal: output failed validation (carries raw text for the retry prompt)."""

    def __init__(self, raw: str, error: str, key: str) -> None:
        super().__init__(error)
        self.raw, self.error, self.key = raw, error, key


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)
