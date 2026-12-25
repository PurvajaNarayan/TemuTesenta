"""Provider backed by the official Anthropic Python SDK (off by default).

Enabled only when a task is routed to ``api:<model>`` and ``ANTHROPIC_API_KEY`` is set.
Supports prompt caching of the system prompt (where the master resume will live)
and the Message Batches API for overnight scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from temutesenta.llm.base import LLMProvider, json_instructions
from temutesenta.llm.errors import (
    LLMAuthError,
    LLMConfigError,
    LLMError,
    LLMLimitError,
    LLMTransientError,
)

#: Friendly aliases used in .env routing → API model IDs.
MODEL_ALIASES: dict[str, str] = {
    "haiku": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
}


@dataclass(frozen=True)
class BatchItem:
    """One request inside a Message Batch."""

    custom_id: str
    task: str
    system: str
    user: str
    json_schema: dict[str, Any] | None = None


class AnthropicAPIProvider(LLMProvider):
    """Anthropic Messages API provider with prompt caching and batch support."""

    name = "api"

    def __init__(
        self,
        model: str,
        api_key: str | None,
        max_tokens: int = 4096,
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        super().__init__(model)
        if client is None and not api_key:
            raise LLMConfigError(
                "Task routed to the Anthropic API but ANTHROPIC_API_KEY is not set."
            )
        self.model_id = MODEL_ALIASES.get(model, model)
        self.max_tokens = max_tokens
        self.client = client or anthropic.AsyncAnthropic(api_key=api_key, max_retries=2)

    def _params(self, system: str, user: str, json_schema: dict[str, Any] | None) -> dict[str, Any]:
        """Build Messages API params. The system block is marked cacheable."""
        full_system = system + (json_instructions(json_schema) if json_schema else "")
        return {
            "model": self.model_id,
            "max_tokens": self.max_tokens,
            "system": [
                {"type": "text", "text": full_system, "cache_control": {"type": "ephemeral"}}
            ],
            "messages": [{"role": "user", "content": user}],
        }

    @staticmethod
    def _text(message: Any) -> str:
        """Concatenate the text blocks of a Message."""
        if getattr(message, "stop_reason", None) == "refusal":
            raise LLMError("Model refused the request")
        return "".join(b.text for b in message.content if getattr(b, "type", None) == "text")

    async def complete(
        self, task: str, system: str, user: str, json_schema: dict[str, Any] | None
    ) -> str:
        try:
            message = await self.client.messages.create(**self._params(system, user, json_schema))
        except Exception as e:  # noqa: BLE001 - mapped below
            raise self._map_error(e) from e
        return self._text(message)

    @staticmethod
    def _map_error(e: Exception) -> Exception:
        """Translate SDK exceptions into the app's error hierarchy (most specific first)."""
        if isinstance(e, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
            return LLMAuthError(f"Anthropic API auth error: {e}")
        if isinstance(e, anthropic.RateLimitError):
            return LLMLimitError(f"Anthropic API rate/usage limit: {e}")
        if isinstance(e, anthropic.APITimeoutError | anthropic.APIConnectionError):
            return LLMTransientError(f"Anthropic API connection error: {e}")
        if isinstance(e, anthropic.APIStatusError):
            if e.status_code >= 500:
                return LLMTransientError(f"Anthropic API server error: {e}")
            return LLMError(f"Anthropic API error {e.status_code}: {e}")
        return e

    # ---------------- Batch API (for overnight scoring) ----------------

    async def submit_batch(self, items: list[BatchItem]) -> str:
        """Create a Message Batch and return its id."""
        requests = [
            Request(
                custom_id=item.custom_id,
                params=MessageCreateParamsNonStreaming(
                    **self._params(item.system, item.user, item.json_schema)  # type: ignore[typeddict-item]
                ),
            )
            for item in items
        ]
        try:
            batch = await self.client.messages.batches.create(requests=requests)
        except Exception as e:  # noqa: BLE001
            raise self._map_error(e) from e
        return str(batch.id)

    async def batch_ended(self, batch_id: str) -> bool:
        """True once the batch has finished processing."""
        batch = await self.client.messages.batches.retrieve(batch_id)
        return batch.processing_status == "ended"

    async def fetch_batch_results(self, batch_id: str) -> dict[str, str | LLMError]:
        """Return ``{custom_id: text}`` (or an LLMError per failed item). Order-independent."""
        out: dict[str, str | LLMError] = {}
        results = await self.client.messages.batches.results(batch_id)
        async for entry in results:
            result = entry.result
            if result.type == "succeeded":
                try:
                    out[entry.custom_id] = self._text(result.message)
                except LLMError as e:
                    out[entry.custom_id] = e
            else:
                out[entry.custom_id] = LLMError(f"batch item {result.type}")
        return out
