"""The single provider interface every LLM call goes through."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any


class LLMProvider(ABC):
    """Abstract LLM provider.

    A provider is bound to one model (e.g. ``haiku``) and exposes exactly one
    method. Callers never talk to a concrete provider directly — they go through
    :class:`temutesenta.llm.service.LLMService`, which handles routing, caching,
    JSON validation and usage logging.
    """

    #: Short provider name used in routing strings and usage logs.
    name: str = "base"

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    async def complete(
        self, task: str, system: str, user: str, json_schema: dict[str, Any] | None
    ) -> str:
        """Run one completion and return the raw text.

        Args:
            task: Task name (for logging/metrics only).
            system: System instructions.
            user: The (possibly long) user content: resume, job description, ...
            json_schema: If given, the model is instructed to answer with JSON
                matching this schema. Validation is done by the caller.

        Raises:
            LLMLimitError: usage limit or auth problem — caller must pause.
            LLMTransientError: retryable failure after the provider's own retries.
        """


def json_instructions(json_schema: dict[str, Any]) -> str:
    """Instruction block appended to the system prompt when JSON output is required."""
    return (
        "\n\nRespond with ONLY a single JSON object that validates against this JSON Schema. "
        "No markdown fences, no commentary before or after.\n"
        f"JSON Schema:\n{json.dumps(json_schema, sort_keys=True)}"
    )
