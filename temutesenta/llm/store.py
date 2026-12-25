"""Postgres-backed LLMStore (cache + usage log)."""

from __future__ import annotations

from sqlalchemy import update
from sqlalchemy.dialects.postgresql import insert

from temutesenta.db import session_scope
from temutesenta.llm.service import CallRecord
from temutesenta.models import LLMCache, LLMCall


class DBStore:
    """Stores cache entries in ``llm_cache`` and usage rows in ``llm_calls``."""

    def cache_get(self, key: str) -> str | None:
        with session_scope() as s:
            row = s.get(LLMCache, key)
            if row is None:
                return None
            s.execute(
                update(LLMCache).where(LLMCache.cache_key == key).values(hits=LLMCache.hits + 1)
            )
            return row.response

    def cache_put(self, key: str, task: str, model: str, response: str) -> None:
        with session_scope() as s:
            stmt = insert(LLMCache).values(
                cache_key=key, task=task, model=model, response=response, hits=0
            )
            s.execute(
                stmt.on_conflict_do_update(
                    index_elements=[LLMCache.cache_key], set_={"response": response}
                )
            )

    def log_call(self, record: CallRecord) -> None:
        with session_scope() as s:
            s.add(
                LLMCall(
                    task=record.task,
                    provider=record.provider,
                    model=record.model,
                    latency_ms=record.latency_ms,
                    success=record.success,
                    limit_error=record.limit_error,
                    cache_hit=record.cache_hit,
                    input_chars=record.input_chars,
                    output_chars=record.output_chars,
                    error=record.error,
                )
            )
