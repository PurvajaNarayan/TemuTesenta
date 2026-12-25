"""Durable, prioritized LLM work queue with global pause on usage limits.

* Work is stored in ``llm_queue`` and is never dropped on limit errors.
* On :class:`LLMLimitError` the whole queue pauses until ``now + LLM_LIMIT_RETRY_MINUTES``;
  the UI shows a banner from :func:`get_status`, and the scheduler's periodic drain
  resumes automatically once the pause expires.
* Priority (lower runs first): Tier A tailoring & answers → scoring → email sorting.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from temutesenta.db import session_scope
from temutesenta.llm.errors import LLMAuthError, LLMLimitError
from temutesenta.llm.service import LLMService
from temutesenta.models import LLMQueueItem, LLMState

log = logging.getLogger(__name__)

PRIORITY: dict[str, int] = {
    "resume_tailoring": 10,
    "app_answers": 10,
    "cover_letter": 20,
    "job_scoring": 30,
    "job_analysis": 35,
    "email_sorting": 40,
}
MAX_ATTEMPTS = 3

Handler = Callable[[LLMService, dict[str, Any]], Awaitable[None]]


def now() -> datetime:
    return datetime.now(UTC)


def enqueue(
    session: Session,
    task: str,
    dedup_key: str,
    payload: dict[str, Any],
    priority: int | None = None,
) -> bool:
    """Add work unless the same ``dedup_key`` was ever queued. Returns True if inserted."""
    stmt = (
        insert(LLMQueueItem)
        .values(
            task=task,
            dedup_key=dedup_key,
            payload=payload,
            priority=PRIORITY.get(task, 50) if priority is None else priority,
            status="pending",
        )
        .on_conflict_do_nothing(index_elements=[LLMQueueItem.dedup_key])
        .returning(LLMQueueItem.id)
    )
    return session.execute(stmt).scalar_one_or_none() is not None


def _state(session: Session) -> LLMState:
    state = session.get(LLMState, 1)
    if state is None:
        state = LLMState(id=1)
        session.add(state)
        session.flush()
    return state


def pause(session: Session, reason: str, minutes: int) -> datetime:
    """Pause all LLM work for ``minutes``."""
    state = _state(session)
    state.paused_until = now() + timedelta(minutes=minutes)
    state.pause_reason = reason
    state.last_limit_at = now()
    return state.paused_until


def resume(session: Session) -> None:
    """Clear the pause immediately (manual "retry now")."""
    state = _state(session)
    state.paused_until = None
    state.pause_reason = None


def paused_until(session: Session) -> datetime | None:
    """Return the pause expiry if currently paused, else None."""
    state = session.get(LLMState, 1)
    if state and state.paused_until and state.paused_until > now():
        return state.paused_until
    return None


def get_status(session: Session) -> dict[str, Any]:
    """Status for the UI banner and queue page."""
    state = session.get(LLMState, 1)
    until = paused_until(session)
    counts = dict(
        session.execute(
            select(LLMQueueItem.status, func.count()).group_by(LLMQueueItem.status)
        ).all()
    )
    return {
        "paused": until is not None,
        "paused_until": until,
        "reason": state.pause_reason if (state and until) else None,
        "last_limit_at": state.last_limit_at if state else None,
        "queue": {k: int(v) for k, v in counts.items()},
    }


def recover_running(session: Session) -> int:
    """After a crash/restart, put 'running' items back to 'pending'."""
    res = session.execute(
        update(LLMQueueItem).where(LLMQueueItem.status == "running").values(status="pending")
    )
    return int(res.rowcount or 0)


def _claim_next(session: Session) -> LLMQueueItem | None:
    item = session.execute(
        select(LLMQueueItem)
        .where(LLMQueueItem.status == "pending")
        .order_by(LLMQueueItem.priority, LLMQueueItem.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    ).scalar_one_or_none()
    if item is not None:
        item.status = "running"
    return item


class QueueWorker:
    """Drains the queue one item at a time, honouring the global pause."""

    def __init__(self, service: LLMService, handlers: dict[str, Handler]) -> None:
        self.service = service
        self.handlers = handlers

    async def drain(self, max_items: int | None = None) -> dict[str, int]:
        """Process pending items until empty, paused, or ``max_items`` reached."""
        stats = {"done": 0, "failed": 0, "retried": 0, "paused": 0}
        processed = 0
        while max_items is None or processed < max_items:
            with session_scope() as s:
                if paused_until(s):
                    stats["paused"] = 1
                    break
                item = _claim_next(s)
                if item is None:
                    break
                item_id, task, payload = item.id, item.task, dict(item.payload)
            processed += 1
            handler = self.handlers.get(task)
            try:
                if handler is None:
                    raise RuntimeError(f"No handler registered for task '{task}'")
                await handler(self.service, payload)
            except LLMLimitError as e:
                kind = "auth" if isinstance(e, LLMAuthError) else "limit"
                with session_scope() as s:
                    s.execute(
                        update(LLMQueueItem)
                        .where(LLMQueueItem.id == item_id)
                        .values(status="pending", last_error=f"{kind}: {e}"[:2000])
                    )
                    until = pause(s, str(e)[:500], self.service.settings.llm_limit_retry_minutes)
                log.warning("LLM %s error; pausing queue until %s: %s", kind, until, e)
                stats["paused"] = 1
                break
            except Exception as e:  # noqa: BLE001 - isolate per-item failures
                with session_scope() as s:
                    row = s.get(LLMQueueItem, item_id)
                    assert row is not None
                    row.attempts += 1
                    row.last_error = str(e)[:2000]
                    row.status = "failed" if row.attempts >= MAX_ATTEMPTS else "pending"
                    stats["failed" if row.status == "failed" else "retried"] += 1
                log.exception("LLM queue item %s (%s) failed", item_id, task)
            else:
                with session_scope() as s:
                    s.execute(
                        update(LLMQueueItem)
                        .where(LLMQueueItem.id == item_id)
                        .values(status="done", last_error=None)
                    )
                stats["done"] += 1
        return stats
