"""Aggregations over llm_calls for the usage page."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Integer, cast, func, select
from sqlalchemy.orm import Session

from temutesenta.models import LLMCall


def usage_summary(session: Session, days: int = 14) -> dict[str, Any]:
    """Calls per day by task, failure rate, avg latency, limit errors and cache hits."""
    since = datetime.now(UTC) - timedelta(days=days)
    day = func.date_trunc("day", LLMCall.created_at).label("day")
    real = ~LLMCall.cache_hit

    per_day = session.execute(
        select(day, LLMCall.task, func.count().label("calls"))
        .where(LLMCall.created_at >= since)
        .group_by(day, LLMCall.task)
        .order_by(day)
    ).all()

    by_task = session.execute(
        select(
            LLMCall.task,
            LLMCall.provider,
            LLMCall.model,
            func.count().label("calls"),
            func.sum(cast(real, Integer)).label("real_calls"),
            func.sum(cast(LLMCall.cache_hit, Integer)).label("cache_hits"),
            func.sum(cast(real & ~LLMCall.success, Integer)).label("failures"),
            func.sum(cast(LLMCall.limit_error, Integer)).label("limit_errors"),
            func.avg(LLMCall.latency_ms).filter(real & LLMCall.success).label("avg_latency_ms"),
            func.sum(LLMCall.input_chars).label("input_chars"),
            func.sum(LLMCall.output_chars).label("output_chars"),
        )
        .where(LLMCall.created_at >= since)
        .group_by(LLMCall.task, LLMCall.provider, LLMCall.model)
        .order_by(LLMCall.task)
    ).all()

    tasks = []
    totals = {"calls": 0, "real_calls": 0, "cache_hits": 0, "failures": 0, "limit_errors": 0}
    for r in by_task:
        real_calls = int(r.real_calls or 0)
        failures = int(r.failures or 0)
        row = {
            "task": r.task,
            "provider": r.provider,
            "model": r.model,
            "calls": int(r.calls),
            "real_calls": real_calls,
            "cache_hits": int(r.cache_hits or 0),
            "failures": failures,
            "failure_rate": round(failures / real_calls, 3) if real_calls else 0.0,
            "limit_errors": int(r.limit_errors or 0),
            "avg_latency_ms": round(float(r.avg_latency_ms), 1) if r.avg_latency_ms else None,
            "input_chars": int(r.input_chars or 0),
            "output_chars": int(r.output_chars or 0),
        }
        tasks.append(row)
        for k in totals:
            totals[k] += row[k]
    totals["failure_rate"] = (
        round(totals["failures"] / totals["real_calls"], 3) if totals["real_calls"] else 0.0
    )

    recent_errors = session.execute(
        select(LLMCall.created_at, LLMCall.task, LLMCall.error, LLMCall.limit_error)
        .where(LLMCall.success.is_(False))
        .order_by(LLMCall.created_at.desc())
        .limit(20)
    ).all()

    return {
        "days": days,
        "per_day": [
            {"day": r.day.date().isoformat(), "task": r.task, "calls": int(r.calls)}
            for r in per_day
        ],
        "by_task": tasks,
        "totals": totals,
        "recent_errors": [
            {"at": r.created_at, "task": r.task, "error": r.error, "limit_error": r.limit_error}
            for r in recent_errors
        ],
    }
