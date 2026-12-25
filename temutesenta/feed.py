"""Freshness rules and the ranked job feed query."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal

from sqlalchemy import ColumnElement, and_, or_, select
from sqlalchemy.orm import Session, selectinload

from temutesenta.config import Settings
from temutesenta.matching.scoring import tier_for
from temutesenta.models import Job, JobScore
from temutesenta.schemas import JobOut

Window = Literal["24h", "36h"]
WINDOWS: dict[str, timedelta] = {"24h": timedelta(hours=24), "36h": timedelta(hours=36)}


def window_start(window: str, now: datetime | None = None) -> datetime:
    """Start of the freshness window."""
    if window not in WINDOWS:
        raise ValueError(f"window must be one of {list(WINDOWS)}")
    return (now or datetime.now(UTC)) - WINDOWS[window]


def is_new(first_seen_at: datetime, posted_at: datetime | None, start: datetime) -> bool:
    """A job is new only if first_seen_at AND posted_at (when present) are inside the window."""
    return first_seen_at >= start and (posted_at is None or posted_at >= start)


def fresh_clause(start: datetime) -> ColumnElement[bool]:
    """SQL version of :func:`is_new`."""
    return and_(
        Job.first_seen_at >= start,
        or_(Job.posted_at.is_(None), Job.posted_at >= start),
    )


def query_feed(
    session: Session,
    settings: Settings,
    *,
    window: str = "24h",
    tier: str | None = None,
    min_score: int | None = None,
    remote: bool | None = None,
    company: str | None = None,
    include_filtered: bool = False,
    limit: int = 200,
) -> list[JobOut]:
    """Ranked feed of open, fresh jobs.

    ``tier``: ``A``, ``B``, ``hidden``, ``unscored`` or ``all``. Default shows A and B.
    Cross-source duplicates (same dedup_hash) are collapsed, keeping the best-scored one.
    """
    start = window_start(window)
    stmt = (
        select(Job)
        .outerjoin(JobScore, JobScore.job_id == Job.id)
        .options(selectinload(Job.score), selectinload(Job.best_resume))
        .where(Job.is_open.is_(True), fresh_clause(start))
    )
    if not include_filtered:
        stmt = stmt.where(Job.rule_passed.is_(True))
    if remote is not None:
        stmt = stmt.where(Job.remote.is_(remote))
    if company:
        stmt = stmt.where(Job.company.ilike(f"%{company}%"))
    if min_score is not None:
        stmt = stmt.where(JobScore.match_score >= min_score)
    stmt = stmt.order_by(
        JobScore.match_score.desc().nulls_last(), Job.similarity.desc().nulls_last(), Job.id
    )

    wanted = (
        {"A", "B"} if not tier else ({"A", "B", "hidden", "unscored"} if tier == "all" else {tier})
    )
    out: list[JobOut] = []
    seen_hashes: set[str] = set()
    for job in session.execute(stmt).scalars():
        if job.dedup_hash in seen_hashes:
            continue
        sc = job.score
        t = tier_for(sc.match_score if sc else None, settings.tier_a_min, settings.tier_b_min)
        if t not in wanted:
            continue
        seen_hashes.add(job.dedup_hash)
        out.append(
            JobOut(
                id=job.id,
                source=job.source,
                company=job.company,
                title=job.title,
                location=job.location,
                remote=job.remote,
                apply_url=job.apply_url,
                posted_at=job.posted_at,
                first_seen_at=job.first_seen_at,
                salary=job.salary,
                similarity=job.similarity,
                resume=job.best_resume.name if job.best_resume else None,
                tier=t,
                match_score=sc.match_score if sc else None,
                matched_must_haves=sc.matched_must_haves if sc else [],
                missing_must_haves=sc.missing_must_haves if sc else [],
                dealbreakers=sc.dealbreakers if sc else [],
                one_line_reason=sc.one_line_reason if sc else None,
                rule_reasons=job.rule_reasons or [],
            )
        )
        if len(out) >= limit:
            break
    return out
