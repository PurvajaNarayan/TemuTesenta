"""Upsert fetched jobs and mark jobs that left a feed as closed."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from temutesenta.models import Job
from temutesenta.schemas import JobPosting

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_SENIORITY_NOISE = re.compile(r"\b(i{1,3}|iv|v|\d)\b")


def normalize(text: str | None) -> str:
    """Lowercase, strip punctuation and collapse whitespace."""
    return _NON_ALNUM.sub(" ", (text or "").lower()).strip()


def dedup_hash(company: str, title: str, location: str | None) -> str:
    """Hash of company + normalized title + normalized location (cross-source duplicates)."""
    key = "|".join([normalize(company), normalize(title), normalize(location)])
    return hashlib.sha256(key.encode()).hexdigest()


@dataclass
class IngestResult:
    """Outcome of ingesting one company's feed."""

    seen: int
    new_ids: list[int]
    closed: int


_MAX_LEN = {"title": 512, "location": 512, "salary": 255, "company": 255, "apply_url": 2048}


def _fit_columns(p: JobPosting) -> dict[str, str | None]:
    """Clip over-long fields (e.g. Workday jobs listing dozens of locations) to column size."""
    out: dict[str, str | None] = {}
    for field, limit in _MAX_LEN.items():
        value = getattr(p, field)
        if value is not None and len(value) > limit:
            out[field] = value[: limit - 1] + "…"
    return out


def upsert_jobs(session: Session, postings: list[JobPosting], run_ts: datetime) -> list[int]:
    """Insert new jobs / refresh existing ones. Returns ids of newly inserted jobs.

    Existing rows keep their ``first_seen_at``, ``posted_at`` and non-empty
    ``description`` (Workday only fetches details for recent jobs).
    """
    if not postings:
        return []
    # De-duplicate within the batch (some feeds list the same id twice).
    unique = {(p.source, p.external_id): p for p in postings}
    rows = [
        {
            **p.model_dump(),
            **_fit_columns(p),
            "dedup_hash": dedup_hash(p.company, p.title, p.location),
            "first_seen_at": run_ts,
            "last_seen_at": run_ts,
            "is_open": True,
            "rule_reasons": [],
        }
        for p in unique.values()
    ]
    new_ids: list[int] = []
    for i in range(0, len(rows), 500):
        stmt = insert(Job).values(rows[i : i + 500])
        ex = stmt.excluded
        stmt = stmt.on_conflict_do_update(
            constraint="uq_jobs_source_external_id",
            set_={
                "title": ex.title,
                "location": ex.location,
                "remote": ex.remote,
                "apply_url": ex.apply_url,
                "salary": func.coalesce(ex.salary, Job.salary),
                "description": func.coalesce(func.nullif(ex.description, ""), Job.description),
                "posted_at": func.coalesce(Job.posted_at, ex.posted_at),
                "dedup_hash": ex.dedup_hash,
                "last_seen_at": ex.last_seen_at,
                "is_open": True,
                "closed_at": None,
            },
        ).returning(Job.id, Job.first_seen_at)
        for job_id, first_seen in session.execute(stmt).all():
            if first_seen == run_ts:
                new_ids.append(job_id)
    return new_ids


def close_missing(session: Session, source: str, company_slug: str, run_ts: datetime) -> int:
    """Mark open jobs of this company/source not seen in this run as closed."""
    res = session.execute(
        update(Job)
        .where(
            Job.source == source,
            Job.company_slug == company_slug,
            Job.is_open.is_(True),
            Job.last_seen_at < run_ts,
        )
        .values(is_open=False, closed_at=run_ts)
    )
    return int(res.rowcount or 0)


def ingest_company(
    session: Session, source: str, company_slug: str, postings: list[JobPosting], run_ts: datetime
) -> IngestResult:
    """Upsert a company's full feed and close jobs that disappeared from it."""
    new_ids = upsert_jobs(session, postings, run_ts)
    closed = close_missing(session, source, company_slug, run_ts)
    return IngestResult(seen=len(postings), new_ids=new_ids, closed=closed)
