"""Discovery pipeline: fetch → upsert/close → rules → embeddings → enqueue LLM scoring."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
from sqlalchemy import func, select, text, update

from temutesenta.config import Settings
from temutesenta.db import session_scope
from temutesenta.feed import fresh_clause, window_start
from temutesenta.ingest import ingest_company
from temutesenta.llm.queue import enqueue
from temutesenta.matching.embeddings import Embedder, embed_document, job_text
from temutesenta.matching.rules import apply_rules
from temutesenta.models import DiscoveryRun, Job, JobScore, Resume, SourceFetch
from temutesenta.profile import Profile, load_profile, scan_resumes
from temutesenta.schemas import JobPosting
from temutesenta.sources import CompanyConfig, JobSource, build_source, load_companies
from temutesenta.sources.util import make_client

log = logging.getLogger(__name__)

#: Widest freshness window: only jobs that could appear in the feed are embedded/scored.
CANDIDATE_WINDOW = "36h"

SourceFactory = Callable[[CompanyConfig, httpx.AsyncClient, Settings], JobSource]


@dataclass
class FetchOutcome:
    """Result of fetching one company (errors are captured, never raised)."""

    company: CompanyConfig
    postings: list[JobPosting] | None
    error: str | None
    duration_ms: int


async def fetch_all(
    companies: list[CompanyConfig],
    settings: Settings,
    client: httpx.AsyncClient,
    source_factory: SourceFactory = build_source,
) -> list[FetchOutcome]:
    """Fetch every company with limited concurrency and per-company error isolation."""
    sem = asyncio.Semaphore(settings.http_concurrency)
    # Workday tenants share infrastructure that rate-limits per client: one at a time.
    workday_sem = asyncio.Semaphore(1)

    async def one(c: CompanyConfig) -> FetchOutcome:
        start = time.perf_counter()
        ats_sem = workday_sem if c.ats == "workday" else contextlib.nullcontext()
        async with sem, ats_sem:
            try:
                postings = await source_factory(c, client, settings).fetch()
                return FetchOutcome(c, postings, None, _ms(start))
            except Exception as e:  # noqa: BLE001 - isolate failures per company
                log.warning("Fetch failed for %s (%s): %s", c.company, c.ats, e)
                return FetchOutcome(c, None, f"{type(e).__name__}: {e}"[:2000], _ms(start))

    return await asyncio.gather(*(one(c) for c in companies))


def apply_rule_filter(profile: Profile) -> int:
    """Evaluate profile.yaml rules on every open job (cheap; picks up profile edits)."""
    with session_scope() as s:
        jobs = s.execute(select(Job).where(Job.is_open.is_(True))).scalars().all()
        for job in jobs:
            r = apply_rules(job.title, job.location, job.remote, job.description, profile)
            job.rule_passed, job.rule_reasons = r.passed, r.reasons
        return len(jobs)


async def sync_resumes(settings: Settings, embedder: Embedder) -> int:
    """Mirror the resumes/ folder into the resumes table (re-embed only changed files)."""
    files = scan_resumes(settings.resumes_dir)
    with session_scope() as s:
        existing = {r.name: r for r in s.execute(select(Resume)).scalars()}
        for name in set(existing) - {f.name for f in files}:
            s.delete(existing[name])
        changed = [f for f in files if f.name not in existing or existing[f.name].sha256 != f.sha256]
    for f in changed:
        vec = await asyncio.to_thread(embed_document, embedder, f.text)
        with session_scope() as s:
            row = s.execute(select(Resume).where(Resume.name == f.name)).scalar_one_or_none()
            if row is None:
                s.add(Resume(name=f.name, path=str(f.path), sha256=f.sha256, text=f.text,
                             embedding=vec))
            else:
                row.path, row.sha256, row.text, row.embedding = str(f.path), f.sha256, f.text, vec
    if not files:
        log.warning("No resumes in %s: jobs will be listed but not ranked or scored",
                    settings.resumes_dir)
    return len(files)


async def embed_and_rank(embedder: Embedder) -> list[int]:
    """Embed fresh, rule-passing jobs; match every open job to its closest resume.

    Returns the ids of jobs embedded in this run (newly eligible jobs).
    """
    start = window_start(CANDIDATE_WINDOW)
    with session_scope() as s:
        todo = s.execute(
            select(Job.id, Job.title, Job.company, Job.location, Job.description).where(
                Job.is_open.is_(True),
                Job.rule_passed.is_(True),
                Job.embedding.is_(None),
                fresh_clause(start),
            )
        ).all()
    texts = [job_text(t, c, loc, d) for _, t, c, loc, d in todo]
    vectors = await asyncio.to_thread(embedder.embed, texts)

    with session_scope() as s:
        for (job_id, *_), vec in zip(todo, vectors, strict=True):
            s.execute(update(Job).where(Job.id == job_id).values(embedding=vec))
        # Best resume per job by cosine similarity (pgvector <=> is cosine distance).
        s.execute(text("""
            UPDATE jobs j SET similarity = best.sim, best_resume_id = best.rid
            FROM (
                SELECT DISTINCT ON (j2.id) j2.id AS jid, r.id AS rid,
                       1 - (j2.embedding <=> r.embedding) AS sim
                FROM jobs j2 CROSS JOIN resumes r
                WHERE j2.embedding IS NOT NULL AND j2.is_open
                ORDER BY j2.id, sim DESC
            ) best
            WHERE j.id = best.jid
        """))
        if not s.scalar(select(func.count()).select_from(Resume)):
            s.execute(update(Job).values(similarity=None, best_resume_id=None))
    return [job_id for job_id, *_ in todo]


def enqueue_top_n(top_n: int, candidate_ids: list[int]) -> int:
    """Queue LLM scoring for the top-N newly eligible jobs (each job is scored once).

    Candidates are jobs embedded in this run: new jobs, or jobs that just started
    matching your profile. Jobs outside this run's top N are never queued later.
    """
    if not candidate_ids:
        return 0
    with session_scope() as s:
        ids = (
            s.execute(
                select(Job.id)
                .outerjoin(JobScore, JobScore.job_id == Job.id)
                .where(
                    Job.id.in_(candidate_ids),
                    Job.best_resume_id.is_not(None),
                    JobScore.job_id.is_(None),
                )
                .order_by(Job.similarity.desc())
                .limit(top_n)
            )
            .scalars()
            .all()
        )
        return sum(enqueue(s, "job_scoring", f"job_scoring:{i}", {"job_id": i}) for i in ids)


async def run_discovery(
    settings: Settings,
    embedder: Embedder,
    *,
    companies: list[CompanyConfig] | None = None,
    client: httpx.AsyncClient | None = None,
    source_factory: SourceFactory = build_source,
) -> dict[str, Any]:
    """One full discovery run. Safe to re-run: upserts never create duplicates."""
    companies = companies if companies is not None else load_companies(settings.companies_file)
    run_ts = datetime.now(UTC)
    with session_scope() as s:
        run = DiscoveryRun(started_at=run_ts, status="running")
        s.add(run)
        s.flush()
        run_id = run.id

    own_client = client is None
    client = client or make_client(settings.http_timeout_seconds)
    try:
        outcomes = await fetch_all(companies, settings, client, source_factory)
    finally:
        if own_client:
            await client.aclose()

    stats: dict[str, Any] = {
        "companies": len(companies),
        "ok": 0,
        "failed": 0,
        "seen": 0,
        "new": 0,
        "closed": 0,
    }
    for o in outcomes:
        fetch = SourceFetch(
            run_id=run_id,
            company=o.company.company,
            ats=o.company.ats,
            ok=o.postings is not None,
            duration_ms=o.duration_ms,
            error=o.error,
        )
        if o.postings is not None:
            try:
                with session_scope() as s:
                    res = ingest_company(s, o.company.ats, o.company.id, o.postings, run_ts)
                fetch.jobs_found, fetch.jobs_new, fetch.jobs_closed = (
                    res.seen,
                    len(res.new_ids),
                    res.closed,
                )
                stats["ok"] += 1
                stats["seen"] += res.seen
                stats["new"] += len(res.new_ids)
                stats["closed"] += res.closed
            except Exception as e:  # noqa: BLE001
                log.exception("Ingest failed for %s", o.company.company)
                fetch.ok, fetch.error = False, f"ingest: {e}"[:2000]
                stats["failed"] += 1
        else:
            stats["failed"] += 1
        with session_scope() as s:
            s.add(fetch)

    status = "ok"
    try:
        profile = load_profile(settings.profile_file)
        stats["resumes"] = await sync_resumes(settings, embedder)
        stats["rule_evaluated"] = apply_rule_filter(profile)
        embedded = await embed_and_rank(embedder)
        stats["embedded"] = len(embedded)
        stats["queued_for_scoring"] = enqueue_top_n(settings.llm_score_top_n, embedded)
    except Exception as e:  # noqa: BLE001
        log.exception("Matching step failed")
        stats["matching_error"] = str(e)[:500]
        status = "partial"

    with session_scope() as s:
        run_row = s.get(DiscoveryRun, run_id)
        assert run_row is not None
        run_row.finished_at = datetime.now(UTC)
        run_row.status = status
        run_row.stats = stats
    log.info("Discovery run %s finished: %s", run_id, stats)
    return {"run_id": run_id, **stats}


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)
