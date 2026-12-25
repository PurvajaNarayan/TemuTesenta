"""FastAPI application: feed, LLM status/usage, settings, discovery runs."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select
from sqlalchemy.orm import Session

from temutesenta.config import LLM_TASKS, get_settings
from temutesenta.db import get_db
from temutesenta.feed import query_feed
from temutesenta.llm import queue as llm_queue
from temutesenta.models import DiscoveryRun, Job, SourceFetch
from temutesenta.profile import load_profile, scan_resumes
from temutesenta.runtime import Runtime
from temutesenta.schemas import JobOut
from temutesenta.usage import usage_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Start the scheduler on boot, stop it on shutdown."""
    runtime = Runtime.create(get_settings())
    app.state.runtime = runtime
    if not getattr(app.state, "disable_scheduler", False):
        runtime.start_scheduler()
    yield
    runtime.shutdown()


app = FastAPI(title="TemuTesenta", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DB = Annotated[Session, Depends(get_db)]


def runtime(request: Request) -> Runtime:
    return request.app.state.runtime  # type: ignore[no-any-return]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# ---------------- Feed ----------------


@app.get("/jobs", response_model=list[JobOut])
def list_jobs(
    db: DB,
    window: Literal["24h", "36h"] = "24h",
    tier: Literal["A", "B", "hidden", "unscored", "all"] | None = None,
    min_score: Annotated[int | None, Query(ge=0, le=100)] = None,
    remote: bool | None = None,
    company: str | None = None,
    include_filtered: bool = False,
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
) -> list[JobOut]:
    """Ranked fresh jobs. Default: Tier A and B only (below Tier B is hidden)."""
    return query_feed(
        db,
        get_settings(),
        window=window,
        tier=tier,
        min_score=min_score,
        remote=remote,
        company=company,
        include_filtered=include_filtered,
        limit=limit,
    )


@app.get("/jobs/{job_id}")
def get_job(job_id: int, db: DB) -> dict[str, Any]:
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return {
        "id": job.id,
        "company": job.company,
        "title": job.title,
        "location": job.location,
        "remote": job.remote,
        "description": job.description,
        "apply_url": job.apply_url,
        "posted_at": job.posted_at,
        "first_seen_at": job.first_seen_at,
        "is_open": job.is_open,
        "salary": job.salary,
        "rule_passed": job.rule_passed,
        "rule_reasons": job.rule_reasons,
    }


# ---------------- Discovery ----------------


@app.post("/discovery/run")
async def trigger_discovery(rt: Annotated[Runtime, Depends(runtime)]) -> dict[str, Any]:
    """Start a discovery run in the background (it also runs on the scheduler)."""
    if rt.discovery_lock.locked():
        return {"status": "already running"}
    rt.spawn(rt.discover())
    return {"status": "started"}


@app.get("/discovery/runs")
def discovery_runs(db: DB, limit: int = 10) -> list[dict[str, Any]]:
    runs = (
        db.execute(select(DiscoveryRun).order_by(DiscoveryRun.id.desc()).limit(limit))
        .scalars()
        .all()
    )
    out = []
    for r in runs:
        fetches = db.execute(select(SourceFetch).where(SourceFetch.run_id == r.id)).scalars().all()
        out.append(
            {
                "id": r.id,
                "started_at": r.started_at,
                "finished_at": r.finished_at,
                "status": r.status,
                "stats": r.stats,
                "fetches": [
                    {
                        "company": f.company,
                        "ats": f.ats,
                        "ok": f.ok,
                        "found": f.jobs_found,
                        "new": f.jobs_new,
                        "closed": f.jobs_closed,
                        "error": f.error,
                        "duration_ms": f.duration_ms,
                    }
                    for f in fetches
                ],
            }
        )
    return out


# ---------------- LLM ----------------


@app.get("/llm/status")
def llm_status(db: DB) -> dict[str, Any]:
    """Pause state (for the 'usage limit reached' banner) and queue counts."""
    s = get_settings()
    status = llm_queue.get_status(db)
    status["routes"] = {task: s.route_for(task) for task in LLM_TASKS}
    status["fallback"] = s.llm_fallback
    return status


@app.post("/llm/resume")
async def llm_resume(db: DB, rt: Annotated[Runtime, Depends(runtime)]) -> dict[str, str]:
    """Clear the pause and retry the queue now."""
    llm_queue.resume(db)
    db.commit()
    rt.spawn(rt.drain())
    return {"status": "resumed"}


@app.get("/llm/usage")
def llm_usage(db: DB, days: Annotated[int, Query(ge=1, le=90)] = 14) -> dict[str, Any]:
    return usage_summary(db, days)


# ---------------- Profile (read-only; edit profile.yaml and resumes/) ----------------


@app.get("/profile")
def get_profile() -> dict[str, Any]:
    """Titles from profile.yaml and the readable resumes in the resumes/ folder."""
    s = get_settings()
    return {
        "titles": load_profile(s.profile_file).titles,
        "resumes": [r.name for r in scan_resumes(s.resumes_dir)],
        "profile_file": str(s.profile_file),
        "resumes_dir": str(s.resumes_dir),
    }


@app.get("/config")
def app_config() -> dict[str, Any]:
    s = get_settings()
    return {
        "tier_a_min": s.tier_a_min,
        "tier_b_min": s.tier_b_min,
        "llm_score_top_n": s.llm_score_top_n,
        "discovery_interval_minutes": s.discovery_interval_minutes,
    }
