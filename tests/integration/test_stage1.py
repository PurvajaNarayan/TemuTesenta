"""End-to-end Stage 1 tests on a real Postgres + pgvector (Testcontainers)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from temutesenta.db import session_scope
from temutesenta.feed import query_feed
from temutesenta.ingest import ingest_company
from temutesenta.llm import queue as q
from temutesenta.llm.base import LLMProvider
from temutesenta.llm.errors import LLMLimitError
from temutesenta.llm.service import LLMService
from temutesenta.llm.store import DBStore
from temutesenta.matching.scoring import score_job_handler
from temutesenta.models import Job, JobScore, LLMQueueItem, Resume, SourceFetch
from temutesenta.pipeline import run_discovery
from temutesenta.schemas import JobPosting
from temutesenta.sources import CompanyConfig, JobSource
from temutesenta.usage import usage_summary

pytestmark = pytest.mark.integration
NOW = datetime.now(UTC)


def posting(
    ext: str, title: str, company: str = "Acme", slug: str = "acme", **kw: Any
) -> JobPosting:
    return JobPosting(
        source=kw.pop("source", "greenhouse"),
        external_id=ext,
        company=company,
        company_slug=slug,
        title=title,
        location=kw.pop("location", "New York, NY"),
        description=kw.pop("description", f"{title}. Python backend distributed systems."),
        apply_url=f"https://example.com/{ext}",
        posted_at=kw.pop("posted_at", NOW - timedelta(hours=2)),
        **kw,
    )


FEEDS: dict[str, list[JobPosting]] = {}


class FakeSource(JobSource):
    async def fetch(self) -> list[JobPosting]:
        if self.company.id == "broken":
            raise RuntimeError("boom")
        return list(FEEDS[self.company.id])


def fake_factory(company, client, settings):
    return FakeSource(company, client)


COMPANIES = [
    CompanyConfig(company="Acme", ats="greenhouse", id="acme"),
    CompanyConfig(company="Globex", ats="lever", id="globex"),
    CompanyConfig(company="Broken", ats="ashby", id="broken"),
]


@pytest.fixture(autouse=True)
def feeds():
    FEEDS.clear()
    FEEDS["acme"] = [
        posting("1", "Backend Engineer"),
        posting("2", "ML Engineer"),
        posting("3", "Account Executive"),  # fails title rule
        posting("4", "Platform Engineer", posted_at=NOW - timedelta(days=10)),  # stale posting
    ]
    FEEDS["globex"] = [
        posting("g1", "Software Engineer, Python", company="Globex", slug="globex", source="lever"),
    ]


class ScriptedProvider(LLMProvider):
    name = "claude_code"

    def __init__(
        self, model: str, scores: dict[str, int] | None = None, fail: Exception | None = None
    ):
        super().__init__(model)
        self.scores = scores or {}
        self.fail = fail
        self.calls = 0

    async def complete(self, task, system, user, json_schema):
        self.calls += 1
        if self.fail:
            raise self.fail
        score = next((s for k, s in self.scores.items() if f"Title: {k}\n" in user), 50)
        return (
            f'{{"match_score": {score}, "matched_must_haves": ["Python"], '
            f'"missing_must_haves": ["Go"], "dealbreakers": [], '
            f'"one_line_reason": "score {score}"}}'
        )


def service_with(settings, provider: ScriptedProvider) -> LLMService:
    return LLMService(settings, DBStore(), lambda p, m: provider)


SCORES = {"Backend Engineer": 88, "ML Engineer": 65, "Software Engineer, Python": 40}


# ---------------------------------------------------------------- ingest


def test_upsert_is_idempotent_and_closes_missing():
    t1 = datetime.now(UTC)
    feed = [posting("1", "Backend Engineer"), posting("2", "ML Engineer")]
    with session_scope() as s:
        r1 = ingest_company(s, "greenhouse", "acme", feed, t1)
    with session_scope() as s:
        r2 = ingest_company(s, "greenhouse", "acme", feed, t1 + timedelta(minutes=5))
    assert len(r1.new_ids) == 2 and r2.new_ids == [] and r2.closed == 0

    with session_scope() as s:
        r3 = ingest_company(s, "greenhouse", "acme", feed[:1], t1 + timedelta(minutes=10))
        assert r3.closed == 1
    with session_scope() as s:
        assert s.scalar(select(func.count()).select_from(Job)) == 2
        closed = s.execute(select(Job).where(Job.external_id == "2")).scalar_one()
        assert closed.is_open is False and closed.closed_at is not None
        first_seen = s.execute(select(Job.first_seen_at).where(Job.external_id == "1")).scalar_one()
        assert first_seen == t1  # first_seen_at preserved across runs

    with session_scope() as s:  # job comes back → reopened, not duplicated
        r4 = ingest_company(s, "greenhouse", "acme", feed, t1 + timedelta(minutes=15))
        assert r4.new_ids == []
    with session_scope() as s:
        assert s.execute(select(Job.is_open).where(Job.external_id == "2")).scalar_one() is True


def test_empty_description_does_not_overwrite():
    t1 = datetime.now(UTC)
    with session_scope() as s:
        ingest_company(s, "workday", "acme", [posting("w1", "Engineer", description="Full JD")], t1)
    with session_scope() as s:
        ingest_company(
            s,
            "workday",
            "acme",
            [posting("w1", "Engineer", description="")],
            t1 + timedelta(minutes=1),
        )
    with session_scope() as s:
        assert s.execute(select(Job.description)).scalar_one() == "Full JD"


# ---------------------------------------------------------------- discovery


async def test_discovery_rerun_no_duplicates_and_error_isolation(settings, embedder):
    r1 = await run_discovery(settings, embedder, companies=COMPANIES, source_factory=fake_factory)
    r2 = await run_discovery(settings, embedder, companies=COMPANIES, source_factory=fake_factory)

    assert r1["ok"] == 2 and r1["failed"] == 1 and r1["new"] == 5
    assert r2["new"] == 0
    assert r1["queued_for_scoring"] == 3  # 2 fresh rule-passing Acme jobs + 1 Globex
    assert r2["queued_for_scoring"] == 0  # never queued twice

    with session_scope() as s:
        assert s.scalar(select(func.count()).select_from(Job)) == 5
        assert s.scalar(select(func.count()).select_from(LLMQueueItem)) == 3
        err = (
            s.execute(select(SourceFetch).where(SourceFetch.company == "Broken")).scalars().first()
        )
        assert err is not None and not err.ok and "boom" in (err.error or "")
        ae = s.execute(select(Job).where(Job.title == "Account Executive")).scalar_one()
        assert ae.rule_passed is False and ae.rule_reasons
        stale = s.execute(select(Job).where(Job.title == "Platform Engineer")).scalar_one()
        assert stale.embedding is None  # outside freshness window → not embedded/scored
        be = s.execute(select(Job).where(Job.title == "Backend Engineer")).scalar_one()
        assert be.embedding is not None and be.similarity is not None
        assert be.best_resume is not None and be.best_resume.name == "backend"
        assert s.scalar(select(func.count()).select_from(Resume)) == 2


async def test_top_n_limits_scoring(settings, embedder):
    settings.llm_score_top_n = 1
    r = await run_discovery(settings, embedder, companies=COMPANIES, source_factory=fake_factory)
    assert r["queued_for_scoring"] == 1


# ---------------------------------------------------------------- scoring + feed


async def test_scoring_tiers_and_feed(settings, embedder):
    await run_discovery(settings, embedder, companies=COMPANIES, source_factory=fake_factory)
    provider = ScriptedProvider("haiku", SCORES)
    worker = q.QueueWorker(service_with(settings, provider), {"job_scoring": score_job_handler})
    stats = await worker.drain()
    assert stats["done"] == 3 and provider.calls == 3

    # Second drain and re-discovery don't re-score.
    await run_discovery(settings, embedder, companies=COMPANIES, source_factory=fake_factory)
    await worker.drain()
    assert provider.calls == 3

    with session_scope() as s:
        feed = query_feed(s, settings, window="24h")
        assert [(j.title, j.tier) for j in feed] == [
            ("Backend Engineer", "A"),
            ("ML Engineer", "B"),
        ]
        top = feed[0]
        assert top.match_score == 88 and top.one_line_reason == "score 88"
        assert top.matched_must_haves == ["Python"] and top.missing_must_haves == ["Go"]

        everything = query_feed(s, settings, window="36h", tier="all")
        assert {j.tier for j in everything} == {"A", "B", "hidden"}
        assert [j.title for j in query_feed(s, settings, tier="A")] == ["Backend Engineer"]
        assert [j.title for j in query_feed(s, settings, tier="hidden")] == [
            "Software Engineer, Python"
        ]
        assert query_feed(s, settings, tier="all", min_score=60, company="acme")
        assert all(j.company == "Acme" for j in query_feed(s, settings, tier="all", company="acm"))
        # stale posting never appears even with include_filtered
        assert "Platform Engineer" not in {
            j.title for j in query_feed(s, settings, tier="all", include_filtered=True)
        }

        usage = usage_summary(s)
        assert usage["totals"]["real_calls"] == 3 and usage["totals"]["failures"] == 0
        assert usage["by_task"][0]["task"] == "job_scoring"
        assert usage["per_day"][0]["calls"] == 3


async def test_threshold_change_retiers_without_llm(settings, embedder):
    await run_discovery(settings, embedder, companies=COMPANIES, source_factory=fake_factory)
    await q.QueueWorker(
        service_with(settings, ScriptedProvider("haiku", SCORES)),
        {"job_scoring": score_job_handler},
    ).drain()
    settings.tier_a_min, settings.tier_b_min = 90, 30
    with session_scope() as s:
        feed = query_feed(s, settings)
        assert [(j.title, j.tier) for j in feed] == [
            ("Backend Engineer", "B"),
            ("ML Engineer", "B"),
            ("Software Engineer, Python", "B"),
        ]


# ---------------------------------------------------------------- limits


async def test_limit_error_pauses_and_keeps_work(settings, embedder):
    await run_discovery(settings, embedder, companies=COMPANIES, source_factory=fake_factory)
    failing = ScriptedProvider("haiku", fail=LLMLimitError("Claude AI usage limit reached"))
    worker = q.QueueWorker(service_with(settings, failing), {"job_scoring": score_job_handler})

    stats = await worker.drain()
    assert stats["paused"] == 1 and failing.calls == 1
    with session_scope() as s:
        status = q.get_status(s)
        assert status["paused"] is True and "usage limit" in status["reason"]
        assert status["queue"] == {"pending": 3}  # nothing dropped
        assert s.scalar(select(func.count()).select_from(JobScore)) == 0

    await worker.drain()  # still paused → provider not called
    assert failing.calls == 1

    failing.fail = None  # limit resets
    with session_scope() as s:
        q.resume(s)
    stats = await worker.drain()
    assert stats["done"] == 3
    with session_scope() as s:
        assert usage_summary(s)["totals"]["limit_errors"] == 1


async def test_pause_expires_automatically(settings):
    with session_scope() as s:
        q.pause(s, "limit", minutes=60)
        state = s.get(q.LLMState, 1)
        state.paused_until = datetime.now(UTC) - timedelta(seconds=1)
    with session_scope() as s:
        assert q.get_status(s)["paused"] is False


async def test_queue_priority_order(settings):
    order: list[str] = []

    async def record(service, payload):
        order.append(payload["name"])

    with session_scope() as s:
        q.enqueue(s, "email_sorting", "e1", {"name": "email"})
        q.enqueue(s, "job_scoring", "s1", {"name": "score"})
        q.enqueue(s, "resume_tailoring", "t1", {"name": "tailor"})
        q.enqueue(s, "app_answers", "a1", {"name": "answers"})
        assert q.enqueue(s, "job_scoring", "s1", {"name": "dup"}) is False
    handlers = {
        t: record for t in ("email_sorting", "job_scoring", "resume_tailoring", "app_answers")
    }
    await q.QueueWorker(service_with(settings, ScriptedProvider("haiku")), handlers).drain()
    assert order == ["tailor", "answers", "score", "email"]


async def test_failing_item_retried_then_failed(settings):
    async def broken(service, payload):
        raise ValueError("bad item")

    with session_scope() as s:
        q.enqueue(s, "job_scoring", "x", {})
    await q.QueueWorker(
        service_with(settings, ScriptedProvider("haiku")), {"job_scoring": broken}
    ).drain()
    with session_scope() as s:
        item = s.execute(select(LLMQueueItem)).scalar_one()
        assert item.status == "failed" and item.attempts == q.MAX_ATTEMPTS


# ---------------------------------------------------------------- API


def test_api_endpoints(settings, monkeypatch):
    from temutesenta.api.main import app

    app.state.disable_scheduler = True
    with session_scope() as s:
        ingest_company(
            s, "greenhouse", "acme", [posting("1", "Backend Engineer")], datetime.now(UTC)
        )
        job = s.execute(select(Job)).scalar_one()
        job.rule_passed = True
        s.add(
            JobScore(
                job_id=job.id,
                match_score=91,
                one_line_reason="great",
                provider="claude_code",
                model="haiku",
                matched_must_haves=[],
                missing_must_haves=[],
                dealbreakers=[],
            )
        )

    with TestClient(app) as client:
        jobs = client.get("/jobs", params={"window": "24h"}).json()
        assert jobs[0]["tier"] == "A" and jobs[0]["one_line_reason"] == "great"
        assert client.get("/jobs", params={"window": "7d"}).status_code == 422
        assert client.get(f"/jobs/{jobs[0]['id']}").json()["description"]

        status = client.get("/llm/status").json()
        assert status["paused"] is False and status["routes"]["job_scoring"].startswith(
            "claude_code"
        )
        assert "by_task" in client.get("/llm/usage").json()

        profile = client.get("/profile").json()
        assert "titles" in profile and "resumes" in profile


async def test_jobs_not_in_first_run_top_n_are_never_scored_later(settings, embedder):
    settings.llm_score_top_n = 1
    await run_discovery(settings, embedder, companies=COMPANIES, source_factory=fake_factory)
    r2 = await run_discovery(settings, embedder, companies=COMPANIES, source_factory=fake_factory)
    assert r2["queued_for_scoring"] == 0
    FEEDS["acme"].append(posting("5", "Data Engineer"))
    r3 = await run_discovery(settings, embedder, companies=COMPANIES, source_factory=fake_factory)
    assert r3["new"] == 1 and r3["queued_for_scoring"] == 1


async def test_no_resumes_means_listed_but_not_scored(settings, embedder):
    for f in settings.resumes_dir.iterdir():
        f.unlink()
    r = await run_discovery(settings, embedder, companies=COMPANIES, source_factory=fake_factory)
    assert r["resumes"] == 0 and r["queued_for_scoring"] == 0
    with session_scope() as s:
        titles = {j.title for j in query_feed(s, settings, tier="unscored")}
        assert titles == {"Backend Engineer", "ML Engineer", "Software Engineer, Python"}


async def test_resume_changes_are_synced(settings, embedder):
    await run_discovery(settings, embedder, companies=COMPANIES, source_factory=fake_factory)
    (settings.resumes_dir / "sales.txt").unlink()
    (settings.resumes_dir / "ml.md").write_text("ML engineer. PyTorch, model training, LLMs.")
    r = await run_discovery(settings, embedder, companies=COMPANIES, source_factory=fake_factory)
    assert r["resumes"] == 2
    with session_scope() as s:
        assert set(s.execute(select(Resume.name)).scalars()) == {"backend", "ml"}


async def test_scoring_uses_matched_resume_text(settings, embedder):
    await run_discovery(settings, embedder, companies=COMPANIES, source_factory=fake_factory)
    seen: list[str] = []

    class Capture(ScriptedProvider):
        async def complete(self, task, system, user, json_schema):
            seen.append(user)
            return await super().complete(task, system, user, json_schema)

    await q.QueueWorker(service_with(settings, Capture("haiku", SCORES)),
                        {"job_scoring": score_job_handler}).drain()
    backend_prompt = next(u for u in seen if "Title: Backend Engineer\n" in u)
    assert "CANDIDATE RESUME:\nBackend engineer. Python" in backend_prompt
    assert "TARGET TITLES: Software Engineer, Backend Engineer" in backend_prompt
    with session_scope() as s:
        score = s.execute(select(JobScore).join(Job).where(Job.title == "Backend Engineer")
                          ).scalar_one()
        assert score.resume_id is not None


def test_overlong_location_is_clipped(clean_db):
    from temutesenta.ingest import upsert_jobs

    p = posting("long-loc", "Software Engineer", location="; ".join(f"City {i}, Country" for i in range(100)))
    with session_scope() as s:
        [job_id] = upsert_jobs(s, [p], datetime.now(UTC))
        loc = s.get(Job, job_id).location
    assert len(loc) == 512 and loc.endswith("…")
