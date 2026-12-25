"""Process-wide runtime objects: LLM service, queue worker, embedder, scheduler."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from temutesenta.config import Settings
from temutesenta.db import session_scope
from temutesenta.llm.queue import Handler, QueueWorker, recover_running
from temutesenta.llm.service import LLMService
from temutesenta.llm.store import DBStore
from temutesenta.matching.embeddings import Embedder
from temutesenta.matching.scoring import score_job_handler
from temutesenta.pipeline import run_discovery

log = logging.getLogger(__name__)

HANDLERS: dict[str, Handler] = {"job_scoring": score_job_handler}


@dataclass
class Runtime:
    """Holds long-lived objects and guards against overlapping runs."""

    settings: Settings
    service: LLMService
    worker: QueueWorker
    embedder: Embedder
    scheduler: AsyncIOScheduler | None = None
    discovery_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    drain_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_discovery: dict[str, Any] | None = None
    _tasks: set[asyncio.Task[Any]] = field(default_factory=set)

    def spawn(self, coro: Any) -> None:
        """Run a coroutine in the background, keeping a reference until it finishes."""
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    @classmethod
    def create(cls, settings: Settings) -> Runtime:
        service = LLMService(settings, DBStore())
        return cls(
            settings=settings,
            service=service,
            worker=QueueWorker(service, HANDLERS),
            embedder=Embedder(settings.embedding_model),
        )

    async def discover(self) -> dict[str, Any]:
        """Run discovery (skipped if one is already running), then drain the queue."""
        if self.discovery_lock.locked():
            return {"skipped": "discovery already running"}
        async with self.discovery_lock:
            self.last_discovery = await run_discovery(self.settings, self.embedder)
        self.spawn(self.drain())
        return self.last_discovery

    async def drain(self) -> dict[str, int] | None:
        """Drain the LLM queue (skipped if already draining)."""
        if self.drain_lock.locked():
            return None
        async with self.drain_lock:
            return await self.worker.drain()

    def start_scheduler(self) -> None:
        """Discovery every N minutes; queue drain every minute (auto-resumes after a pause)."""
        with session_scope() as s:
            n = recover_running(s)
            if n:
                log.info("Recovered %s interrupted LLM queue items", n)
        sched = AsyncIOScheduler(timezone="UTC")
        first = datetime.now(UTC) + timedelta(seconds=5)
        sched.add_job(
            self.discover,
            "interval",
            minutes=self.settings.discovery_interval_minutes,
            id="discovery",
            max_instances=1,
            coalesce=True,
            next_run_time=first if self.settings.discovery_run_on_startup else None,
        )
        sched.add_job(
            self.drain, "interval", minutes=1, id="llm_drain", max_instances=1, coalesce=True
        )
        sched.start()
        self.scheduler = sched

    def shutdown(self) -> None:
        if self.scheduler:
            self.scheduler.shutdown(wait=False)
