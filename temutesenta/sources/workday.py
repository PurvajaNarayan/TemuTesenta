"""Workday CXS (public career site JSON) adapter."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from temutesenta.schemas import JobPosting
from temutesenta.sources.base import CompanyConfig, JobSource
from temutesenta.sources.util import (
    html_to_text,
    looks_remote,
    parse_iso,
    parse_relative_date,
    request_json,
)

log = logging.getLogger(__name__)
PAGE_SIZE = 20
#: Workday rate-limits aggressively, so requests are paced and retried patiently.
REQUEST_DELAY_S = 1.0
ATTEMPTS = 5
BACKOFF_S = 3.0


class WorkdaySource(JobSource):
    """POST {tenant}.{wd}.myworkdayjobs.com/wday/cxs/{tenant}/{site}/jobs (paginated).

    The list endpoint has no descriptions, so details are fetched only for jobs posted
    within ``detail_lookback_days`` (older jobs can't be "new" anyway).
    """

    ats = "workday"

    def __init__(
        self,
        company: CompanyConfig,
        client: httpx.AsyncClient,
        max_pages: int = 10,
        detail_lookback_days: int = 3,
        detail_concurrency: int = 1,
        request_delay_s: float = REQUEST_DELAY_S,
    ) -> None:
        super().__init__(company, client)
        if not company.wd or not company.site:
            raise ValueError(f"Workday company {company.company} needs 'wd' and 'site'")
        tenant = company.id
        self.host = f"https://{tenant}.{company.wd}.myworkdayjobs.com"
        self.api_base = f"{self.host}/wday/cxs/{tenant}/{company.site}"
        self.max_pages = max_pages
        self.detail_lookback = timedelta(days=detail_lookback_days)
        self._detail_sem = asyncio.Semaphore(detail_concurrency)
        self.request_delay_s = request_delay_s

    async def fetch(self) -> list[JobPosting]:
        postings: list[dict[str, Any]] = []
        offset, total = 0, None
        for page_no in range(self.max_pages):
            if page_no:
                await asyncio.sleep(self.request_delay_s)
            data = await request_json(
                self.client,
                "POST",
                f"{self.api_base}/jobs",
                json_body={
                    "appliedFacets": {},
                    "limit": PAGE_SIZE,
                    "offset": offset,
                    "searchText": "",
                },
                attempts=ATTEMPTS,
                backoff_s=BACKOFF_S,
            )
            page = data.get("jobPostings") or []
            if total is None:
                total = int(data.get("total") or 0)
            postings.extend(page)
            offset += PAGE_SIZE
            if not page or offset >= (total or 0):
                break

        now = datetime.now(UTC)
        jobs = [self.parse_listing(p, now) for p in postings if p.get("externalPath")]
        cutoff = now - self.detail_lookback
        recent = [j for j in jobs if j.posted_at and j.posted_at >= cutoff]
        details = await asyncio.gather(*(self._detail(j) for j in recent), return_exceptions=True)
        by_id = {j.external_id: j for j in jobs}
        for d in details:
            if isinstance(d, JobPosting):
                by_id[d.external_id] = d
            elif isinstance(d, Exception):
                log.warning("Workday detail fetch failed for %s: %s", self.company.company, d)
        return list(by_id.values())

    def parse_listing(self, p: dict[str, Any], now: datetime | None = None) -> JobPosting:
        """Map a list-endpoint posting (no description yet)."""
        path = p["externalPath"]
        location = p.get("locationsText")
        return self._posting(
            external_id=f"{self.company.id}:{path}",
            title=(p.get("title") or "").strip(),
            location=location,
            remote=looks_remote(location, p.get("remoteType")),
            description="",
            apply_url=f"{self.host}/{self.company.site}{path}",
            posted_at=parse_relative_date(p.get("postedOn"), now),
        )

    async def _detail(self, job: JobPosting) -> JobPosting:
        path = job.external_id.split(":", 1)[1]
        async with self._detail_sem:
            await asyncio.sleep(self.request_delay_s)
            data = await request_json(
                self.client, "GET", f"{self.api_base}{path}", attempts=ATTEMPTS, backoff_s=BACKOFF_S
            )
        return self.merge_detail(job, data)

    @staticmethod
    def merge_detail(job: JobPosting, data: dict[str, Any]) -> JobPosting:
        """Merge the detail endpoint (description, exact start date, location)."""
        info = data.get("jobPostingInfo") or {}
        location = info.get("location") or job.location
        additional = info.get("additionalLocations") or []
        if additional:
            location = "; ".join([location or "", *additional]).strip("; ")
        return job.model_copy(
            update={
                "description": html_to_text(info.get("jobDescription")),
                "location": location,
                "remote": job.remote or looks_remote(location, info.get("remoteType")),
                "posted_at": parse_iso(info.get("startDate")) or job.posted_at,
                "apply_url": info.get("externalUrl") or job.apply_url,
            }
        )
