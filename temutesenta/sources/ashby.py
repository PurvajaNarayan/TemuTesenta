"""Ashby public job board API adapter."""

from __future__ import annotations

from typing import Any

from temutesenta.schemas import JobPosting
from temutesenta.sources.base import JobSource
from temutesenta.sources.util import html_to_text, looks_remote, parse_iso, request_json

API = "https://api.ashbyhq.com/posting-api/job-board/{id}"


class AshbySource(JobSource):
    """GET api.ashbyhq.com/posting-api/job-board/{id}?includeCompensation=true"""

    ats = "ashby"

    async def fetch(self) -> list[JobPosting]:
        data = await request_json(
            self.client,
            "GET",
            API.format(id=self.company.id),
            params={"includeCompensation": "true"},
        )
        return [self.parse_job(j) for j in data.get("jobs", []) if j.get("isListed", True)]

    def parse_job(self, j: dict[str, Any]) -> JobPosting:
        """Map one Ashby job to a JobPosting."""
        locations = [j.get("location")] + [
            s.get("location") for s in j.get("secondaryLocations") or [] if isinstance(s, dict)
        ]
        location = "; ".join(x for x in locations if x) or None
        comp = j.get("compensation") or {}
        salary = comp.get("scrapeableCompensationSalarySummary") or comp.get(
            "compensationTierSummary"
        )
        return self._posting(
            external_id=j["id"],
            title=(j.get("title") or "").strip(),
            location=location,
            remote=bool(j.get("isRemote"))
            or (j.get("workplaceType") or "").lower() == "remote"
            or looks_remote(location),
            description=j.get("descriptionPlain") or html_to_text(j.get("descriptionHtml")),
            apply_url=j.get("applyUrl") or j.get("jobUrl", ""),
            posted_at=parse_iso(j.get("publishedAt")),
            salary=salary,
        )
