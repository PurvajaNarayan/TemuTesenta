"""Greenhouse public job board API adapter."""

from __future__ import annotations

from typing import Any

from temutesenta.schemas import JobPosting
from temutesenta.sources.base import JobSource
from temutesenta.sources.util import html_to_text, looks_remote, parse_iso, request_json

API = "https://boards-api.greenhouse.io/v1/boards/{id}/jobs"


class GreenhouseSource(JobSource):
    """GET boards-api.greenhouse.io/v1/boards/{id}/jobs?content=true"""

    ats = "greenhouse"

    async def fetch(self) -> list[JobPosting]:
        data = await request_json(
            self.client, "GET", API.format(id=self.company.id), params={"content": "true"}
        )
        return [self.parse_job(j) for j in data.get("jobs", [])]

    def parse_job(self, j: dict[str, Any]) -> JobPosting:
        """Map one Greenhouse job object to a JobPosting.

        ``posted_at`` uses ``first_published`` when present, else ``updated_at``.
        ``content`` is HTML-escaped HTML, so it is unescaped before stripping tags.
        """
        location = (j.get("location") or {}).get("name")
        return self._posting(
            external_id=str(j["id"]),
            title=j.get("title", "").strip(),
            location=location,
            remote=looks_remote(location),
            description=html_to_text(j.get("content"), unescape_first=True),
            apply_url=j.get("absolute_url", ""),
            posted_at=parse_iso(j.get("first_published")) or parse_iso(j.get("updated_at")),
            salary=None,
        )
