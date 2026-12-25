"""Lever public postings API adapter."""

from __future__ import annotations

from typing import Any

from temutesenta.schemas import JobPosting
from temutesenta.sources.base import JobSource
from temutesenta.sources.util import from_epoch_ms, html_to_text, looks_remote, request_json

API = "https://api.lever.co/v0/postings/{id}"


def format_salary(rng: dict[str, Any] | None) -> str | None:
    """Format Lever's salaryRange object, e.g. ``USD 150,000–180,000 per-year-salary``."""
    if not rng or rng.get("min") is None:
        return None
    lo, hi = rng.get("min"), rng.get("max")
    span = f"{lo:,}" if hi in (None, lo) else f"{lo:,}–{hi:,}"
    return f"{rng.get('currency', '')} {span} {rng.get('interval', '')}".strip()


class LeverSource(JobSource):
    """GET api.lever.co/v0/postings/{id}?mode=json"""

    ats = "lever"

    async def fetch(self) -> list[JobPosting]:
        data = await request_json(
            self.client, "GET", API.format(id=self.company.id), params={"mode": "json"}
        )
        if not isinstance(data, list):
            raise ValueError(f"Unexpected Lever response: {str(data)[:200]}")
        return [self.parse_job(p) for p in data]

    def parse_job(self, p: dict[str, Any]) -> JobPosting:
        """Map one Lever posting to a JobPosting (description + lists + additional)."""
        cats = p.get("categories") or {}
        location = cats.get("location") or ", ".join(cats.get("allLocations") or []) or None
        parts = [p.get("descriptionPlain") or html_to_text(p.get("description"))]
        for lst in p.get("lists") or []:
            parts.append(f"{lst.get('text', '')}\n{html_to_text(lst.get('content'))}")
        if p.get("additionalPlain"):
            parts.append(p["additionalPlain"])
        workplace = p.get("workplaceType")
        return self._posting(
            external_id=p["id"],
            title=(p.get("text") or "").strip(),
            location=location,
            remote=workplace == "remote" or looks_remote(location),
            description="\n\n".join(x.strip() for x in parts if x and x.strip()),
            apply_url=p.get("applyUrl") or p.get("hostedUrl", ""),
            posted_at=from_epoch_ms(p.get("createdAt")),
            salary=format_salary(p.get("salaryRange")),
        )
