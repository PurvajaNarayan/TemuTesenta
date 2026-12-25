"""JobSource base class and company config model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from temutesenta.schemas import JobPosting

ATS = Literal["greenhouse", "lever", "ashby", "workday", "custom"]


class CustomSelectors(BaseModel):
    """CSS selectors for the Playwright fallback adapter."""

    job: str
    title: str
    link: str
    location: str | None = None


class CompanyConfig(BaseModel):
    """One entry in companies.yaml."""

    model_config = ConfigDict(extra="forbid")

    company: str
    ats: ATS
    id: str
    site: str | None = None
    wd: str | None = None
    url: str | None = None
    selectors: CustomSelectors | None = None
    enabled: bool = Field(default=True)


class JobSource(ABC):
    """Fetches all currently open jobs for one company from one ATS."""

    ats: str = "base"

    def __init__(self, company: CompanyConfig, client: httpx.AsyncClient) -> None:
        self.company = company
        self.client = client

    @abstractmethod
    async def fetch(self) -> list[JobPosting]:
        """Return every open job on the board (the full feed, for close detection)."""

    def _posting(self, **kw: object) -> JobPosting:
        """Build a JobPosting pre-filled with source/company fields."""
        return JobPosting(
            source=self.ats,
            company=self.company.company,
            company_slug=self.company.id,
            **kw,  # type: ignore[arg-type]
        )
