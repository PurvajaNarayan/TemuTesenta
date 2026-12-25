"""Job source adapters and the companies.yaml loader."""

from __future__ import annotations

from pathlib import Path

import httpx
import yaml

from temutesenta.config import Settings
from temutesenta.sources.ashby import AshbySource
from temutesenta.sources.base import CompanyConfig, JobSource
from temutesenta.sources.custom import CustomPageSource
from temutesenta.sources.greenhouse import GreenhouseSource
from temutesenta.sources.lever import LeverSource
from temutesenta.sources.workday import WorkdaySource

__all__ = ["CompanyConfig", "JobSource", "build_source", "load_companies"]


def load_companies(path: Path) -> list[CompanyConfig]:
    """Load and validate companies.yaml (disabled entries are skipped)."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    companies = [CompanyConfig.model_validate(c) for c in data.get("companies") or []]
    return [c for c in companies if c.enabled]


def build_source(
    company: CompanyConfig, client: httpx.AsyncClient, settings: Settings
) -> JobSource:
    """Instantiate the right adapter for a company."""
    match company.ats:
        case "greenhouse":
            return GreenhouseSource(company, client)
        case "lever":
            return LeverSource(company, client)
        case "ashby":
            return AshbySource(company, client)
        case "workday":
            return WorkdaySource(
                company,
                client,
                max_pages=settings.workday_max_pages,
                detail_lookback_days=settings.workday_detail_lookback_days,
            )
        case "custom":
            return CustomPageSource(company, client)
    raise ValueError(f"Unsupported ATS: {company.ats}")
