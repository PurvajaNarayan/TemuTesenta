"""Pydantic models shared across the app (adapter output, LLM output, API I/O)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Tier = Literal["A", "B", "hidden", "unscored"]


class JobPosting(BaseModel):
    """Normalized job produced by every JobSource adapter."""

    source: str
    external_id: str
    company: str
    company_slug: str
    title: str
    location: str | None = None
    remote: bool = False
    description: str = ""
    apply_url: str
    posted_at: datetime | None = None
    salary: str | None = None

    @field_validator("posted_at")
    @classmethod
    def _require_tz(cls, v: datetime | None) -> datetime | None:
        if v is not None and v.tzinfo is None:
            raise ValueError("posted_at must be timezone-aware")
        return v


class JobScoreResult(BaseModel):
    """JSON contract for the job_scoring LLM task."""

    match_score: int = Field(ge=0, le=100)
    matched_must_haves: list[str] = Field(default_factory=list)
    missing_must_haves: list[str] = Field(default_factory=list)
    dealbreakers: list[str] = Field(default_factory=list)
    one_line_reason: str


class JobOut(BaseModel):
    """Job as returned by GET /jobs."""

    id: int
    source: str
    company: str
    title: str
    location: str | None
    remote: bool
    apply_url: str
    posted_at: datetime | None
    first_seen_at: datetime
    salary: str | None
    similarity: float | None
    resume: str | None = None
    tier: Tier
    match_score: int | None = None
    matched_must_haves: list[str] = Field(default_factory=list)
    missing_must_haves: list[str] = Field(default_factory=list)
    dealbreakers: list[str] = Field(default_factory=list)
    one_line_reason: str | None = None
    rule_reasons: list[str] = Field(default_factory=list)
