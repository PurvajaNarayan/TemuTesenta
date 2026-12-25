"""Application configuration loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent

#: Every LLM task name the app knows about, mapped to its .env routing variable.
LLM_TASKS: dict[str, str] = {
    "job_scoring": "llm_job_scoring",
    "job_analysis": "llm_job_analysis",
    "email_sorting": "llm_email_sorting",
    "resume_tailoring": "llm_resume_tailoring",
    "app_answers": "llm_app_answers",
    "cover_letter": "llm_cover_letter",
}


class Settings(BaseSettings):
    """Typed settings. Every field can be overridden by an env var of the same name."""

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    database_url: str = "postgresql+psycopg://temu:temu@localhost:5433/temutesenta"

    # LLM routing ("provider:model")
    llm_job_scoring: str = "claude_code:haiku"
    llm_job_analysis: str = "claude_code:haiku"
    llm_email_sorting: str = "claude_code:haiku"
    llm_resume_tailoring: str = "claude_code:haiku"
    llm_app_answers: str = "claude_code:haiku"
    llm_cover_letter: str = "claude_code:sonnet"
    llm_fallback: str = "none"
    llm_limit_retry_minutes: int = 60

    claude_cli_path: str = "claude"
    claude_max_concurrency: int = Field(default=1, ge=1, le=2)
    claude_timeout_seconds: int = 180
    claude_max_retries: int = 2

    anthropic_api_key: str | None = None
    anthropic_max_tokens: int = 4096

    # Your profile and resumes
    profile_file: Path = ROOT_DIR / "profile.yaml"
    resumes_dir: Path = ROOT_DIR / "resumes"

    # Discovery
    companies_file: Path = ROOT_DIR / "companies.yaml"
    discovery_interval_minutes: int = 180
    discovery_run_on_startup: bool = True
    http_concurrency: int = 5
    http_timeout_seconds: float = 30.0
    workday_max_pages: int = 10
    workday_detail_lookback_days: int = 3

    # Matching
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    llm_score_top_n: int = 100
    tier_a_min: int = 80
    tier_b_min: int = 60

    api_host: str = "127.0.0.1"
    api_port: int = 8000

    def route_for(self, task: str) -> str:
        """Return the raw "provider:model" route string for a task."""
        if task not in LLM_TASKS:
            raise KeyError(f"Unknown LLM task: {task}")
        return str(getattr(self, LLM_TASKS[task]))


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()
