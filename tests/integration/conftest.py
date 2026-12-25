"""Testcontainers Postgres (pgvector) with Alembic migrations applied."""

from __future__ import annotations

import math
import os
import zlib
from collections.abc import Iterator

import pytest
from sqlalchemy import create_engine, text

from temutesenta import db as db_module
from temutesenta.config import ROOT_DIR, get_settings

TABLES = (
    "source_fetches",
    "discovery_runs",
    "resumes",
    "llm_state",
    "llm_queue",
    "llm_cache",
    "llm_calls",
    "job_scores",
    "jobs",
)


def _docker_available() -> bool:
    try:
        import docker

        docker.from_env().ping()
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.fixture(scope="session")
def pg_url() -> Iterator[str]:
    if not _docker_available():
        pytest.skip("Docker not available — integration tests skipped")
    from alembic import command
    from alembic.config import Config
    from testcontainers.community.postgres import PostgresContainer

    with PostgresContainer("pgvector/pgvector:pg16", driver="psycopg") as pg:
        url = pg.get_connection_url()
        os.environ["DATABASE_URL"] = url
        get_settings.cache_clear()
        cfg = Config(str(ROOT_DIR / "alembic.ini"))
        cfg.set_main_option("script_location", str(ROOT_DIR / "migrations"))
        command.upgrade(cfg, "head")
        yield url


@pytest.fixture(autouse=True)
def clean_db(pg_url: str) -> Iterator[None]:
    engine = create_engine(pg_url)
    db_module.configure(engine)
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY CASCADE"))
    yield
    engine.dispose()


class FakeEmbedder:
    """Deterministic bag-of-words embeddings (no model download)."""

    model_name = "fake"

    def embed(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * 384
            for w in t.lower().split():
                v[zlib.crc32(w.strip(".,").encode()) % 384] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def settings(tmp_path):
    """Settings with a temporary profile.yaml and resumes/ folder."""
    from temutesenta.config import Settings

    profile = tmp_path / "profile.yaml"
    profile.write_text(
        "titles: [Software Engineer, Backend Engineer, ML Engineer, Data Engineer]\n"
    )
    resumes = tmp_path / "resumes"
    resumes.mkdir()
    (resumes / "backend.txt").write_text(
        "Backend engineer. Python, distributed systems, Postgres, FastAPI, backend services."
    )
    (resumes / "sales.txt").write_text("Account executive. Enterprise sales, quota, pipeline.")
    return Settings(  # type: ignore[call-arg]
        _env_file=None, anthropic_api_key=None, profile_file=profile, resumes_dir=resumes
    )
