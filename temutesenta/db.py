"""Database engine and session helpers (SQLAlchemy 2.0)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from temutesenta.config import get_settings


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


@lru_cache
def get_engine(url: str | None = None) -> Engine:
    """Create (once) the SQLAlchemy engine."""
    return create_engine(url or get_settings().database_url, pool_pre_ping=True)


_session_factory: sessionmaker[Session] | None = None


def configure(engine: Engine) -> None:
    """Point the session factory at a specific engine (used by tests)."""
    global _session_factory
    _session_factory = sessionmaker(bind=engine, expire_on_commit=False)


def session_factory() -> sessionmaker[Session]:
    """Return the configured session factory, creating the default one if needed."""
    global _session_factory
    if _session_factory is None:
        configure(get_engine())
    assert _session_factory is not None
    return _session_factory


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope: commit on success, rollback on error."""
    session = session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a session."""
    with session_scope() as s:
        yield s
