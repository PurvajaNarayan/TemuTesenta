"""Shared test helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from temutesenta.config import Settings

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> Any:
    """Load a saved JSON API response."""
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture
def settings() -> Settings:
    """Settings isolated from the developer's .env."""
    return Settings(_env_file=None, anthropic_api_key=None)  # type: ignore[call-arg]
