"""Shared helpers for adapters: HTML → text, remote detection, dates, polite HTTP."""

from __future__ import annotations

import html
import re
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from bs4 import BeautifulSoup
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

USER_AGENT = "TemuTesenta/0.1 (personal job search assistant; low volume)"


_BLOCK_TAGS = ["p", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section"]


def html_to_text(raw: str | None, unescape_first: bool = False) -> str:
    """Convert an HTML fragment to readable plain text."""
    if not raw:
        return ""
    if unescape_first:
        raw = html.unescape(raw)
    soup = BeautifulSoup(raw, "html.parser")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for li in soup.find_all("li"):
        li.insert(0, "• ")
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.append("\n")
    text = soup.get_text()
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


_REMOTE = re.compile(r"\bremote\b|\banywhere\b|work from home|\bwfh\b", re.IGNORECASE)


def looks_remote(*texts: str | None) -> bool:
    """Heuristic: does a location/workplace string indicate remote work?"""
    return any(t and _REMOTE.search(t) for t in texts)


def parse_iso(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp into an aware UTC datetime."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def from_epoch_ms(value: int | float | None) -> datetime | None:
    """Convert epoch milliseconds to aware UTC datetime."""
    if value is None:
        return None
    return datetime.fromtimestamp(value / 1000, tz=UTC)


_RELATIVE = re.compile(r"(\d+)\+?\s*(day|days|hour|hours|week|weeks|month|months)\s*ago", re.I)


def parse_relative_date(text: str | None, now: datetime | None = None) -> datetime | None:
    """Parse Workday-style strings: "Posted Today", "Posted Yesterday", "Posted 2 Days Ago",
    "Posted 30+ Days Ago". Returns an aware UTC datetime (start of that day for day units).
    """
    if not text:
        return None
    now = now or datetime.now(UTC)
    t = text.strip().lower()
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if "today" in t or "just posted" in t:
        return today
    if "yesterday" in t:
        return today - timedelta(days=1)
    m = _RELATIVE.search(t)
    if not m:
        return None
    n, unit = int(m.group(1)), m.group(2).lower()
    if unit.startswith("hour"):
        return now - timedelta(hours=n)
    if unit.startswith("day"):
        return today - timedelta(days=n)
    if unit.startswith("week"):
        return today - timedelta(weeks=n)
    return today - timedelta(days=30 * n)


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


def _retry_after(exc: BaseException | None) -> float | None:
    """Seconds from a 429/503 ``Retry-After`` header (numeric form only), capped at 60."""
    if isinstance(exc, httpx.HTTPStatusError):
        value = exc.response.headers.get("Retry-After", "")
        if value.strip().isdigit():
            return min(float(value), 60.0)
    return None


async def request_json(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    attempts: int = 3,
    backoff_s: float = 1.0,
) -> Any:
    """HTTP request with retries on network errors, 429 and 5xx.

    Waits use exponential backoff, or the server's ``Retry-After`` (capped at 60s)
    when it sends one.
    """
    exp = wait_exponential(multiplier=backoff_s, min=backoff_s, max=30)

    def wait(rs: RetryCallState) -> float:
        exc = rs.outcome.exception() if rs.outcome else None
        retry_after = _retry_after(exc)
        return retry_after if retry_after is not None else exp(rs)

    async for attempt in AsyncRetrying(
        retry=retry_if_exception(_retryable),
        stop=stop_after_attempt(attempts),
        wait=wait,
        reraise=True,
    ):
        with attempt:
            resp = await client.request(method, url, json=json_body, params=params)
            resp.raise_for_status()
            return resp.json()
    raise RuntimeError("unreachable")  # pragma: no cover


def make_client(timeout_s: float = 30.0) -> httpx.AsyncClient:
    """Shared async HTTP client with sane timeouts and a descriptive User-Agent."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_s, connect=10.0),
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        follow_redirects=True,
        limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
    )
