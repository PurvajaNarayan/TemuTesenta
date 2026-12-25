"""Playwright fallback adapter for career pages that have no public API.

Only used for companies.yaml entries with ``ats: custom``. Loads the page in a headless
browser (so JS-rendered lists work), then extracts jobs with the configured CSS
selectors. Never used for LinkedIn/Indeed/Glassdoor.
"""

from __future__ import annotations

import hashlib
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from temutesenta.schemas import JobPosting
from temutesenta.sources.base import JobSource
from temutesenta.sources.util import looks_remote

BLOCKED_HOSTS = ("linkedin.com", "indeed.com", "glassdoor.com")


class CustomPageSource(JobSource):
    """Extract jobs from a custom careers page using CSS selectors."""

    ats = "custom"

    async def fetch(self) -> list[JobPosting]:
        url = self.company.url
        if not url or not self.company.selectors:
            raise ValueError(f"custom company {self.company.company} needs url and selectors")
        host = urlparse(url).hostname or ""
        if any(host == b or host.endswith("." + b) for b in BLOCKED_HOSTS):
            raise ValueError(f"Refusing to scrape {host}: job boards are not allowed")
        html = await self._render(url)
        return self.parse_html(html, url)

    async def _render(self, url: str) -> str:
        from playwright.async_api import async_playwright

        assert self.company.selectors is not None
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            try:
                page = await browser.new_page()
                await page.goto(url, wait_until="domcontentloaded", timeout=45_000)
                try:
                    await page.wait_for_selector(self.company.selectors.job, timeout=20_000)
                except Exception:  # noqa: BLE001 - empty page is a valid result
                    pass
                return await page.content()
            finally:
                await browser.close()

    def parse_html(self, html: str, base_url: str) -> list[JobPosting]:
        """Pure parsing step (testable with saved HTML)."""
        sel = self.company.selectors
        assert sel is not None
        soup = BeautifulSoup(html, "html.parser")
        jobs: list[JobPosting] = []
        seen: set[str] = set()
        for el in soup.select(sel.job):
            title_el = el.select_one(sel.title)
            link_el = el if el.name == "a" and el.has_attr("href") else el.select_one(sel.link)
            if not title_el or not link_el or not link_el.get("href"):
                continue
            href = urljoin(base_url, str(link_el["href"]))
            if href in seen:
                continue
            seen.add(href)
            loc_el = el.select_one(sel.location) if sel.location else None
            location = loc_el.get_text(" ", strip=True) if loc_el else None
            jobs.append(
                self._posting(
                    external_id=f"{self.company.id}:{hashlib.sha1(href.encode()).hexdigest()[:16]}",
                    title=title_el.get_text(" ", strip=True),
                    location=location,
                    remote=looks_remote(location),
                    description="",
                    apply_url=href,
                    posted_at=None,
                )
            )
        return jobs
