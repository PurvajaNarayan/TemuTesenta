"""Detect a company's ATS from its careers URL and print a companies.yaml entry.

Usage:
    uv run python scripts/detect_ats.py https://jobs.lever.co/palantir
    uv run python scripts/detect_ats.py https://www.example.com/careers --company "Example"

First matches the URL itself; if that fails, downloads the page once and looks for
embedded Greenhouse/Lever/Ashby/Workday links.
"""

from __future__ import annotations

import argparse
import re
import sys
from typing import Any

import httpx
import yaml

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "greenhouse",
        re.compile(
            r"(?:boards|job-boards)(?:\.eu)?\.greenhouse\.io/(?:embed/job_board\?for=)?([A-Za-z0-9_-]+)"
        ),
    ),
    ("greenhouse", re.compile(r"boards-api\.greenhouse\.io/v1/boards/([A-Za-z0-9_-]+)")),
    ("lever", re.compile(r"jobs(?:\.eu)?\.lever\.co/([A-Za-z0-9_.-]+)")),
    ("lever", re.compile(r"api\.lever\.co/v0/postings/([A-Za-z0-9_.-]+)")),
    ("ashby", re.compile(r"jobs\.ashbyhq\.com/([A-Za-z0-9_.%-]+)")),
    ("ashby", re.compile(r"api\.ashbyhq\.com/posting-api/job-board/([A-Za-z0-9_.-]+)")),
    (
        "workday",
        re.compile(
            r"([A-Za-z0-9_-]+)\.(wd\d+)\.myworkdayjobs\.com/(?:wday/cxs/[^/]+/)?(?:[a-z]{2}-[A-Z]{2}/)?([A-Za-z0-9_-]+)"
        ),
    ),
]

IGNORED_SLUGS = {"embed", "v1", "api", "jobs", "job", "en-us"}


def detect(text: str) -> dict[str, Any] | None:
    """Return {ats, id, [wd, site]} for the first ATS pattern found in ``text``."""
    for ats, pat in PATTERNS:
        for m in pat.finditer(text):
            if ats == "workday":
                tenant, wd, site = m.groups()
                return {"ats": "workday", "id": tenant, "wd": wd, "site": site}
            slug = m.group(1)
            if slug.lower() not in IGNORED_SLUGS:
                return {"ats": ats, "id": slug}
    return None


def detect_url(url: str, fetch: bool = True, timeout: float = 20.0) -> dict[str, Any] | None:
    """Detect from the URL, falling back to scanning the page HTML."""
    found = detect(url)
    if found or not fetch:
        return found
    headers = {"User-Agent": "TemuTesenta/0.1 (ATS detector)"}
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        resp = client.get(url)
        return detect(str(resp.url)) or detect(resp.text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url")
    parser.add_argument("--company", help="Display name (defaults to the domain)")
    parser.add_argument("--no-fetch", action="store_true", help="Only inspect the URL itself")
    args = parser.parse_args(argv)

    found = detect_url(args.url, fetch=not args.no_fetch)
    if not found:
        print(
            "Could not detect a supported ATS. Use `ats: custom` with CSS selectors.",
            file=sys.stderr,
        )
        return 1
    company = args.company or str(found["id"]).replace("-", " ").title()
    entry = {"company": company, **found}
    print(yaml.safe_dump([entry], sort_keys=False, default_flow_style=None).strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
