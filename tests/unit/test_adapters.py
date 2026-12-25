"""Adapter tests against saved real API responses (HTTP mocked with respx)."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest
import respx

from temutesenta.pipeline import fetch_all
from temutesenta.sources import CompanyConfig, build_source, load_companies
from temutesenta.sources.ashby import AshbySource
from temutesenta.sources.custom import CustomPageSource
from temutesenta.sources.greenhouse import GreenhouseSource
from temutesenta.sources.lever import LeverSource, format_salary
from temutesenta.sources.workday import WorkdaySource
from tests.conftest import FIXTURES, load_fixture


@pytest.fixture
async def client():
    async with httpx.AsyncClient() as c:
        yield c


@respx.mock
async def test_greenhouse(client):
    route = respx.get("https://boards-api.greenhouse.io/v1/boards/discord/jobs").mock(
        return_value=httpx.Response(200, json=load_fixture("greenhouse_jobs.json"))
    )
    src = GreenhouseSource(CompanyConfig(company="Discord", ats="greenhouse", id="discord"), client)
    jobs = await src.fetch()

    assert route.calls[0].request.url.params["content"] == "true"
    assert len(jobs) == 3
    j = jobs[0]
    assert j.source == "greenhouse" and j.company == "Discord" and j.company_slug == "discord"
    assert j.external_id == "8945798002"
    assert j.title == "Account Executive, Media & Entertainment"
    assert j.location.startswith("Los Angeles")
    assert j.apply_url == "https://job-boards.greenhouse.io/discord/jobs/8945798002"
    assert j.posted_at == datetime(2026, 11, 20, 2, 12, tzinfo=UTC)  # first_published, in UTC
    assert "<" not in j.description and "&lt;" not in j.description
    assert "Discord" in j.description


@respx.mock
async def test_lever(client):
    route = respx.get("https://api.lever.co/v0/postings/matchgroup").mock(
        return_value=httpx.Response(200, json=load_fixture("lever_postings.json"))
    )
    src = LeverSource(CompanyConfig(company="Match Group", ats="lever", id="matchgroup"), client)
    jobs = await src.fetch()

    assert route.calls[0].request.url.params["mode"] == "json"
    assert [j.title for j in jobs] == [
        "Android Engineer III",
        "Android Engineer Intern",
        "Back-end Engineer, Product (Go)",
    ]
    j = jobs[0]
    assert j.external_id == "cb977666-1e41-4098-ad9c-6ab387e56a7a"
    assert j.location == "New York, New York"
    assert j.remote is False  # hybrid
    assert j.salary == "USD 150,000–180,000 per-year-salary"
    assert j.apply_url.endswith("/apply")
    assert j.posted_at is not None and j.posted_at.tzinfo is not None
    assert "Responsibilities" in j.description  # lists are included


def test_lever_salary_formats():
    assert format_salary(None) is None
    assert format_salary(
        {"min": 47, "max": 47, "currency": "USD", "interval": "per-hour-wage"}
    ) == ("USD 47 per-hour-wage")


@respx.mock
async def test_lever_error_payload_raises(client):
    respx.get("https://api.lever.co/v0/postings/nope").mock(
        return_value=httpx.Response(200, json={"ok": False, "error": "Document not found"})
    )
    src = LeverSource(CompanyConfig(company="Nope", ats="lever", id="nope"), client)
    with pytest.raises(ValueError):
        await src.fetch()


@respx.mock
async def test_ashby(client):
    route = respx.get("https://api.ashbyhq.com/posting-api/job-board/linear").mock(
        return_value=httpx.Response(200, json=load_fixture("ashby_jobs.json"))
    )
    src = AshbySource(CompanyConfig(company="Linear", ats="ashby", id="linear"), client)
    jobs = await src.fetch()

    assert route.calls[0].request.url.params["includeCompensation"] == "true"
    assert len(jobs) == 3
    j = jobs[0]
    assert j.external_id == "d3bc1ced-3ce4-4086-a050-555055dbb1ff"
    assert j.title == "Senior / Staff Fullstack Engineer"
    assert j.remote is True
    assert j.location == "Europe"
    assert j.apply_url.endswith("/application")
    assert j.posted_at == datetime(2021, 4, 27, 20, 13, 45, 158000, tzinfo=UTC)
    assert j.description.startswith("At Linear")


@respx.mock
async def test_ashby_skips_unlisted(client):
    data = load_fixture("ashby_jobs.json")
    data["jobs"][1]["isListed"] = False
    respx.get("https://api.ashbyhq.com/posting-api/job-board/linear").mock(
        return_value=httpx.Response(200, json=data)
    )
    jobs = await AshbySource(
        CompanyConfig(company="Linear", ats="ashby", id="linear"), client
    ).fetch()
    assert len(jobs) == 2


WD = CompanyConfig(
    company="Adobe", ats="workday", id="adobe", wd="wd5", site="external_experienced"
)
WD_BASE = "https://adobe.wd5.myworkdayjobs.com/wday/cxs/adobe/external_experienced"


@respx.mock
async def test_workday_list_and_detail(client):
    listing = respx.post(f"{WD_BASE}/jobs").mock(
        return_value=httpx.Response(200, json=load_fixture("workday_jobs.json"))
    )
    detail_path = "/job/San-Jose/Sr-Software-Development-Engineer_R173872"
    detail = respx.get(f"{WD_BASE}{detail_path}").mock(
        return_value=httpx.Response(200, json=load_fixture("workday_job_detail.json"))
    )
    # The other recent job's detail fails → must not break the company fetch.
    respx.get(f"{WD_BASE}/job/San-Francisco/Senior-Software-Development-Engineer_R171470").mock(
        return_value=httpx.Response(404)
    )

    src = WorkdaySource(WD, client, detail_lookback_days=3, request_delay_s=0)
    jobs = await src.fetch()

    body = listing.calls[0].request.read()
    assert b'"offset": 0' in body or b'"offset":0' in body
    assert len(jobs) == 3
    by_title = {j.title: j for j in jobs}
    sr = by_title["Sr. Software Development Engineer"]
    assert detail.called
    assert sr.external_id == f"adobe:{detail_path}"
    assert sr.description and "backend" in sr.description.lower()
    assert sr.posted_at == datetime(2026, 12, 21, tzinfo=UTC)  # exact startDate from detail
    assert sr.apply_url.startswith("https://adobe.wd5.myworkdayjobs.com/external_experienced/job/")
    # "Posted 5 Days Ago" is outside the lookback → no detail call, empty description
    assert by_title["Payroll Analyst"].description == ""


@respx.mock
async def test_workday_paginates(client):
    page = load_fixture("workday_jobs.json")
    first = {
        "total": 25,
        "jobPostings": [
            {
                **page["jobPostings"][2],
                "externalPath": f"/job/x/Job_{i}",
                "postedOn": "Posted 30+ Days Ago",
            }
            for i in range(20)
        ],
    }
    second = {
        "total": 25,
        "jobPostings": [
            {
                **page["jobPostings"][2],
                "externalPath": f"/job/x/Job_{i}",
                "postedOn": "Posted 30+ Days Ago",
            }
            for i in range(20, 25)
        ],
    }
    route = respx.post(f"{WD_BASE}/jobs").mock(
        side_effect=[httpx.Response(200, json=first), httpx.Response(200, json=second)]
    )
    jobs = await WorkdaySource(WD, client, request_delay_s=0).fetch()
    assert route.call_count == 2
    assert len(jobs) == 25


def test_workday_requires_site(client):
    with pytest.raises(ValueError):
        WorkdaySource(CompanyConfig(company="X", ats="workday", id="x"), client)


def test_custom_parse_html(client):
    cfg = CompanyConfig.model_validate(
        {
            "company": "Example",
            "ats": "custom",
            "id": "example",
            "url": "https://example.com/careers",
            "selectors": {
                "job": "li.job-listing",
                "title": "a.job-title",
                "link": "a.job-title",
                "location": ".job-location",
            },
        }
    )
    jobs = CustomPageSource(cfg, client).parse_html(
        (FIXTURES / "custom_careers.html").read_text(), cfg.url
    )
    assert [j.title for j in jobs] == ["Backend Engineer", "ML Engineer"]  # dedup + skip no-link
    assert jobs[0].apply_url == "https://example.com/careers/123"
    assert jobs[0].remote is True
    assert jobs[1].location == "New York, NY"
    assert all(j.external_id.startswith("example:") for j in jobs)


async def test_custom_refuses_job_boards(client):
    cfg = CompanyConfig.model_validate(
        {
            "company": "LI",
            "ats": "custom",
            "id": "li",
            "url": "https://www.linkedin.com/jobs",
            "selectors": {"job": "li", "title": "a", "link": "a"},
        }
    )
    with pytest.raises(ValueError, match="not allowed"):
        await CustomPageSource(cfg, client).fetch()


@respx.mock
async def test_retries_on_5xx(client):
    route = respx.get("https://boards-api.greenhouse.io/v1/boards/discord/jobs").mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json={"jobs": []})]
    )
    src = GreenhouseSource(CompanyConfig(company="Discord", ats="greenhouse", id="discord"), client)
    assert await src.fetch() == []
    assert route.call_count == 2


@respx.mock
async def test_fetch_all_isolates_failures(client, settings):
    respx.get("https://boards-api.greenhouse.io/v1/boards/discord/jobs").mock(
        return_value=httpx.Response(200, json=load_fixture("greenhouse_jobs.json"))
    )
    respx.get("https://boards-api.greenhouse.io/v1/boards/broken/jobs").mock(
        return_value=httpx.Response(404)
    )
    companies = [
        CompanyConfig(company="Broken", ats="greenhouse", id="broken"),
        CompanyConfig(company="Discord", ats="greenhouse", id="discord"),
    ]
    outcomes = await fetch_all(companies, settings, client, build_source)
    assert outcomes[0].postings is None and "404" in (outcomes[0].error or "")
    assert outcomes[1].postings is not None and len(outcomes[1].postings) == 3


def test_seed_companies_yaml_is_valid(settings):
    companies = load_companies(settings.companies_file)
    assert len(companies) == 20
    assert {c.ats for c in companies} == {"greenhouse", "lever", "ashby", "workday"}
    assert all(c.wd and c.site for c in companies if c.ats == "workday")


@respx.mock
async def test_retry_after_is_honoured(client):
    from temutesenta.sources import util

    route = respx.get("https://boards-api.greenhouse.io/v1/boards/discord/jobs").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "0"}),  # 0s, not 1s backoff
            httpx.Response(200, json={"jobs": []}),
        ]
    )
    src = GreenhouseSource(CompanyConfig(company="Discord", ats="greenhouse", id="discord"), client)
    assert await src.fetch() == []
    assert route.call_count == 2
    assert (
        util._retry_after(
            httpx.HTTPStatusError(
                "x",
                request=httpx.Request("GET", "http://x"),
                response=httpx.Response(429, headers={"Retry-After": "120"}),
            )
        )
        == 60.0
    )
