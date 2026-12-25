"""Pure-function tests: text/date helpers, rule filter, freshness, tiers, ATS detection."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from scripts.detect_ats import detect
from temutesenta.feed import is_new, window_start
from temutesenta.ingest import dedup_hash
from temutesenta.matching.embeddings import chunk_words, embed_document
from temutesenta.matching.rules import apply_rules, title_matches
from temutesenta.matching.scoring import tier_for
from temutesenta.profile import Profile, load_profile, scan_resumes
from temutesenta.sources.util import html_to_text, looks_remote, parse_relative_date

NOW = datetime(2026, 12, 22, 15, 30, tzinfo=UTC)
TODAY = datetime(2026, 12, 22, tzinfo=UTC)


def test_relative_dates():
    assert parse_relative_date("Posted Today", NOW) == TODAY
    assert parse_relative_date("Posted Yesterday", NOW) == TODAY - timedelta(days=1)
    assert parse_relative_date("Posted 2 Days Ago", NOW) == TODAY - timedelta(days=2)
    assert parse_relative_date("Posted 30+ Days Ago", NOW) == TODAY - timedelta(days=30)
    assert parse_relative_date("Posted 3 hours ago", NOW) == NOW - timedelta(hours=3)
    assert parse_relative_date("", NOW) is None
    assert parse_relative_date("whenever", NOW) is None


def test_html_to_text():
    text = html_to_text("<p>Hello&nbsp;<b>world</b></p><ul><li>A</li><li>B</li></ul>")
    assert "Hello" in text and "world" in text and "<" not in text
    assert "• A" in text and "• B" in text
    assert html_to_text("&lt;p&gt;Hi&lt;/p&gt;", unescape_first=True) == "Hi"
    assert html_to_text(None) == ""


def test_looks_remote():
    assert looks_remote("Remote - US")
    assert looks_remote(None, "Remote")
    assert not looks_remote("New York, NY", None)
    assert not looks_remote("Remotely Park")  # word boundary


def test_dedup_hash_normalizes():
    assert dedup_hash("Stripe", "Software Engineer, Backend", "New York, NY") == dedup_hash(
        "stripe", "software engineer  backend", "new york ny"
    )


PROFILE = Profile(
    titles=["Software Engineer", "Backend Engineer", "ML Engineer"],
    exclude_titles=["intern", "manager", "staff", "principal"],
    locations=["New York", "United States"],
    remote_ok=True,
    dealbreakers=["security clearance"],
)


def test_title_matching_any_order_and_synonyms():
    assert title_matches("Senior Software Engineer, Backend", PROFILE.titles) == "Software Engineer"
    assert title_matches("Engineer - Backend Platform", PROFILE.titles) == "Backend Engineer"
    assert title_matches("Machine Learning Engineer II", PROFILE.titles) == "ML Engineer"
    assert title_matches("SWE, Infrastructure", PROFILE.titles) == "Software Engineer"
    assert title_matches("Software Development Engineer", PROFILE.titles) == "Software Engineer"
    assert title_matches("Software Engineers (multiple)", PROFILE.titles) == "Software Engineer"
    assert title_matches("Account Executive", PROFILE.titles) is None
    assert title_matches("Software Architect", PROFILE.titles) is None


def test_rules_pass():
    r = apply_rules("Backend Engineer", "New York, NY", False, "Python", PROFILE)
    assert r.passed and r.reasons == []


def test_rules_titles_and_excludes():
    assert not apply_rules("Account Executive", "New York", False, "", PROFILE).passed
    assert not apply_rules("Engineering Manager", "New York", False, "", PROFILE).passed
    assert not apply_rules("Staff Software Engineer", "New York", False, "", PROFILE).passed
    assert not apply_rules("Software Engineer Intern", "New York", False, "", PROFILE).passed
    # "intern" must not match "internal"
    assert apply_rules("Software Engineer, Internal Tools", "New York", False, "", PROFILE).passed
    assert apply_rules("Anything", "NYC", False, "", Profile()).passed  # empty profile = all


def test_rules_location_and_remote():
    assert not apply_rules("Software Engineer", "London, UK", False, "", PROFILE).passed
    assert not apply_rules("Software Engineer", "Remote - Europe", True, "", PROFILE).passed
    assert apply_rules("Software Engineer", "Remote", True, "", PROFILE).passed
    remote_only = PROFILE.model_copy(update={"remote_only": True})
    assert not apply_rules("Software Engineer", "New York", False, "", remote_only).passed
    no_remote = PROFILE.model_copy(update={"remote_ok": False})
    assert not apply_rules("Software Engineer", "Remote", True, "", no_remote).passed


def test_rules_dealbreaker_in_description():
    r = apply_rules("Software Engineer", "New York", False, "Active Security Clearance.", PROFILE)
    assert not r.passed and any("dealbreaker" in x for x in r.reasons)


def test_load_profile(tmp_path):
    p = tmp_path / "profile.yaml"
    p.write_text("titles: [Data Engineer]\nremote_only: true\n")
    prof = load_profile(p)
    assert prof.titles == ["Data Engineer"] and prof.remote_only
    assert load_profile(tmp_path / "missing.yaml") == Profile()


def test_scan_resumes(tmp_path):
    from docx import Document

    (tmp_path / "backend.md").write_text("# Jane\nPython, Postgres, FastAPI")
    (tmp_path / "ml.txt").write_text("PyTorch and LLM evaluation")
    doc = Document()
    doc.add_paragraph("Agentic systems with Claude")
    doc.save(str(tmp_path / "ai.docx"))
    (tmp_path / "empty.txt").write_text("")
    (tmp_path / "notes.json").write_text("{}")
    resumes = scan_resumes(tmp_path)
    assert [r.name for r in resumes] == ["ai", "backend", "ml"]
    assert "Agentic" in resumes[0].text and len(resumes[0].sha256) == 64


def test_chunking_and_document_embedding():
    words = " ".join(f"w{i}" for i in range(400))
    chunks = chunk_words(words, size=180, overlap=30)
    assert len(chunks) == 3 and chunks[0].split()[-1] == "w179" and chunks[1].startswith("w150")

    class Fake:
        def embed(self, texts):
            return [[1.0, 0.0] if i % 2 == 0 else [0.0, 1.0] for i, _ in enumerate(texts)]

    vec = embed_document(Fake(), "a " * 10)  # one chunk
    assert vec == [1.0, 0.0]


def test_freshness_requires_both_dates_in_window():
    start = window_start("24h", NOW)
    assert is_new(NOW - timedelta(hours=1), NOW - timedelta(hours=2), start)
    assert is_new(NOW - timedelta(hours=1), None, start)  # posted_at missing → first_seen only
    assert not is_new(NOW - timedelta(hours=1), NOW - timedelta(days=10), start)  # old posting
    assert not is_new(NOW - timedelta(hours=30), NOW - timedelta(hours=2), start)
    assert is_new(NOW - timedelta(hours=30), None, window_start("36h", NOW))


def test_tiers():
    assert tier_for(None, 80, 60) == "unscored"
    assert tier_for(80, 80, 60) == "A"
    assert tier_for(79, 80, 60) == "B"
    assert tier_for(60, 80, 60) == "B"
    assert tier_for(59, 80, 60) == "hidden"
    assert tier_for(85, 90, 70) == "B"  # configurable thresholds


def test_detect_ats():
    assert detect("https://boards.greenhouse.io/stripe") == {"ats": "greenhouse", "id": "stripe"}
    assert detect("https://job-boards.greenhouse.io/discord/jobs/123") == {
        "ats": "greenhouse",
        "id": "discord",
    }
    assert detect("https://boards.greenhouse.io/embed/job_board?for=figma") == {
        "ats": "greenhouse",
        "id": "figma",
    }
    assert detect("https://jobs.lever.co/palantir/abc") == {"ats": "lever", "id": "palantir"}
    assert detect("https://jobs.ashbyhq.com/openai") == {"ats": "ashby", "id": "openai"}
    assert detect("https://nvidia.wd5.myworkdayjobs.com/en-US/NVIDIAExternalCareerSite/job/x") == {
        "ats": "workday",
        "id": "nvidia",
        "wd": "wd5",
        "site": "NVIDIAExternalCareerSite",
    }
    assert detect('<iframe src="https://jobs.lever.co/acme"></iframe>') == {
        "ats": "lever",
        "id": "acme",
    }
    assert detect("https://example.com/careers") is None


def test_latex_resume_is_read(tmp_path):
    from temutesenta.profile import scan_resumes

    (tmp_path / "ml.tex").write_text(
        "\\documentclass{article}\n\\usepackage{hyperref} % preamble ignored\n"
        "\\begin{document}\n\\section{Experience}\n"
        "\\resumeItem{Built a \\textbf{RAG} chatbot \\& cut cost 50\\% ~ saved \\texteuro5K}\n"
        "\\href{https://example.com}{Portfolio} $|$ Data Mining \\& Warehousing\n"
        "\\end{document}\n"
    )
    [r] = scan_resumes(tmp_path)
    assert r.name == "ml"
    assert "Built a RAG chatbot & cut cost 50% saved €5K" in r.text
    assert "Portfolio | Data Mining & Warehousing" in r.text
    assert "usepackage" not in r.text and "example.com" not in r.text


def test_readme_is_not_a_resume(tmp_path):
    from temutesenta.profile import scan_resumes

    (tmp_path / "README.md").write_text("Put your resumes here.")
    (tmp_path / "cv.md").write_text("Python engineer")
    assert [r.name for r in scan_resumes(tmp_path)] == ["cv"]


@pytest.mark.parametrize(
    "location,expected",
    [
        ("San Francisco, CA", True), ("USA - Remote", True), ("US, CA, Santa Clara", True),
        ("Remote (U.S.)", True), ("New York City", True), ("London; New York", True),
        ("Berlin; London; United Kingdom; Europe", False), ("Toronto, ON", False),
        ("Bengaluru, IN", False), ("Berlin, DE", False), ("Join us in London", False),
    ],
)
def test_is_us_location(location, expected):
    from temutesenta.matching.rules import is_us_location

    assert is_us_location(location) is expected


def test_remote_job_must_still_be_in_us():
    from temutesenta.matching.rules import apply_rules
    from temutesenta.profile import Profile

    prof = Profile(titles=["Software Engineer"], locations=["United States"], remote_ok=True)
    ok = lambda loc, remote: apply_rules("Software Engineer", loc, remote, "", prof).passed  # noqa: E731
    assert ok("San Francisco, CA", False)
    assert ok("Remote - US", True)
    assert ok("Remote", True)  # names no country: allowed by remote_ok
    assert not ok("Berlin; London; United Kingdom; Europe", True)
    assert not ok("Remote, Europe", True)
    assert not ok("London, UK", False)
