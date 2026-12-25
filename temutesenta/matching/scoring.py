"""LLM job scoring (task: job_scoring) against the job's best-matching resume."""

from __future__ import annotations

from typing import Any

from sqlalchemy.dialects.postgresql import insert

from temutesenta.db import session_scope
from temutesenta.llm.service import LLMService, parse_route
from temutesenta.models import Job, JobScore, Resume
from temutesenta.profile import Profile, load_profile
from temutesenta.schemas import JobScoreResult, Tier

MAX_JD_CHARS = 8000
MAX_RESUME_CHARS = 12000

SCORING_SYSTEM = """You are a strict, honest job-match evaluator for one candidate.
Compare the CANDIDATE RESUME with the JOB POSTING and rate the fit.

Rules:
- Use only facts stated in the resume. Never assume skills, years, titles or
  experience the resume does not state.
- must-haves are the job's hard requirements (required skills, years, degree, clearance,
  location/work authorization). List which ones the resume clearly meets and which are
  missing or unclear.
- dealbreakers: anything in the posting that conflicts with the candidate's dealbreakers or
  makes the candidate ineligible. Empty list if none.
- match_score: 0-100. 80+ = strong fit worth a tailored application; 60-79 = decent fit;
  below 60 = weak fit. Any real dealbreaker caps the score at 40.
- one_line_reason: one short sentence explaining the score."""


def tier_for(score: int | None, a_min: int, b_min: int) -> Tier:
    """Map a score to a tier using configurable thresholds."""
    if score is None:
        return "unscored"
    if score >= a_min:
        return "A"
    if score >= b_min:
        return "B"
    return "hidden"


def build_user_prompt(job: Job, resume_text: str, profile: Profile) -> str:
    """Resume + target titles + job posting text for the scoring prompt."""
    lines = []
    if profile.titles:
        lines += [f"CANDIDATE'S TARGET TITLES: {', '.join(profile.titles)}", ""]
    if profile.dealbreakers:
        lines += [f"CANDIDATE'S DEALBREAKERS: {', '.join(profile.dealbreakers)}", ""]
    lines += [
        "CANDIDATE RESUME:",
        resume_text[:MAX_RESUME_CHARS],
        "",
        "JOB POSTING:",
        f"Title: {job.title}",
        f"Company: {job.company}",
        f"Location: {job.location or 'unknown'}{' (remote)' if job.remote else ''}",
        f"Salary: {job.salary or 'not listed'}",
        "Description:",
        (job.description or "(no description available)")[:MAX_JD_CHARS],
    ]
    return "\n".join(lines)


async def score_job_handler(service: LLMService, payload: dict[str, Any]) -> None:
    """Queue handler: score one job once, against its best-matching resume."""
    job_id = int(payload["job_id"])
    with session_scope() as s:
        job = s.get(Job, job_id)
        if job is None or s.get(JobScore, job_id) is not None:
            return  # deleted or already scored — never score twice
        resume = s.get(Resume, job.best_resume_id) if job.best_resume_id else None
        if resume is None:
            raise RuntimeError("job has no matched resume (add files to resumes/)")
        resume_id = resume.id
        user = build_user_prompt(job, resume.text, load_profile(service.settings.profile_file))

    result = await service.complete_json("job_scoring", SCORING_SYSTEM, user, JobScoreResult)
    provider, model = parse_route(service.route_for("job_scoring"))

    with session_scope() as s:
        s.execute(
            insert(JobScore)
            .values(
                job_id=job_id, resume_id=resume_id, provider=provider, model=model,
                **result.model_dump(),
            )
            .on_conflict_do_nothing(index_elements=[JobScore.job_id])
        )
