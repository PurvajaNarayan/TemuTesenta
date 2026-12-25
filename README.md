# TemuTesenta

A local, single-user AI job application assistant. **Stage 1 (Find)** is implemented:
discover new jobs from public ATS APIs, filter and rank them, and score the best ones
with Claude through your logged-in Claude plan.

Stages: **Find** ✅ → Prep → Apply → Track.

## Requirements

- macOS/Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), Docker, Node 20+
- [Claude Code](https://claude.com/claude-code) installed and logged in (`claude` then `/login`).
  No `ANTHROPIC_API_KEY` is needed. If one is set, it is removed from the CLI subprocess.

## Setup

```bash
cp .env.example .env              # edit if you like; defaults work
docker compose up -d --wait       # Postgres 16 + pgvector on localhost:5433
uv sync                           # Python deps (first run downloads torch for embeddings)
uv run alembic upgrade head       # create tables
cd frontend && npm install && cd ..
cp profile.example.yaml profile.yaml   # your target titles (+ optional filters)
# put your resumes (.pdf/.docx/.tex/.md/.txt) in resumes/
```

## Your profile and resumes

There is no settings UI. You steer matching with two things:

- **`profile.yaml`**: the job titles you want. A job matches if its title contains all
  the words of one entry, in any order ("Software Engineer" matches "Senior Software
  Engineer, Backend"; ML/AI/SWE synonyms are handled). Optional: `exclude_titles`,
  `locations` ("United States" understands "Austin, TX", "Seattle", "Remote - US"; remote jobs
  in other countries are filtered out), `remote_ok`, `remote_only`, `dealbreakers`.
- **`resumes/`**: one file per resume, e.g. `backend.pdf`, `ml.pdf`. Each job is matched to
  its closest resume using local embeddings, and Claude scores the job against that resume.
  The UI shows which resume matched.

Both are read on every discovery run, so edit them, then run discovery
(`curl -X POST localhost:8000/discovery/run`) or wait for the next scheduled run.

## Run

```bash
# Terminal 1: API + scheduler (discovery every DISCOVERY_INTERVAL_MINUTES, LLM queue every minute)
uv run uvicorn temutesenta.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: UI at http://localhost:5173
cd frontend && npm run dev
```

The backend runs on your machine, not in Docker, because it calls the local `claude` CLI.
The first discovery run starts about 5s after boot (`DISCOVERY_RUN_ON_STARTUP=false` disables that).
Trigger a run any time with `curl -X POST localhost:8000/discovery/run`; per-company results are at
`GET /discovery/runs`. The UI is a single job list, with an "LLM usage" link and a banner when Claude's
usage limit is hit.

## How Stage 1 works

```
companies.yaml ─► adapters (Greenhouse, Lever, Ashby, Workday, custom/Playwright)
               ─► upsert jobs (UNIQUE source+external_id; close jobs that left a feed)
               ─► rule filter from profile.yaml (titles, excludes, location/remote, dealbreakers)
               ─► local embeddings → each job matched to its closest resume (pgvector)
               ─► top-N newly matching jobs queued for LLM scoring against that resume (once per job)
               ─► tiers: ≥80 A, 60–79 B, <60 hidden (TIER_A_MIN / TIER_B_MIN)
```

- **Freshness:** a job is new only if `first_seen_at` and `posted_at` (when present) both
  fall inside the 24h/36h window.
- **Feed:** `GET /jobs?window=24h|36h&tier=A|B|hidden|unscored|all&min_score=&remote=&company=`.
  The default shows Tier A and B. Cross-source duplicates (same `dedup_hash`) are collapsed.

### LLM layer

All calls go through `LLMService` (`temutesenta/llm/service.py`) → `LLMProvider.complete(task, system, user, json_schema)`.

| Provider | Route prefix | Notes |
|---|---|---|
| `ClaudeCodeProvider` | `claude_code:` | `claude -p … --output-format json --tools "" --max-turns 1 --strict-mcp-config --no-session-persistence --setting-sources "" --system-prompt …`; input goes through stdin; runs in an empty temp dir; API key removed from env; max 1–2 concurrent, 180s timeout, 2 retries |
| `AnthropicAPIProvider` | `api:` | Official SDK; system prompt marked for prompt caching; Message Batches API (`submit_batch` / `fetch_batch_results`). Off unless routed. |

Routing lives in `.env`, one line per task (`LLM_JOB_SCORING=claude_code:haiku`, …).
To switch a task to the API, set e.g. `LLM_JOB_SCORING=api:haiku` and add `ANTHROPIC_API_KEY`.

- **Usage limits:** with `LLM_FALLBACK=none`, a usage-limit or auth error pauses all LLM
  work, keeps queued items, shows a "Claude usage limit reached" banner, and resumes after
  `LLM_LIMIT_RETRY_MINUTES` (default 60). You can also click "Retry now".
- **Saving calls:** results are cached by hash(task, input, model). Each job is scored
  once, only in the run where it first appears. Queue priority: tailoring/answers → cover
  letters → scoring → email sorting.
- **JSON safety:** output is validated with Pydantic. If it fails, the call is retried once
  with the error message, then fails cleanly. Invalid output is never cached.
- **Usage page:** calls per day by task, failure rate, average latency, limit errors and
  cache hits, all from the `llm_calls` table.

## Adding companies

```bash
uv run python scripts/detect_ats.py https://jobs.lever.co/palantir
uv run python scripts/detect_ats.py https://www.example.com/careers --company "Example"
```

Paste the printed entry into `companies.yaml`. For career pages with no API, use
`ats: custom` with CSS selectors (see the commented example in the file). LinkedIn, Indeed and
Glassdoor are refused.

## Tests

```bash
uv run pytest                    # all tests (integration tests need Docker running)
uv run pytest tests/unit         # no Docker needed
```

Adapters are tested against saved real API responses in `tests/fixtures/` (HTTP mocked with
respx). Integration tests start a throwaway pgvector Postgres with Testcontainers, apply the
Alembic migration, and cover upsert/close, re-run deduplication, scoring, tiers, the feed, the
pause/resume flow and the API.

## Known limitations

- **Workday rate-limits aggressively.** Requests are paced at 1 per second, honor
  `Retry-After`, and Workday companies are fetched one at a time. A tenant can still return
  429 for a while. When that happens the failure is recorded in `GET /discovery/runs` and the other
  companies are unaffected.
- Workday listings are capped at `WORKDAY_MAX_PAGES × 20` per company (default 200). They are
  sorted newest-first, which is what the freshness window needs.
- Workday descriptions are fetched only for jobs posted within `WORKDAY_DETAIL_LOOKBACK_DAYS`.
- After you change your resumes, the resume matches update on the next run. Jobs that were
  already scored are not re-scored. Jobs that start matching after you change `titles` are
  scored if they are still inside the 36h window.

## Layout

```
temutesenta/
  config.py  db.py  models.py  schemas.py      settings, engine, ORM schema, Pydantic models
  llm/        base.py claude_code.py anthropic_api.py service.py store.py queue.py errors.py
  sources/    base.py greenhouse.py lever.py ashby.py workday.py custom.py util.py
  matching/   rules.py embeddings.py scoring.py
  profile.py ingest.py  pipeline.py  feed.py  usage.py  runtime.py
  api/main.py                                    FastAPI app
migrations/   Alembic (0001_initial)
scripts/detect_ats.py
tests/        unit/ integration/ fixtures/
frontend/     React + Vite + Tailwind (job list + LLM usage)
profile.yaml  resumes/   your titles and resumes (git-ignored)
```
