"""Initial schema: jobs, scores, LLM queue/cache/usage, settings, discovery runs.

Revision ID: 0001
Revises:
Create Date: 2026-12-22
"""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "jobs",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("external_id", sa.String(512), nullable=False),
        sa.Column("company", sa.String(255), nullable=False),
        sa.Column("company_slug", sa.String(255), nullable=False),
        sa.Column("title", sa.String(512), nullable=False),
        sa.Column("location", sa.String(512)),
        sa.Column("remote", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("description", sa.Text, nullable=False, server_default=""),
        sa.Column("apply_url", sa.String(2048), nullable=False),
        sa.Column("posted_at", TS),
        sa.Column("salary", sa.String(255)),
        sa.Column("first_seen_at", TS, nullable=False, server_default=sa.func.now()),
        sa.Column("last_seen_at", TS, nullable=False, server_default=sa.func.now()),
        sa.Column("is_open", sa.Boolean, nullable=False, server_default=sa.true()),
        sa.Column("closed_at", TS),
        sa.Column("dedup_hash", sa.String(64), nullable=False),
        sa.Column("rule_passed", sa.Boolean),
        sa.Column("rule_reasons", JSONB, nullable=False, server_default="[]"),
        sa.Column("embedding", Vector(384)),
        sa.Column("similarity", sa.Float),
        sa.UniqueConstraint("source", "external_id", name="uq_jobs_source_external_id"),
    )
    op.create_index("ix_jobs_first_seen_at", "jobs", ["first_seen_at"])
    op.create_index("ix_jobs_company_slug_source", "jobs", ["company_slug", "source"])
    op.create_index("ix_jobs_dedup_hash", "jobs", ["dedup_hash"])

    op.create_table(
        "job_scores",
        sa.Column(
            "job_id", sa.Integer, sa.ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("match_score", sa.Integer, nullable=False),
        sa.Column("matched_must_haves", JSONB, nullable=False, server_default="[]"),
        sa.Column("missing_must_haves", JSONB, nullable=False, server_default="[]"),
        sa.Column("dealbreakers", JSONB, nullable=False, server_default="[]"),
        sa.Column("one_line_reason", sa.Text, nullable=False, server_default=""),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("model", sa.String(64), nullable=False),
        sa.Column("scored_at", TS, nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "llm_calls",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.Column("task", sa.String(64), nullable=False),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("model", sa.String(64), nullable=False),
        sa.Column("latency_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("success", sa.Boolean, nullable=False),
        sa.Column("limit_error", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("cache_hit", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("input_chars", sa.Integer, nullable=False, server_default="0"),
        sa.Column("output_chars", sa.Integer, nullable=False, server_default="0"),
        sa.Column("error", sa.Text),
    )
    op.create_index("ix_llm_calls_created_at", "llm_calls", ["created_at"])

    op.create_table(
        "llm_cache",
        sa.Column("cache_key", sa.String(64), primary_key=True),
        sa.Column("task", sa.String(64), nullable=False),
        sa.Column("model", sa.String(64), nullable=False),
        sa.Column("response", sa.Text, nullable=False),
        sa.Column("hits", sa.Integer, nullable=False, server_default="0"),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "llm_queue",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("task", sa.String(64), nullable=False),
        sa.Column("priority", sa.Integer, nullable=False),
        sa.Column("dedup_key", sa.String(255), nullable=False, unique=True),
        sa.Column("payload", JSONB, nullable=False, server_default="{}"),
        sa.Column("status", sa.String(16), nullable=False, server_default="pending"),
        sa.Column("attempts", sa.Integer, nullable=False, server_default="0"),
        sa.Column("last_error", sa.Text),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", TS, nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_llm_queue_status_priority", "llm_queue", ["status", "priority", "id"])

    op.create_table(
        "llm_state",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("paused_until", TS),
        sa.Column("pause_reason", sa.Text),
        sa.Column("last_limit_at", TS),
    )

    op.create_table(
        "user_settings",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("data", JSONB, nullable=False, server_default="{}"),
        sa.Column("updated_at", TS, nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "discovery_runs",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("started_at", TS, nullable=False, server_default=sa.func.now()),
        sa.Column("finished_at", TS),
        sa.Column("status", sa.String(16), nullable=False, server_default="running"),
        sa.Column("stats", JSONB, nullable=False, server_default="{}"),
    )

    op.create_table(
        "source_fetches",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column(
            "run_id",
            sa.Integer,
            sa.ForeignKey("discovery_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("company", sa.String(255), nullable=False),
        sa.Column("ats", sa.String(32), nullable=False),
        sa.Column("ok", sa.Boolean, nullable=False),
        sa.Column("jobs_found", sa.Integer, nullable=False, server_default="0"),
        sa.Column("jobs_new", sa.Integer, nullable=False, server_default="0"),
        sa.Column("jobs_closed", sa.Integer, nullable=False, server_default="0"),
        sa.Column("error", sa.Text),
        sa.Column("duration_ms", sa.Integer, nullable=False, server_default="0"),
    )


def downgrade() -> None:
    for table in (
        "source_fetches",
        "discovery_runs",
        "user_settings",
        "llm_state",
        "llm_queue",
        "llm_cache",
        "llm_calls",
        "job_scores",
        "jobs",
    ):
        op.drop_table(table)
