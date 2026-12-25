"""Resumes folder + profile.yaml replace the settings table.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-22
"""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "resumes",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(255), nullable=False, unique=True),
        sa.Column("path", sa.String(1024), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("embedding", Vector(384), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now()),
    )
    op.add_column("jobs", sa.Column("best_resume_id", sa.Integer,
                                    sa.ForeignKey("resumes.id", ondelete="SET NULL")))
    op.add_column("job_scores", sa.Column("resume_id", sa.Integer,
                                          sa.ForeignKey("resumes.id", ondelete="SET NULL")))
    op.drop_table("user_settings")


def downgrade() -> None:
    op.create_table(
        "user_settings",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("data", JSONB, nullable=False, server_default="{}"),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now()),
    )
    op.drop_column("job_scores", "resume_id")
    op.drop_column("jobs", "best_resume_id")
    op.drop_table("resumes")
