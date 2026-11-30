"""Create the forecast tables: model_versions, forecast_runs and predictions.

Revision ID: 3d3b8c642935
Revises:
Create Date: 2026-11-30 22:39:54.908454
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "3d3b8c642935"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply this migration."""
    op.create_table(
        "model_versions",
        sa.Column("id", sa.Integer(), sa.Identity(always=False), nullable=False),
        sa.Column("model_name", sa.Text(), nullable=False),
        sa.Column("fingerprint", sa.Text(), nullable=False),
        sa.Column("trained_through", sa.Date(), nullable=False),
        sa.Column("artifact_uri", sa.Text(), nullable=False),
        sa.Column("git_sha", sa.Text(), nullable=True),
        sa.Column(
            "config",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_model_versions")),
        sa.UniqueConstraint("id", "model_name", name="uq_model_versions_id_model_name"),
        sa.UniqueConstraint(
            "model_name",
            "fingerprint",
            "trained_through",
            name="uq_model_versions_retrain",
        ),
    )
    op.create_table(
        "forecast_runs",
        sa.Column("id", sa.Integer(), sa.Identity(always=False), nullable=False),
        sa.Column("model_version_id", sa.Integer(), nullable=False),
        sa.Column("model_name", sa.Text(), nullable=False),
        sa.Column("delivery_day", sa.Date(), nullable=False),
        sa.Column("issued_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["model_version_id", "model_name"],
            ["model_versions.id", "model_versions.model_name"],
            name="fk_forecast_runs_model_version",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_forecast_runs")),
        sa.UniqueConstraint("model_name", "delivery_day", name="uq_forecast_runs_model_day"),
    )
    op.create_index(
        "ix_forecast_runs_delivery_day", "forecast_runs", ["delivery_day"], unique=False
    )
    op.create_table(
        "predictions",
        sa.Column("run_id", sa.Integer(), nullable=False),
        sa.Column("period_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("q10", sa.Double(), nullable=True),
        sa.Column("q50", sa.Double(), nullable=True),
        sa.Column("q90", sa.Double(), nullable=True),
        sa.CheckConstraint(
            "q10 <= q50 AND q50 <= q90", name=op.f("ck_predictions_quantiles_ordered")
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["forecast_runs.id"],
            name=op.f("fk_predictions_run_id_forecast_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("run_id", "period_start", name=op.f("pk_predictions")),
    )


def downgrade() -> None:
    """Revert this migration."""
    op.drop_table("predictions")
    op.drop_index("ix_forecast_runs_delivery_day", table_name="forecast_runs")
    op.drop_table("forecast_runs")
    op.drop_table("model_versions")
