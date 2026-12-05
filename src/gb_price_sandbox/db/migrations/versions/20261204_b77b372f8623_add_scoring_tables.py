"""Add the scoring tables: realised_prices, forecast_scores and dispatch_scores.

Revision ID: b77b372f8623
Revises: e515f1416709
Create Date: 2026-12-04 14:44:31.180236
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b77b372f8623"
down_revision: str | None = "e515f1416709"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply this migration."""
    op.create_table(
        "realised_prices",
        sa.Column("period_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("price", sa.Double(), nullable=True),
        sa.Column("volume_mwh", sa.Double(), nullable=True),
        sa.Column(
            "fetched_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("period_start", name=op.f("pk_realised_prices")),
    )
    op.create_table(
        "forecast_scores",
        sa.Column("forecast_run_id", sa.Integer(), nullable=False),
        sa.Column("periods", sa.Integer(), nullable=False),
        sa.Column("mae", sa.Double(), nullable=False),
        sa.Column("rmse", sa.Double(), nullable=False),
        sa.Column("pinball", sa.Double(), nullable=False),
        sa.Column("crps", sa.Double(), nullable=False),
        sa.Column("coverage", sa.Double(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("periods > 0", name=op.f("ck_forecast_scores_periods_positive")),
        sa.ForeignKeyConstraint(
            ["forecast_run_id"],
            ["forecast_runs.id"],
            name=op.f("fk_forecast_scores_forecast_run_id_forecast_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("forecast_run_id", name=op.f("pk_forecast_scores")),
    )
    op.create_table(
        "dispatch_scores",
        sa.Column("plan_id", sa.Integer(), nullable=False),
        sa.Column("realised_revenue", sa.Double(), nullable=True),
        sa.Column("perfect_revenue", sa.Double(), nullable=True),
        sa.Column("capture_rate", sa.Double(), nullable=True),
        sa.Column("cycles", sa.Double(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["plan_id"],
            ["dispatch_plans.id"],
            name=op.f("fk_dispatch_scores_plan_id_dispatch_plans"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("plan_id", name=op.f("pk_dispatch_scores")),
    )


def downgrade() -> None:
    """Revert this migration."""
    op.drop_table("dispatch_scores")
    op.drop_table("forecast_scores")
    op.drop_table("realised_prices")
