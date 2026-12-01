"""Add the dispatch tables: dispatch_plans and dispatch_periods.

Revision ID: e515f1416709
Revises: 3d3b8c642935
Create Date: 2026-11-30 23:45:40.800446
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "e515f1416709"
down_revision: str | None = "3d3b8c642935"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply this migration."""
    op.create_table(
        "dispatch_plans",
        sa.Column("id", sa.Integer(), sa.Identity(always=False), nullable=False),
        sa.Column("forecast_run_id", sa.Integer(), nullable=False),
        sa.Column("battery", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("expected_revenue", sa.Double(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["forecast_run_id"],
            ["forecast_runs.id"],
            name=op.f("fk_dispatch_plans_forecast_run_id_forecast_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_dispatch_plans")),
        sa.UniqueConstraint("forecast_run_id", "battery", name="uq_dispatch_plans_run_battery"),
    )
    op.create_table(
        "dispatch_periods",
        sa.Column("plan_id", sa.Integer(), nullable=False),
        sa.Column("period_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("planned_price", sa.Double(), nullable=False),
        sa.Column("charge_mw", sa.Double(), nullable=False),
        sa.Column("discharge_mw", sa.Double(), nullable=False),
        sa.Column("soc_mwh", sa.Double(), nullable=False),
        sa.CheckConstraint(
            "charge_mw >= 0 AND discharge_mw >= 0",
            name=op.f("ck_dispatch_periods_power_non_negative"),
        ),
        sa.CheckConstraint("soc_mwh >= 0", name=op.f("ck_dispatch_periods_soc_non_negative")),
        sa.ForeignKeyConstraint(
            ["plan_id"],
            ["dispatch_plans.id"],
            name=op.f("fk_dispatch_periods_plan_id_dispatch_plans"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("plan_id", "period_start", name=op.f("pk_dispatch_periods")),
    )


def downgrade() -> None:
    """Revert this migration."""
    op.drop_table("dispatch_periods")
    op.drop_table("dispatch_plans")
