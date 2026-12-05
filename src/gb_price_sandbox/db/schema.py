"""Database schema for live forecasts (SQLAlchemy Core).

Two header/detail pairs:

- ``model_versions``: one row per trained model artifact (the model registry). Weekly retrains
  add rows; nothing is overwritten.
- ``forecast_runs``: one row per (model, delivery day): which model version forecast which day,
  and when. The unique key makes the first forecast for a day the only one, so the live track
  record can't be quietly improved by re-running a day after the outcome is known.
- ``predictions``: the 46, 48 or 50 half-hourly quantiles of each run.
- ``dispatch_plans``: a battery schedule optimised against one forecast run's median, for one
  battery specification, with the revenue it expects at the forecast prices.
- ``dispatch_periods``: the plan's half-hourly charge, discharge and state of charge.

Then the outcomes, filled in by the scoring job once a day's prices are published:

- ``realised_prices``: the half-hourly Market Index Price as published by Elexon.
- ``forecast_scores``: one row per forecast run: its errors against the realised prices.
- ``dispatch_scores``: one row per dispatch plan: what it earned at the realised prices, what
  perfect foresight would have earned, and the ratio (the live capture rate).

All timestamps are ``timestamptz`` (stored as UTC), matching the package's tz-aware UTC
convention. Changes to this file need an Alembic migration: run
``uv run alembic revision --autogenerate -m "..."`` and review the result.
``tests/test_db.py`` fails if the migrations and this file disagree.
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

#: Naming convention for constraints, so migrations refer to stable, readable names.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

metadata = sa.MetaData(naming_convention=NAMING_CONVENTION)

model_versions = sa.Table(
    "model_versions",
    metadata,
    sa.Column("id", sa.Integer, sa.Identity(), primary_key=True),
    sa.Column("model_name", sa.Text, nullable=False),
    # Hash of the model's code and settings and the feature code (backtest.live_fingerprint).
    sa.Column("fingerprint", sa.Text, nullable=False),
    # Last delivery day whose prices were in the training data.
    sa.Column("trained_through", sa.Date, nullable=False),
    # Where the fitted model is stored, e.g. gs://bucket/models/LEAR/2026-11-30/model.joblib.
    sa.Column("artifact_uri", sa.Text, nullable=False),
    sa.Column("git_sha", sa.Text),
    # Anything else worth recording: feature columns, retrain cadence, training rows.
    sa.Column("config", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    ),
    # Registering the same retrain twice returns the existing row instead of a duplicate.
    sa.UniqueConstraint(
        "model_name", "fingerprint", "trained_through", name="uq_model_versions_retrain"
    ),
    # Target of forecast_runs' composite foreign key (see there).
    sa.UniqueConstraint("id", "model_name", name="uq_model_versions_id_model_name"),
)

forecast_runs = sa.Table(
    "forecast_runs",
    metadata,
    sa.Column("id", sa.Integer, sa.Identity(), primary_key=True),
    sa.Column("model_version_id", sa.Integer, nullable=False),
    # Copied from model_versions so the one-forecast-per-model-per-day rule can be a plain
    # unique constraint. The composite foreign key below keeps the copy consistent.
    sa.Column("model_name", sa.Text, nullable=False),
    sa.Column("delivery_day", sa.Date, nullable=False),
    # The nominal issue time (D-1 10:00 London), not the wall clock: a backfill run a week
    # later records the same issue time as an on-time run.
    sa.Column("issued_at", sa.DateTime(timezone=True), nullable=False),
    # When the row was actually written.
    sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    ),
    sa.ForeignKeyConstraint(
        ["model_version_id", "model_name"],
        ["model_versions.id", "model_versions.model_name"],
        name="fk_forecast_runs_model_version",
    ),
    sa.UniqueConstraint("model_name", "delivery_day", name="uq_forecast_runs_model_day"),
    # The app reads every model's forecast for a day.
    sa.Index("ix_forecast_runs_delivery_day", "delivery_day"),
)

predictions = sa.Table(
    "predictions",
    metadata,
    sa.Column(
        "run_id",
        sa.Integer,
        sa.ForeignKey("forecast_runs.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    sa.Column("period_start", sa.DateTime(timezone=True), primary_key=True),
    # NULL where the model couldn't forecast (e.g. a missing input).
    sa.Column("q10", sa.Double),
    sa.Column("q50", sa.Double),
    sa.Column("q90", sa.Double),
    sa.CheckConstraint("q10 <= q50 AND q50 <= q90", name="quantiles_ordered"),
)

dispatch_plans = sa.Table(
    "dispatch_plans",
    metadata,
    sa.Column("id", sa.Integer, sa.Identity(), primary_key=True),
    sa.Column(
        "forecast_run_id",
        sa.Integer,
        sa.ForeignKey("forecast_runs.id", ondelete="CASCADE"),
        nullable=False,
    ),
    # The BatterySpec's fields. Part of the key, so the same forecast can drive plans for
    # different batteries.
    sa.Column("battery", JSONB, nullable=False),
    # Revenue the plan expects if the forecast is right (GBP). The realised revenue comes later,
    # once the day's prices are known.
    sa.Column("expected_revenue", sa.Double, nullable=False),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    ),
    sa.UniqueConstraint("forecast_run_id", "battery", name="uq_dispatch_plans_run_battery"),
)

dispatch_periods = sa.Table(
    "dispatch_periods",
    metadata,
    sa.Column(
        "plan_id",
        sa.Integer,
        sa.ForeignKey("dispatch_plans.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    sa.Column("period_start", sa.DateTime(timezone=True), primary_key=True),
    # The price the plan was optimised against (the forecast median), GBP/MWh.
    sa.Column("planned_price", sa.Double, nullable=False),
    sa.Column("charge_mw", sa.Double, nullable=False),
    sa.Column("discharge_mw", sa.Double, nullable=False),
    # Energy stored at the end of the period.
    sa.Column("soc_mwh", sa.Double, nullable=False),
    sa.CheckConstraint("charge_mw >= 0 AND discharge_mw >= 0", name="power_non_negative"),
    sa.CheckConstraint("soc_mwh >= 0", name="soc_non_negative"),
)

realised_prices = sa.Table(
    "realised_prices",
    metadata,
    sa.Column("period_start", sa.DateTime(timezone=True), primary_key=True),
    # Market Index Price, GBP/MWh. NULL when nothing traded in the period (no meaningful price).
    sa.Column("price", sa.Double),
    sa.Column("volume_mwh", sa.Double),
    # When this value was fetched from Elexon (updated if a re-fetch finds it changed).
    sa.Column(
        "fetched_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    ),
)

forecast_scores = sa.Table(
    "forecast_scores",
    metadata,
    sa.Column(
        "forecast_run_id",
        sa.Integer,
        sa.ForeignKey("forecast_runs.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    # Periods scored: those with a realised price (all of them on almost every day).
    sa.Column("periods", sa.Integer, nullable=False),
    # The backtest leaderboard's metrics, GBP/MWh (coverage: share inside the q10-q90 band).
    sa.Column("mae", sa.Double, nullable=False),
    sa.Column("rmse", sa.Double, nullable=False),
    sa.Column("pinball", sa.Double, nullable=False),
    sa.Column("crps", sa.Double, nullable=False),
    sa.Column("coverage", sa.Double, nullable=False),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    ),
    sa.CheckConstraint("periods > 0", name="periods_positive"),
)

dispatch_scores = sa.Table(
    "dispatch_scores",
    metadata,
    sa.Column(
        "plan_id",
        sa.Integer,
        sa.ForeignKey("dispatch_plans.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    # The three below are NULL when some period of the day has no realised price, so the plan
    # can't be settled (the backtest skips such days too).
    # The plan settled at the realised prices, GBP.
    sa.Column("realised_revenue", sa.Double),
    # The same battery dispatched with the realised prices known in advance, GBP.
    sa.Column("perfect_revenue", sa.Double),
    # realised / perfect. Also NULL if perfect foresight earns nothing (a flat-price day).
    sa.Column("capture_rate", sa.Double),
    # Full-equivalent cycles the plan used.
    sa.Column("cycles", sa.Double, nullable=False),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    ),
)
