"""Read and write live forecasts.

Every function takes an open SQLAlchemy ``Connection``, so the caller decides the transaction::

    engine = make_engine(settings.database_url)
    with engine.begin() as conn:  # commits on success, rolls back on any exception
        version_id = register_model_version(conn, ...)
        write_forecast(conn, version_id, ...)

All SQL is built with SQLAlchemy, which sends values as bound parameters, never pasted into
the SQL text, so nothing a caller passes can be run as SQL (SQL injection).
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Connection, Engine

from gb_price_sandbox.config import Settings
from gb_price_sandbox.db.schema import (
    dispatch_periods,
    dispatch_plans,
    forecast_runs,
    model_versions,
    predictions,
)
from gb_price_sandbox.models.base import QUANTILE_COLUMNS
from gb_price_sandbox.timing import day_periods, ensure_utc_index, issue_time


class DatabaseNotConfiguredError(RuntimeError):
    """``GBPS_DATABASE_URL`` is not set."""


@dataclass(frozen=True)
class ModelVersion:
    """A registered model artifact (one row of ``model_versions``)."""

    id: int
    model_name: str
    fingerprint: str
    trained_through: dt.date
    artifact_uri: str
    git_sha: str | None
    config: dict[str, Any]
    created_at: dt.datetime


def make_engine(url: str) -> Engine:
    """Engine for ``url``.

    ``pool_pre_ping`` checks a pooled connection still works before handing it out. Neon
    suspends idle databases and drops their connections, so without it the first query after
    a quiet spell would fail.
    """
    return sa.create_engine(url, pool_pre_ping=True)


def engine_from_settings(settings: Settings) -> Engine:
    """Engine for the configured database, or :class:`DatabaseNotConfiguredError`."""
    if not settings.database_url:
        raise DatabaseNotConfiguredError("Set GBPS_DATABASE_URL to use the database.")
    return make_engine(settings.database_url)


def register_model_version(
    conn: Connection,
    *,
    model_name: str,
    fingerprint: str,
    trained_through: dt.date,
    artifact_uri: str,
    git_sha: str | None = None,
    config: dict[str, Any] | None = None,
) -> int:
    """Record a trained model artifact and return its id.

    Idempotent: registering the same ``(model_name, fingerprint, trained_through)`` again
    returns the existing id and leaves the stored row unchanged.
    """
    key = {"model_name": model_name, "fingerprint": fingerprint, "trained_through": trained_through}
    inserted = conn.execute(
        pg_insert(model_versions)
        .values(**key, artifact_uri=artifact_uri, git_sha=git_sha, config=config or {})
        .on_conflict_do_nothing(index_elements=list(key))
        .returning(model_versions.c.id)
    ).scalar_one_or_none()
    if inserted is not None:
        return inserted
    return conn.execute(
        sa.select(model_versions.c.id).where(
            *(model_versions.c[col] == value for col, value in key.items())
        )
    ).scalar_one()


def latest_model_version(
    conn: Connection,
    model_name: str,
    *,
    fingerprint: str | None = None,
    trained_through_max: dt.date | None = None,
) -> ModelVersion | None:
    """The most recently trained version of ``model_name``, or ``None`` if there is none.

    Args:
        conn: Open connection.
        model_name: Model to look up.
        fingerprint: Only consider versions built from this code and settings
            (:func:`~gb_price_sandbox.backtest.model_fingerprint`).
        trained_through_max: Only consider versions trained on data up to this day. A backfill
            for delivery day D passes D - 2, to use the model that was current at the time.
    """
    query = sa.select(model_versions).where(model_versions.c.model_name == model_name)
    if fingerprint is not None:
        query = query.where(model_versions.c.fingerprint == fingerprint)
    if trained_through_max is not None:
        query = query.where(model_versions.c.trained_through <= trained_through_max)
    query = query.order_by(model_versions.c.trained_through.desc(), model_versions.c.id.desc())
    row = conn.execute(query.limit(1)).mappings().first()
    return ModelVersion(**row) if row is not None else None


def _float_or_none(value: float) -> float | None:
    return None if value is None or math.isnan(value) else float(value)


def write_forecast(
    conn: Connection,
    model_version_id: int,
    delivery_day: dt.date,
    quantiles: pd.DataFrame,
    *,
    issued_at: pd.Timestamp | None = None,
) -> int | None:
    """Store one model's forecast for ``delivery_day``, unless that model already has one.

    The first forecast for a (model, day) is final: later calls, even from a newer model
    version or with different numbers, write nothing and return ``None``. That makes re-running
    the daily job safe, and keeps the live track record honest.

    Args:
        conn: Open connection. The run and its predictions are written together, so use a
            transaction (``engine.begin()``).
        model_version_id: Id from :func:`register_model_version`.
        delivery_day: Delivery day D forecast.
        quantiles: Frame indexed by every period start of D (UTC; 46, 48 or 50 rows) with
            :data:`~gb_price_sandbox.models.base.QUANTILE_COLUMNS`. NaN is stored as NULL.
        issued_at: Nominal issue time. Defaults to :func:`~gb_price_sandbox.timing.issue_time`
            of D.

    Returns:
        The new run's id, or ``None`` if the model had already forecast this day.

    Raises:
        ValueError: ``quantiles`` doesn't cover exactly D's periods, a column is missing, the
            issue time isn't before D, or the model version doesn't exist.
    """
    periods = day_periods(delivery_day)
    index = ensure_utc_index(quantiles.index)
    if not index.sort_values().equals(periods):
        raise ValueError(
            f"quantiles must be indexed by the {len(periods)} periods of {delivery_day}, "
            f"got {len(index)} rows"
        )
    missing = set(QUANTILE_COLUMNS) - set(quantiles.columns)
    if missing:
        raise ValueError(f"quantiles is missing columns: {sorted(missing)}")
    issued_at = issue_time(delivery_day) if issued_at is None else issued_at
    if issued_at >= periods[0]:
        raise ValueError(f"issue time {issued_at} is not before delivery day {delivery_day}")

    model_name = conn.execute(
        sa.select(model_versions.c.model_name).where(model_versions.c.id == model_version_id)
    ).scalar_one_or_none()
    if model_name is None:
        raise ValueError(f"no model version with id {model_version_id}")

    run_id = conn.execute(
        pg_insert(forecast_runs)
        .values(
            model_version_id=model_version_id,
            model_name=model_name,
            delivery_day=delivery_day,
            issued_at=issued_at.to_pydatetime(),
        )
        .on_conflict_do_nothing(index_elements=["model_name", "delivery_day"])
        .returning(forecast_runs.c.id)
    ).scalar_one_or_none()
    if run_id is None:
        return None

    rows = [
        {
            "run_id": run_id,
            "period_start": start.to_pydatetime(),
            **{col: _float_or_none(row[col]) for col in QUANTILE_COLUMNS},
        }
        for start, row in zip(index, quantiles.to_dict("records"), strict=True)
    ]
    conn.execute(predictions.insert(), rows)
    return run_id


def read_predictions(
    conn: Connection, delivery_day: dt.date, model_names: list[str] | None = None
) -> pd.DataFrame:
    """Every stored forecast for ``delivery_day``, one row per (model, period).

    Returns:
        Columns ``model_name``, ``model_version_id``, ``issued_at``, ``period_start`` (tz-aware
        UTC) and the quantile columns (NULL as NaN), sorted by model then period.
    """
    query = (
        sa.select(
            forecast_runs.c.model_name,
            forecast_runs.c.model_version_id,
            forecast_runs.c.issued_at,
            predictions.c.period_start,
            *(predictions.c[col] for col in QUANTILE_COLUMNS),
        )
        .join(predictions, predictions.c.run_id == forecast_runs.c.id)
        .where(forecast_runs.c.delivery_day == delivery_day)
        .order_by(forecast_runs.c.model_name, predictions.c.period_start)
    )
    if model_names is not None:
        query = query.where(forecast_runs.c.model_name.in_(model_names))
    columns = ["model_name", "model_version_id", "issued_at", "period_start", *QUANTILE_COLUMNS]
    frame = pd.DataFrame(conn.execute(query).mappings().all(), columns=columns)
    for col in ("issued_at", "period_start"):
        frame[col] = pd.to_datetime(frame[col], utc=True)
    frame[list(QUANTILE_COLUMNS)] = frame[list(QUANTILE_COLUMNS)].astype(float)
    return frame


def forecast_run_ids(conn: Connection, delivery_day: dt.date) -> dict[str, int]:
    """Run id of every model that has forecast ``delivery_day``, by model name."""
    rows = conn.execute(
        sa.select(forecast_runs.c.model_name, forecast_runs.c.id).where(
            forecast_runs.c.delivery_day == delivery_day
        )
    )
    return {name: run_id for name, run_id in rows}


def forecast_days(conn: Connection) -> list[dt.date]:
    """Every delivery day with at least one stored forecast, oldest first."""
    query = (
        sa.select(forecast_runs.c.delivery_day).distinct().order_by(forecast_runs.c.delivery_day)
    )
    return list(conn.execute(query).scalars())


#: Solver output within this of zero is treated as zero (HiGHS can return e.g. -1e-12).
_SOLVER_TOLERANCE = 1e-6


def write_dispatch_plan(
    conn: Connection, forecast_run_id: int, battery: dict[str, float], schedule: pd.DataFrame
) -> int | None:
    """Store a battery schedule planned on a forecast run, unless one exists for this battery.

    Args:
        conn: Open connection (use a transaction: the plan and its periods go together).
        forecast_run_id: Run whose median forecast the schedule was optimised against.
        battery: The battery's parameters (``dataclasses.asdict`` of a ``BatterySpec``).
        schedule: Output of :func:`~gb_price_sandbox.optimise.battery.optimise_dispatch`:
            indexed by period start (UTC) with ``price``, ``charge_mw``, ``discharge_mw``,
            ``soc_mwh`` and ``revenue``.

    Returns:
        The new plan's id, or ``None`` if this run already has a plan for this battery.
    """
    plan_id = conn.execute(
        pg_insert(dispatch_plans)
        .values(
            forecast_run_id=forecast_run_id,
            battery=battery,
            expected_revenue=float(schedule["revenue"].sum()),
        )
        .on_conflict_do_nothing(index_elements=["forecast_run_id", "battery"])
        .returning(dispatch_plans.c.id)
    ).scalar_one_or_none()
    if plan_id is None:
        return None

    def clean(col: str) -> np.ndarray:
        values = schedule[col].to_numpy(dtype=float)
        return np.where(np.abs(values) < _SOLVER_TOLERANCE, 0.0, values)

    charge, discharge, soc = clean("charge_mw"), clean("discharge_mw"), clean("soc_mwh")
    index = ensure_utc_index(schedule.index)
    rows = [
        {
            "plan_id": plan_id,
            "period_start": start.to_pydatetime(),
            "planned_price": float(price),
            "charge_mw": float(c),
            "discharge_mw": float(d),
            "soc_mwh": float(e),
        }
        for start, price, c, d, e in zip(
            index, schedule["price"], charge, discharge, soc, strict=True
        )
    ]
    conn.execute(dispatch_periods.insert(), rows)
    return plan_id


def read_dispatch(conn: Connection, delivery_day: dt.date) -> pd.DataFrame:
    """Every stored battery schedule for ``delivery_day``, one row per (plan, period).

    Returns:
        Columns ``model_name``, ``plan_id``, ``battery`` (dict), ``expected_revenue``,
        ``period_start`` (tz-aware UTC), ``planned_price``, ``charge_mw``, ``discharge_mw`` and
        ``soc_mwh``, sorted by model then period.
    """
    query = (
        sa.select(
            forecast_runs.c.model_name,
            dispatch_plans.c.id.label("plan_id"),
            dispatch_plans.c.battery,
            dispatch_plans.c.expected_revenue,
            dispatch_periods.c.period_start,
            dispatch_periods.c.planned_price,
            dispatch_periods.c.charge_mw,
            dispatch_periods.c.discharge_mw,
            dispatch_periods.c.soc_mwh,
        )
        .join(dispatch_plans, dispatch_plans.c.forecast_run_id == forecast_runs.c.id)
        .join(dispatch_periods, dispatch_periods.c.plan_id == dispatch_plans.c.id)
        .where(forecast_runs.c.delivery_day == delivery_day)
        .order_by(forecast_runs.c.model_name, dispatch_periods.c.period_start)
    )
    columns = [
        "model_name",
        "plan_id",
        "battery",
        "expected_revenue",
        "period_start",
        "planned_price",
        "charge_mw",
        "discharge_mw",
        "soc_mwh",
    ]
    frame = pd.DataFrame(conn.execute(query).mappings().all(), columns=columns)
    frame["period_start"] = pd.to_datetime(frame["period_start"], utc=True)
    return frame
