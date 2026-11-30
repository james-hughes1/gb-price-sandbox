"""Database tests against a real Postgres server.

Tests that need a database are skipped unless ``GBPS_TEST_DATABASE_URL`` points at a Postgres
server the tests may create and drop databases on (CI runs one as a service). Locally::

    docker run -d --name gbps-pg -e POSTGRES_PASSWORD=postgres -p 5433:5432 postgres:17
    GBPS_TEST_DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5433/postgres \\
        uv run pytest tests/test_db.py

Each module run gets its own freshly migrated database, dropped afterwards.
"""

import datetime as dt
import os
import uuid

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError

from gb_price_sandbox.config import Settings
from gb_price_sandbox.db import migrate
from gb_price_sandbox.db.schema import metadata
from gb_price_sandbox.db.store import (
    DatabaseNotConfiguredError,
    engine_from_settings,
    latest_model_version,
    make_engine,
    read_predictions,
    register_model_version,
    write_forecast,
)
from gb_price_sandbox.models.base import QUANTILE_COLUMNS
from gb_price_sandbox.timing import day_periods, issue_time

ADMIN_URL = os.environ.get("GBPS_TEST_DATABASE_URL")

DAY = dt.date(2026, 6, 12)


def _fresh_database():
    """Create an empty database; return (url, drop function). Skips the test without a server."""
    if not ADMIN_URL:
        pytest.skip("set GBPS_TEST_DATABASE_URL to a Postgres server to run")
    name = f"gbps_test_{uuid.uuid4().hex[:10]}"
    admin = sa.create_engine(ADMIN_URL, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(sa.text(f'CREATE DATABASE "{name}"'))
    url = make_url(ADMIN_URL).set(database=name).render_as_string(hide_password=False)

    def drop():
        with admin.connect() as conn:
            conn.execute(sa.text(f'DROP DATABASE "{name}" WITH (FORCE)'))
        admin.dispose()

    return url, drop


@pytest.fixture(scope="module")
def engine():
    url, drop = _fresh_database()
    migrate.upgrade(url)
    eng = make_engine(url)
    yield eng
    eng.dispose()
    drop()


@pytest.fixture(autouse=True)
def _clean(request):
    yield
    if "engine" in request.fixturenames:
        with request.getfixturevalue("engine").begin() as conn:
            conn.execute(
                sa.text(
                    "TRUNCATE predictions, forecast_runs, model_versions RESTART IDENTITY CASCADE"
                )
            )


def _quantiles(day=DAY, centre=80.0):
    periods = day_periods(day)
    q50 = centre + np.arange(len(periods), dtype=float)
    return pd.DataFrame({"q10": q50 - 20, "q50": q50, "q90": q50 + 30}, index=periods)


def _register(conn, name="LEAR", trained_through=DAY - dt.timedelta(days=2), fingerprint="abc"):
    return register_model_version(
        conn,
        model_name=name,
        fingerprint=fingerprint,
        trained_through=trained_through,
        artifact_uri=f"gs://bucket/models/{name}/{trained_through}/model.joblib",
        git_sha="deadbeef",
        config={"features": ["demand_mw"], "retrain_every_days": 7},
    )


# --- migrations ------------------------------------------------------------------------------


def test_migrations_match_schema_and_reverse_cleanly():
    url, drop = _fresh_database()
    try:
        migrate.upgrade(url)
        eng = sa.create_engine(url)
        with eng.connect() as conn:
            # Empty diff: every change to schema.py has a migration (and vice versa).
            assert compare_metadata(MigrationContext.configure(conn), metadata) == []
        migrate.downgrade(url, "base")
        with eng.connect() as conn:
            assert set(sa.inspect(conn).get_table_names()) == {"alembic_version"}
        migrate.upgrade(url)
        eng.dispose()
    finally:
        drop()


# --- model versions --------------------------------------------------------------------------


def test_register_model_version_is_idempotent(engine):
    with engine.begin() as conn:
        first = _register(conn)
        again = _register(conn)
        newer = _register(conn, trained_through=DAY + dt.timedelta(days=5))
    assert first == again != newer


def test_latest_model_version(engine):
    with engine.begin() as conn:
        _register(conn, trained_through=dt.date(2026, 6, 1))
        newest = _register(conn, trained_through=dt.date(2026, 6, 8))
        _register(conn, name="Other", trained_through=dt.date(2026, 6, 20))
        latest = latest_model_version(conn, "LEAR")
        as_of = latest_model_version(conn, "LEAR", trained_through_max=dt.date(2026, 6, 5))
        missing = latest_model_version(conn, "Nope")
    assert latest.id == newest and latest.trained_through == dt.date(2026, 6, 8)
    assert latest.config == {"features": ["demand_mw"], "retrain_every_days": 7}
    assert as_of.trained_through == dt.date(2026, 6, 1)
    assert missing is None


# --- forecasts -------------------------------------------------------------------------------


def test_write_and_read_round_trip(engine):
    q = _quantiles()
    q.iloc[5] = np.nan  # a period the model couldn't forecast
    with engine.begin() as conn:
        version = _register(conn)
        run = write_forecast(conn, version, DAY, q)
        got = read_predictions(conn, DAY)
    assert run is not None
    assert len(got) == 48 and (got["model_name"] == "LEAR").all()
    assert (got["issued_at"] == issue_time(DAY)).all()
    pd.testing.assert_index_equal(
        pd.DatetimeIndex(got["period_start"]),
        day_periods(DAY),
        check_names=False,
        exact=False,
        check_freq=False,
    )
    np.testing.assert_allclose(got[list(QUANTILE_COLUMNS)].to_numpy(), q.to_numpy())


def test_first_forecast_for_a_day_is_final(engine):
    with engine.begin() as conn:
        v1 = _register(conn)
        assert write_forecast(conn, v1, DAY, _quantiles(centre=80)) is not None
        # Re-running the job, or a newer model version, changes nothing.
        assert write_forecast(conn, v1, DAY, _quantiles(centre=999)) is None
        v2 = _register(conn, fingerprint="new")
        assert write_forecast(conn, v2, DAY, _quantiles(centre=999)) is None
        got = read_predictions(conn, DAY)
    assert len(got) == 48 and (got["model_version_id"] == v1).all()
    assert got["q50"].iloc[0] == 80


def test_read_filters_by_model(engine):
    with engine.begin() as conn:
        write_forecast(conn, _register(conn, "LEAR"), DAY, _quantiles())
        write_forecast(conn, _register(conn, "Naive"), DAY, _quantiles())
        assert set(read_predictions(conn, DAY)["model_name"]) == {"LEAR", "Naive"}
        assert set(read_predictions(conn, DAY, ["Naive"])["model_name"]) == {"Naive"}
        assert read_predictions(conn, DAY + dt.timedelta(days=1)).empty


@pytest.mark.parametrize("day,n", [(dt.date(2026, 3, 29), 46), (dt.date(2026, 10, 25), 50)])
def test_clock_change_days(engine, day, n):
    with engine.begin() as conn:
        write_forecast(conn, _register(conn), day, _quantiles(day))
        assert len(read_predictions(conn, day)) == n


def test_crossed_quantiles_are_rejected_by_the_database(engine):
    q = _quantiles()
    q.iloc[0, q.columns.get_loc("q10")] = 10_000.0
    with pytest.raises(IntegrityError, match="quantiles_ordered"), engine.begin() as conn:
        write_forecast(conn, _register(conn), DAY, q)
    # The transaction rolled back: no half-written run is left behind.
    with engine.connect() as conn:
        assert conn.execute(sa.text("SELECT count(*) FROM forecast_runs")).scalar() == 0


@pytest.mark.parametrize(
    "bad",
    [
        lambda q: q.iloc[:-1],  # a period missing
        lambda q: q.drop(columns="q90"),
        lambda q: _quantiles(DAY + dt.timedelta(days=1)),  # the wrong day
    ],
)
def test_bad_frames_are_rejected_before_writing(engine, bad):
    with engine.begin() as conn:
        version = _register(conn)
        with pytest.raises(ValueError):
            write_forecast(conn, version, DAY, bad(_quantiles()))


def test_issue_time_must_precede_delivery(engine):
    with engine.begin() as conn, pytest.raises(ValueError, match="not before"):
        write_forecast(conn, _register(conn), DAY, _quantiles(), issued_at=day_periods(DAY)[3])


def test_unknown_model_version(engine):
    with engine.begin() as conn, pytest.raises(ValueError, match="no model version"):
        write_forecast(conn, 12345, DAY, _quantiles())


def test_engine_needs_a_url():
    with pytest.raises(DatabaseNotConfiguredError):
        engine_from_settings(Settings())
