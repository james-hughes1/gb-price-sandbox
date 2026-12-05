"""Shared fixtures: a throwaway Postgres database for tests that need one.

Tests using these are skipped unless ``GBPS_TEST_DATABASE_URL`` points at a Postgres server the
tests may create and drop databases on (CI runs one as a service). Locally::

    docker run -d --name gbps-pg -e POSTGRES_PASSWORD=postgres -p 5433:5432 postgres:17
    GBPS_TEST_DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5433/postgres \\
        uv run pytest

Each test module gets its own freshly migrated database, dropped afterwards, and the tables are
emptied after every test.
"""

import os
import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy.engine import make_url

from gb_price_sandbox.db import migrate
from gb_price_sandbox.db.store import make_engine

ADMIN_URL = os.environ.get("GBPS_TEST_DATABASE_URL")


def fresh_database():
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
    url, drop = fresh_database()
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
                    "TRUNCATE predictions, forecast_runs, model_versions, realised_prices"
                    " RESTART IDENTITY CASCADE"
                )
            )
