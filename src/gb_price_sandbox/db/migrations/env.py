"""Alembic environment: connects to the database and runs migrations against the schema."""

from __future__ import annotations

from alembic import context
from sqlalchemy import create_engine, pool

from gb_price_sandbox.config import get_settings
from gb_price_sandbox.db.schema import metadata

config = context.config
target_metadata = metadata


def _url() -> str:
    # Set by gb_price_sandbox.db.migrate; otherwise (the `alembic` CLI) from GBPS_DATABASE_URL.
    url = config.attributes.get("url") or get_settings().database_url
    if not url:
        raise RuntimeError("Set GBPS_DATABASE_URL to run migrations.")
    return url


def run_migrations_offline() -> None:
    """Write the SQL to stdout instead of running it (``alembic upgrade head --sql``)."""
    context.configure(url=_url(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run the migrations in one transaction (Postgres can roll back schema changes)."""
    engine = create_engine(_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
