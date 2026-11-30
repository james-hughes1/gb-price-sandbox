"""Run Alembic migrations from code, so they work from the installed package (e.g. in Docker).

Command line: ``python -m gb_price_sandbox.db upgrade`` (see :mod:`gb_price_sandbox.db.__main__`).
For writing new migrations, ``alembic.ini`` at the repo root points at the same folder.
"""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def alembic_config(url: str) -> Config:
    """Alembic config for the package's migrations against ``url``.

    The URL goes in ``attributes`` rather than the ini-style options, which would choke on a
    ``%`` in a password and could be printed by Alembic.
    """
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    config.attributes["url"] = url
    return config


def upgrade(url: str, revision: str = "head") -> None:
    """Apply migrations up to ``revision`` (default: the latest)."""
    command.upgrade(alembic_config(url), revision)


def downgrade(url: str, revision: str) -> None:
    """Revert migrations down to ``revision`` (``"base"`` removes every table)."""
    command.downgrade(alembic_config(url), revision)


def current(url: str) -> None:
    """Print the revision the database is at."""
    command.current(alembic_config(url))
