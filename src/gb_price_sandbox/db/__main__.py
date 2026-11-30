"""Command line: ``python -m gb_price_sandbox.db {upgrade,downgrade,current}``.

Uses ``GBPS_DATABASE_URL``. Locally, with the URL in ``.env``::

    uv run --env-file .env python -m gb_price_sandbox.db upgrade
"""

from __future__ import annotations

import argparse

from sqlalchemy.engine import make_url

from gb_price_sandbox.config import get_settings
from gb_price_sandbox.db import migrate
from gb_price_sandbox.db.store import DatabaseNotConfiguredError


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the chosen migration command."""
    parser = argparse.ArgumentParser(prog="python -m gb_price_sandbox.db")
    sub = parser.add_subparsers(dest="command", required=True)
    up = sub.add_parser("upgrade", help="apply migrations")
    up.add_argument("revision", nargs="?", default="head")
    down = sub.add_parser("downgrade", help="revert migrations")
    down.add_argument("revision")
    sub.add_parser("current", help="show the database's revision")
    args = parser.parse_args(argv)

    url = get_settings().database_url
    if not url:
        raise DatabaseNotConfiguredError("Set GBPS_DATABASE_URL to use the database.")
    # Say which database, never the password.
    print(f"Database: {make_url(url).render_as_string(hide_password=True)}")
    if args.command == "upgrade":
        migrate.upgrade(url, args.revision)
    elif args.command == "downgrade":
        migrate.downgrade(url, args.revision)
    else:
        migrate.current(url)


if __name__ == "__main__":
    main()
