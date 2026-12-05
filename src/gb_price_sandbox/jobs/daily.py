"""The daily job: retrain what's due, forecast tomorrow, plan the battery, score yesterday.

``python -m gb_price_sandbox.jobs.daily`` brings the database schema up to date, then runs
:mod:`~gb_price_sandbox.jobs.retrain`, :mod:`~gb_price_sandbox.jobs.forecast` and
:mod:`~gb_price_sandbox.jobs.score` in one process, so one scheduled Cloud Run job covers the
whole morning. Every step is idempotent, so a re-run after a failure only does what's missing.
Run it at or after 10:00 London: the forecast step refuses to run before the issue time (the
scoring step still runs).
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys

from gb_price_sandbox.config import get_settings
from gb_price_sandbox.db import migrate
from gb_price_sandbox.db.store import engine_from_settings
from gb_price_sandbox.jobs.forecast import TooEarlyError, forecast, plan_dispatch, report
from gb_price_sandbox.jobs.retrain import LIVE_MODELS, next_delivery_day, retrain
from gb_price_sandbox.jobs.score import report as report_scores
from gb_price_sandbox.jobs.score import score


def main(argv: list[str] | None = None) -> int:
    """Command line entry point. Returns the exit code (1 if any step failed for any model)."""
    parser = argparse.ArgumentParser(prog="python -m gb_price_sandbox.jobs.daily")
    parser.add_argument(
        "--day",
        type=dt.date.fromisoformat,
        default=None,
        help="delivery day to forecast, YYYY-MM-DD (default: tomorrow)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    settings = get_settings()
    engine = engine_from_settings(settings)
    # New code can need new tables: apply any pending migrations first (a no-op otherwise).
    migrate.upgrade(settings.database_url)
    day = args.day or next_delivery_day()
    retrained = retrain(day, settings, engine, models=LIVE_MODELS)
    too_early = None
    try:
        forecasts = forecast(day, settings, engine, models=LIVE_MODELS)
    except TooEarlyError as exc:
        too_early, forecasts = exc, []
    plans = plan_dispatch(day, engine)
    # Independent of today's forecast: scores every past day whose prices are now published.
    scores = score(settings, engine)

    print(f"Retrain for forecasts from {day}")
    for o in retrained:
        print(f"  {o.model_name:<20} {o.status:<12} version={o.version_id}  {o.reason}")
    if too_early is not None:
        print(f"Not forecasting: {too_early}")
    report(f"Forecasts for {day}", forecasts)
    report(f"Battery plans for {day}", plans)
    report_scores("Scores", scores)
    statuses = [o.status for o in [*retrained, *forecasts, *plans, *scores]]
    return 1 if too_early is not None or "failed" in statuses else 0


if __name__ == "__main__":
    sys.exit(main())
