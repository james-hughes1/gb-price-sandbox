"""The daily job: retrain what's due, forecast tomorrow, plan the battery.

``python -m gb_price_sandbox.jobs.daily`` runs :mod:`~gb_price_sandbox.jobs.retrain` then
:mod:`~gb_price_sandbox.jobs.forecast` in one process, so one scheduled Cloud Run job covers the
whole morning. Every step is idempotent, so a re-run after a failure only does what's missing.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys

from gb_price_sandbox.config import get_settings
from gb_price_sandbox.db.store import engine_from_settings
from gb_price_sandbox.jobs.forecast import forecast, plan_dispatch, report
from gb_price_sandbox.jobs.retrain import LIVE_MODELS, next_delivery_day, retrain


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
    day = args.day or next_delivery_day()
    retrained = retrain(day, settings, engine, models=LIVE_MODELS)
    forecasts = forecast(day, settings, engine, models=LIVE_MODELS)
    plans = plan_dispatch(day, engine)

    print(f"Retrain for forecasts from {day}")
    for o in retrained:
        print(f"  {o.model_name:<20} {o.status:<12} version={o.version_id}  {o.reason}")
    report(f"Forecasts for {day}", forecasts)
    report(f"Battery plans for {day}", plans)
    statuses = [o.status for o in retrained] + [o.status for o in [*forecasts, *plans]]
    return 1 if "failed" in statuses else 0


if __name__ == "__main__":
    sys.exit(main())
