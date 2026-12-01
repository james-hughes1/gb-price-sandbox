"""Forecast job: tomorrow's price forecasts from each live model, then a battery plan for each.

Run it daily after the retrain job, at or after the 10:00 issue time:
``python -m gb_price_sandbox.jobs.forecast``. For each model it

1. loads the newest registered version built from the current code (checksum-verified),
2. builds delivery day D's inputs as known at the issue time
   (:func:`~gb_price_sandbox.features.issue.build_issue_frame`),
3. predicts through :func:`~gb_price_sandbox.backtest.predict_for_issue`, the backtest's own
   code path, and stores the forecast (:func:`~gb_price_sandbox.db.store.write_forecast`).

Then it optimises the reference battery against every stored forecast's median and stores each
schedule. Both steps are idempotent: the first forecast and plan for a day are final, so
re-running only fills in what's missing.

A forecast is stored only if every period has every quantile. An incomplete one (say NESO's
forecast for D was late) fails instead, so a later re-run can still produce a full forecast;
storing it would have made the gap permanent. For the same reason it refuses to run before the
issue time: inputs published between the run and 10:00 would be missing from a forecast that
can never be replaced.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import pandas as pd
from sqlalchemy.engine import Engine

from gb_price_sandbox.artifacts import load_model_version
from gb_price_sandbox.backtest import live_fingerprint, predict_for_issue
from gb_price_sandbox.config import Settings, get_settings
from gb_price_sandbox.db.store import (
    engine_from_settings,
    forecast_run_ids,
    latest_model_version,
    read_predictions,
    write_dispatch_plan,
    write_forecast,
)
from gb_price_sandbox.features.issue import build_issue_frame
from gb_price_sandbox.jobs.retrain import ISSUE_HOUR, LIVE_MODELS, next_delivery_day
from gb_price_sandbox.models import MODEL_SPECS_BY_NAME, MODELS, QUANTILE_COLUMNS
from gb_price_sandbox.optimise.battery import BatterySpec, optimise_dispatch
from gb_price_sandbox.timing import issue_time

log = logging.getLogger(__name__)

#: The battery planned against every live forecast: the Battery optimiser page's defaults.
LIVE_BATTERY = BatterySpec(
    power_mw=1.0, energy_mwh=2.0, round_trip_efficiency=0.88, max_cycles_per_day=1.0
)
#: The model whose plan the app leads with.
CHAMPION = "LightGBM"
#: Days past its refit cadence before a model version is reported as stale.
STALE_GRACE_DAYS = 2


class ModelNotTrainedError(RuntimeError):
    """No registered version of a model was built from the current code."""


class IncompleteForecastError(RuntimeError):
    """A model's forecast has missing values, so it isn't stored."""


class TooEarlyError(RuntimeError):
    """The forecast was asked for before its issue time."""


@dataclass(frozen=True)
class Outcome:
    """What happened to one model in one step."""

    model_name: str
    status: Literal["done", "already_done", "skipped", "failed"]
    reason: str
    id: int | None = None


def _forecast_one(
    name: str, day: dt.date, frame: pd.DataFrame, settings: Settings, engine: Engine
) -> int | None:
    """Forecast ``day`` with model ``name`` and store it; return the run id."""
    with engine.connect() as conn:
        version = latest_model_version(
            conn,
            name,
            fingerprint=live_fingerprint(MODELS[name]),
            trained_through_max=day - dt.timedelta(days=2),
        )
    if version is None:
        raise ModelNotTrainedError(f"no version of {name} built from the current code: retrain")
    age = (day - dt.timedelta(days=2) - version.trained_through).days
    if age > MODEL_SPECS_BY_NAME[name].retrain_every_days + STALE_GRACE_DAYS:
        log.warning("%s: version %s is %d days old", name, version.id, age)

    model = load_model_version(version, settings)
    quantiles = predict_for_issue(
        model,
        frame,
        day,
        features=version.config["features"],
        hour=version.config.get("issue_hour", ISSUE_HOUR),
    )
    gaps = quantiles[list(QUANTILE_COLUMNS)].isna().any(axis=1)
    if gaps.any():
        raise IncompleteForecastError(f"{int(gaps.sum())} of {len(gaps)} periods missing")
    with engine.begin() as conn:
        return write_forecast(conn, version.id, day, quantiles)


def forecast(
    day: dt.date,
    settings: Settings,
    engine: Engine,
    *,
    models: Sequence[str] = LIVE_MODELS,
    frame: pd.DataFrame | None = None,
    now: pd.Timestamp | None = None,
) -> list[Outcome]:
    """Forecast delivery day ``day`` with every model in ``models`` that hasn't already.

    Args:
        day: Delivery day D.
        settings: Application settings (data directory for artifacts and the data cache).
        engine: Database with the model registry and forecasts.
        models: Model names.
        frame: Issue-time features for ``day``; built if omitted, and only if needed.
        now: Current time (default: the wall clock).

    Returns:
        One outcome per model, with the forecast run's id.

    Raises:
        TooEarlyError: ``now`` is before ``day``'s issue time (10:00 London on D-1).
    """
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    issued = issue_time(day, ISSUE_HOUR)
    if now < issued:
        raise TooEarlyError(f"forecasts for {day} can't be made before {issued} (UTC)")
    with engine.connect() as conn:
        existing = forecast_run_ids(conn, day)
    outcomes = []
    for name in models:
        if name in existing:
            outcomes.append(Outcome(name, "already_done", "forecast exists", existing[name]))
            continue
        try:
            if frame is None:
                frame = build_issue_frame(day, settings, hour=ISSUE_HOUR)
            run_id = _forecast_one(name, day, frame, settings, engine)
        except Exception as exc:  # noqa: BLE001 - one model failing mustn't stop the rest
            log.exception("%s: forecast for %s failed", name, day)
            outcomes.append(Outcome(name, "failed", f"{type(exc).__name__}: {exc}"))
            continue
        if run_id is None:  # another run stored it between our check and our write
            outcomes.append(Outcome(name, "already_done", "forecast exists"))
        else:
            log.info("%s: stored forecast run %s for %s", name, run_id, day)
            outcomes.append(Outcome(name, "done", "forecast stored", run_id))
    return outcomes


def plan_dispatch(
    day: dt.date, engine: Engine, *, battery: BatterySpec = LIVE_BATTERY
) -> list[Outcome]:
    """Optimise ``battery`` against every stored forecast for ``day`` and store the schedules.

    Plans are made from the forecasts as stored, so what the app shows is exactly what was
    optimised. Each plan uses the forecast median, as in the backtest.

    Returns:
        One outcome per stored forecast, with the plan's id.
    """
    spec = dataclasses.asdict(battery)
    with engine.connect() as conn:
        preds = read_predictions(conn, day)
        run_ids = forecast_run_ids(conn, day)
    outcomes = []
    for name, group in preds.groupby("model_name", sort=False):
        try:
            prices = group.set_index("period_start")["q50"]
            schedule = optimise_dispatch(prices, battery)
            with engine.begin() as conn:
                plan_id = write_dispatch_plan(conn, run_ids[name], spec, schedule)
        except Exception as exc:  # noqa: BLE001 - one plan failing mustn't stop the rest
            log.exception("%s: dispatch plan for %s failed", name, day)
            outcomes.append(Outcome(name, "failed", f"{type(exc).__name__}: {exc}"))
            continue
        if plan_id is None:
            outcomes.append(Outcome(name, "already_done", "plan exists"))
        else:
            expected = schedule["revenue"].sum()
            log.info("%s: stored plan %s (expects £%.0f)", name, plan_id, expected)
            outcomes.append(Outcome(name, "done", f"expects £{expected:,.0f}", plan_id))
    return outcomes


def report(title: str, outcomes: list[Outcome]) -> None:
    """Print a one-line summary per model."""
    print(title)
    for o in outcomes:
        print(f"  {o.model_name:<20} {o.status:<12} id={o.id}  {o.reason}")


def main(argv: list[str] | None = None) -> int:
    """Command line entry point. Returns the exit code (1 if anything failed)."""
    parser = argparse.ArgumentParser(prog="python -m gb_price_sandbox.jobs.forecast")
    parser.add_argument(
        "--day",
        type=dt.date.fromisoformat,
        default=None,
        help="delivery day to forecast, YYYY-MM-DD (default: tomorrow)",
    )
    parser.add_argument(
        "--models", nargs="+", default=list(LIVE_MODELS), help="model names (default: live set)"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    settings = get_settings()
    engine = engine_from_settings(settings)
    day = args.day or next_delivery_day()
    try:
        forecasts = forecast(day, settings, engine, models=args.models)
    except TooEarlyError as exc:
        print(f"Not forecasting: {exc}")
        return 1
    plans = plan_dispatch(day, engine)
    report(f"Forecasts for {day}", forecasts)
    report(f"Battery plans for {day}", plans)
    return 1 if any(o.status == "failed" for o in [*forecasts, *plans]) else 0


if __name__ == "__main__":
    sys.exit(main())
