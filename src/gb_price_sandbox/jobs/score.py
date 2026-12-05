"""Scoring job: once a day's prices are published, score every forecast and battery plan for it.

Run it daily after the forecast job (the daily job runs it last):
``python -m gb_price_sandbox.jobs.score``. It

1. finds every forecast run and dispatch plan without a score, for delivery days whose prices
   should all be published by now (normally just yesterday; more if a run was missed),
2. fetches those days' Market Index Prices from Elexon into ``realised_prices``,
3. scores each forecast with the backtest leaderboard's own metrics
   (:func:`~gb_price_sandbox.backtest.evaluate.leaderboard`), and
4. settles each battery plan at the realised prices and compares it with perfect foresight
   (the same battery optimised on the realised prices), giving the **live capture rate**.

Idempotent like the other jobs: scores are written once, and a re-run only scores what's
missing. A day with unpriced periods waits up to :data:`INCOMPLETE_GRACE` in case Elexon is
late. After that it is scored as it stands: forecast metrics on the priced periods, and no
revenue or capture rate, since the plan can't be settled (the backtest skips such days too).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
from sqlalchemy.engine import Engine

from gb_price_sandbox.backtest.evaluate import leaderboard
from gb_price_sandbox.config import Settings, get_settings
from gb_price_sandbox.data.elexon import fetch_market_index_price
from gb_price_sandbox.data.http import make_session
from gb_price_sandbox.db.store import (
    engine_from_settings,
    pending_scores,
    read_dispatch,
    read_predictions,
    read_realised_prices,
    write_dispatch_score,
    write_forecast_score,
    write_realised_prices,
)
from gb_price_sandbox.models.base import QUANTILE_COLUMNS
from gb_price_sandbox.optimise.battery import (
    BatterySpec,
    capture_rate,
    optimise_dispatch,
    settle,
    summarise,
)
from gb_price_sandbox.timing import LONDON, MID_PUBLICATION_MARGIN, PERIOD, day_periods

log = logging.getLogger(__name__)

#: How long after a delivery day ends to wait for prices missing from it before scoring anyway.
INCOMPLETE_GRACE = pd.Timedelta(days=2)

#: Pulls Market Index Prices for ``[start, end)``: a frame indexed by period start (UTC) with
#: ``price`` and ``volume`` columns.
PriceFetcher = Callable[[pd.Timestamp, pd.Timestamp], pd.DataFrame]


@dataclass(frozen=True)
class ScoreOutcome:
    """What happened to one model's forecast (and its plans) for one delivery day."""

    day: dt.date
    model_name: str
    status: Literal["done", "waiting", "failed"]
    reason: str


def scoreable_through(now: pd.Timestamp) -> dt.date:
    """Last delivery day whose every price should be published at ``now``.

    Day D's last period ends at midnight London time, and Elexon publishes it within
    :data:`~gb_price_sandbox.timing.MID_PUBLICATION_MARGIN`, so D is scoreable from about 01:00.
    """
    return (now - MID_PUBLICATION_MARGIN).tz_convert(LONDON).date() - dt.timedelta(days=1)


def _consecutive_runs(days: Sequence[dt.date]) -> list[tuple[dt.date, dt.date]]:
    """Group sorted ``days`` into ``(first, last)`` runs of consecutive days."""
    runs: list[tuple[dt.date, dt.date]] = []
    for day in days:
        if runs and day == runs[-1][1] + dt.timedelta(days=1):
            runs[-1] = (runs[-1][0], day)
        else:
            runs.append((day, day))
    return runs


def fetch_realised(days: Sequence[dt.date], engine: Engine, fetch: PriceFetcher) -> int:
    """Fetch the realised prices of ``days`` and store them; return the rows inserted or changed.

    Consecutive days are fetched together, and gaps between them are skipped, so scoring a
    backfilled day from long ago doesn't pull every price since.
    """
    changed = 0
    for first, last in _consecutive_runs(sorted(days)):
        prices = fetch(day_periods(first)[0], day_periods(last)[-1] + PERIOD)
        with engine.begin() as conn:
            changed += write_realised_prices(conn, prices)
    return changed


def forecast_score(forecast: pd.DataFrame, realised: pd.Series) -> dict[str, float]:
    """Score one forecast against the realised prices, on the periods that have a price.

    Args:
        forecast: Quantile columns indexed by period start (UTC).
        realised: Realised prices, same index (NaN: no price).

    Returns:
        ``periods``, ``mae``, ``rmse``, ``pinball``, ``crps`` and ``coverage`` as the backtest
        leaderboard computes them.

    Raises:
        ValueError: No period has a realised price.
    """
    frame = forecast[list(QUANTILE_COLUMNS)].assign(y=realised)
    if frame["y"].isna().all():
        raise ValueError("no period has a realised price")
    row = leaderboard({"model": frame}).loc["model"]
    return {
        "periods": int(row["Periods"]),
        "mae": float(row["MAE"]),
        "rmse": float(row["RMSE"]),
        "pinball": float(row["Pinball"]),
        "crps": float(row["CRPS"]),
        "coverage": float(row["Coverage 80%"]),
    }


def dispatch_score(
    plan: pd.DataFrame, realised: pd.Series, battery: BatterySpec, perfect_revenue: float | None
) -> dict[str, Any]:
    """Settle a stored battery plan at the realised prices.

    Args:
        plan: The plan's ``charge_mw`` and ``discharge_mw``, indexed by period start (UTC).
        realised: Realised prices, same index (NaN: no price).
        battery: The battery the plan was made for.
        perfect_revenue: Perfect-foresight revenue of ``battery`` on this day, or ``None`` if
            some price is missing.

    Returns:
        Keyword arguments for :func:`~gb_price_sandbox.db.store.write_dispatch_score`.
    """
    schedule = plan[["charge_mw", "discharge_mw"]].assign(revenue=0.0)
    cycles = summarise(schedule, battery)["cycles"]
    if perfect_revenue is None or realised.isna().any():
        return {
            "realised_revenue": None,
            "perfect_revenue": None,
            "capture_rate": None,
            "cycles": cycles,
        }
    revenue = float(settle(schedule, realised).sum())
    return {
        "realised_revenue": revenue,
        "perfect_revenue": perfect_revenue,
        # Undefined when perfect foresight earns nothing (prices flat all day).
        "capture_rate": capture_rate(revenue, perfect_revenue) if perfect_revenue > 0 else None,
        "cycles": cycles,
    }


def _score_day(day: dt.date, pending: pd.DataFrame, engine: Engine) -> list[ScoreOutcome]:
    """Score every pending run and plan of ``day`` (prices already stored)."""
    with engine.connect() as conn:
        realised = read_realised_prices(conn, day)
        forecasts = read_predictions(conn, day)
        plans = read_dispatch(conn, day)

    complete = not realised.isna().any()
    perfect: dict[str, float] = {}  # by battery, as JSON: the same for every model

    def perfect_revenue(spec: BatterySpec) -> float | None:
        if not complete:
            return None
        key = json.dumps(dataclasses.asdict(spec), sort_keys=True)
        if key not in perfect:
            perfect[key] = float(optimise_dispatch(realised, spec)["revenue"].sum())
        return perfect[key]

    outcomes = []
    for (model, run_id), rows in pending.groupby(["model_name", "run_id"], sort=False):
        parts = []
        try:
            with engine.begin() as conn:  # a model's scores are written together or not at all
                if not rows["run_scored"].iloc[0]:
                    forecast = forecasts[forecasts["model_name"] == model]
                    scores = forecast_score(forecast.set_index("period_start"), realised)
                    write_forecast_score(conn, int(run_id), scores)
                    parts.append(f"MAE £{scores['mae']:.1f}/MWh over {scores['periods']} periods")
                for plan_id, battery in (
                    rows[["plan_id", "battery"]].dropna().itertuples(index=False)
                ):
                    spec = BatterySpec(**battery)
                    plan = plans[plans["plan_id"] == plan_id].set_index("period_start")
                    result = dispatch_score(plan, realised, spec, perfect_revenue(spec))
                    write_dispatch_score(conn, int(plan_id), **result)
                    if result["realised_revenue"] is None:
                        parts.append("plan not settled: some prices missing")
                    else:
                        rate = result["capture_rate"]
                        parts.append(
                            f"earned £{result['realised_revenue']:,.0f} of "
                            f"£{result['perfect_revenue']:,.0f}"
                            + (f" ({rate:.0%} captured)" if rate is not None else "")
                        )
        except Exception as exc:  # noqa: BLE001 - one model failing mustn't stop the rest
            log.exception("%s: scoring %s failed", model, day)
            outcomes.append(ScoreOutcome(day, model, "failed", f"{type(exc).__name__}: {exc}"))
            continue
        log.info("%s: scored %s: %s", model, day, "; ".join(parts))
        outcomes.append(ScoreOutcome(day, model, "done", "; ".join(parts)))
    return outcomes


def score(
    settings: Settings,
    engine: Engine,
    *,
    days: Sequence[dt.date] | None = None,
    now: pd.Timestamp | None = None,
    fetch: PriceFetcher | None = None,
) -> list[ScoreOutcome]:
    """Score every unscored forecast and plan whose delivery day's prices should be published.

    Args:
        settings: Application settings (Elexon URL and timeout).
        engine: Database with the forecasts, plans and scores.
        days: Only score these delivery days (default: every day with something to score).
        now: Current time (default: the wall clock).
        fetch: Price source (default: the Elexon API).

    Returns:
        One outcome per (day, model) that had something to score.
    """
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    with engine.connect() as conn:
        pending = pending_scores(conn, scoreable_through(now))
    if days is not None:
        pending = pending[pending["delivery_day"].isin(list(days))]
    if pending.empty:
        return []

    if fetch is None:
        session = make_session()

        def fetch(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
            return fetch_market_index_price(start, end, settings, session)

    pending_days = sorted(set(pending["delivery_day"]))
    try:
        changed = fetch_realised(pending_days, engine, fetch)
    except Exception as exc:  # noqa: BLE001 - reported per model, like every other failure
        log.exception("fetching realised prices failed")
        reason = f"fetching prices failed: {type(exc).__name__}: {exc}"
        return [
            ScoreOutcome(day, model, "failed", reason)
            for day, model in pending[["delivery_day", "model_name"]]
            .drop_duplicates()
            .itertuples(index=False)
        ]
    log.info("realised prices: %d rows new or changed", changed)

    outcomes = []
    for day, group in pending.groupby("delivery_day"):
        with engine.connect() as conn:
            missing = int(read_realised_prices(conn, day).isna().sum())
        give_up = day_periods(day)[-1] + PERIOD + INCOMPLETE_GRACE
        if missing and now < give_up:
            reason = f"{missing} periods have no price yet; retrying until {give_up}"
            outcomes += [
                ScoreOutcome(day, model, "waiting", reason)
                for model in group["model_name"].unique()
            ]
            continue
        outcomes += _score_day(day, group, engine)
    return outcomes


def report(title: str, outcomes: list[ScoreOutcome]) -> None:
    """Print a one-line summary per (day, model)."""
    print(title)
    if not outcomes:
        print("  nothing to score")
    for o in outcomes:
        print(f"  {o.day}  {o.model_name:<20} {o.status:<8} {o.reason}")


def main(argv: list[str] | None = None) -> int:
    """Command line entry point. Returns the exit code (1 if anything failed)."""
    parser = argparse.ArgumentParser(prog="python -m gb_price_sandbox.jobs.score")
    parser.add_argument(
        "--day",
        type=dt.date.fromisoformat,
        action="append",
        default=None,
        help="only score this delivery day, YYYY-MM-DD; repeatable (default: all unscored)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    settings = get_settings()
    outcomes = score(settings, engine_from_settings(settings), days=args.day)
    report("Scores", outcomes)
    return 1 if any(o.status == "failed" for o in outcomes) else 0


if __name__ == "__main__":
    sys.exit(main())
