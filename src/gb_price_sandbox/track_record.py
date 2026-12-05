"""Live track record: roll the daily scores up into a leaderboard, capture rates and revenue.

Input is :func:`~gb_price_sandbox.db.store.read_scores`: one row per (forecast run, dispatch
plan) and day. Everything here is plain pandas, so it is tested without a database.

Two rules, both borrowed from the backtest so live and backtest numbers mean the same thing:

- **Same days for every model.** A model that missed a hard day mustn't look better for it, so
  each table only uses days on which every model has a score (or a settled plan).
- **Pool, don't average.** The capture rate over many days is total revenue over total
  perfect-foresight revenue, not the mean of daily rates (a flat day with £3 at stake would
  count as much as a volatile one with £300). Error metrics are pooled over half-hours.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from gb_price_sandbox.optimise import PERFECT_FORESIGHT
from gb_price_sandbox.timing import LONDON, delivery_day

FORECAST_METRICS = ("mae", "rmse", "pinball", "crps", "coverage")


def is_live(scores: pd.DataFrame) -> pd.Series:
    """Whether each forecast was stored before its delivery day began.

    Those are the genuine live forecasts. The rest were backfilled later (``--day`` on a past
    day): their inputs are still point-in-time, but they were made by today's code with
    hindsight about which models and settings work, so the track record keeps them apart.
    """
    day_start = pd.to_datetime(scores["delivery_day"]).dt.tz_localize(LONDON).dt.tz_convert("UTC")
    return scores["created_at"] < day_start


def for_battery(scores: pd.DataFrame, battery: dict[str, float]) -> pd.DataFrame:
    """One row per (day, model): its forecast scores and its plan's scores for ``battery``.

    Forecast scores don't depend on the battery; plan scores do. Runs without a plan for
    ``battery`` keep their forecast scores, with NaN plan scores.
    """
    plan_cols = [
        "expected_revenue",
        "realised_revenue",
        "perfect_revenue",
        "capture_rate",
        "cycles",
    ]
    match = scores["battery"].map(lambda b: b == battery)
    plans = scores.loc[match, ["delivery_day", "model_name", *plan_cols]]
    runs = scores.drop(columns=["battery", *plan_cols]).drop_duplicates(
        ["delivery_day", "model_name"]
    )
    return runs.merge(plans, on=["delivery_day", "model_name"], how="left").sort_values(
        ["delivery_day", "model_name"], ignore_index=True
    )


def _common_days(frame: pd.DataFrame, ok: pd.Series) -> list[dt.date]:
    """Days on which every model in ``frame`` has ``ok`` true."""
    models = frame["model_name"].nunique()
    good = frame[ok].groupby("delivery_day")["model_name"].nunique()
    return sorted(good[good == models].index)


def scored_days(daily: pd.DataFrame) -> list[dt.date]:
    """Days on which every model's forecast has been scored."""
    return _common_days(daily, daily["mae"].notna())


def settled_days(daily: pd.DataFrame) -> list[dt.date]:
    """Days on which every model's battery plan was settled at realised prices."""
    return _common_days(daily, daily["realised_revenue"].notna())


def forecast_leaderboard(daily: pd.DataFrame) -> pd.DataFrame:
    """Forecast accuracy per model since go-live, on the days every model was scored.

    Args:
        daily: Output of :func:`for_battery`.

    Returns:
        One row per model with ``MAE``, ``RMSE``, ``Pinball``, ``CRPS`` (£/MWh),
        ``Coverage 80%``, ``Coverage error`` (distance from the ideal 80%) and ``Days``,
        pooled over every half-hour of those days (the same definitions as the backtest
        leaderboard), sorted by CRPS. Empty if no day qualifies.
    """
    days = scored_days(daily)
    columns = ["MAE", "RMSE", "Pinball", "CRPS", "Coverage 80%", "Coverage error", "Days"]
    if not days:
        return pd.DataFrame(columns=columns, dtype=float)
    rows = {}
    for name, d in daily[daily["delivery_day"].isin(days)].groupby("model_name"):
        w = d["periods"].to_numpy()

        def pooled(col: str, d: pd.DataFrame = d, w: np.ndarray = w) -> float:
            return float(np.average(d[col], weights=w))

        rows[name] = {
            "MAE": pooled("mae"),
            # RMSE pools as the root of the period-weighted mean of squares.
            "RMSE": float(np.sqrt(np.average(d["rmse"] ** 2, weights=w))),
            "Pinball": pooled("pinball"),
            "CRPS": pooled("crps"),
            "Coverage 80%": pooled("coverage"),
            "Coverage error": abs(pooled("coverage") - 0.8),
            "Days": len(d),
        }
    return pd.DataFrame.from_dict(rows, orient="index")[columns].sort_values("CRPS")


def capture_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Revenue and capture rate per model since go-live, on the days every plan was settled.

    Same columns as the Battery page's backtest table, so the two compare directly.

    Args:
        daily: Output of :func:`for_battery`.

    Returns:
        One row per model plus :data:`~gb_price_sandbox.optimise.PERFECT_FORESIGHT`, with
        ``Revenue (GBP)``, ``Cycles`` (total, the model rows only), ``Capture rate`` (pooled)
        and ``Days``. Empty if no day qualifies.
    """
    days = settled_days(daily)
    columns = ["Revenue (GBP)", "Cycles", "Capture rate", "Days"]
    if not days:
        return pd.DataFrame(columns=columns, dtype=float)
    d = daily[daily["delivery_day"].isin(days)]
    # Perfect foresight depends only on the day and the battery, so any model's copy will do.
    perfect = d.drop_duplicates("delivery_day")["perfect_revenue"].sum()
    rows = {
        name: {
            "Revenue (GBP)": g["realised_revenue"].sum(),
            "Cycles": g["cycles"].sum(),
            "Capture rate": g["realised_revenue"].sum() / perfect if perfect > 0 else np.nan,
            "Days": len(g),
        }
        for name, g in d.groupby("model_name")
    }
    rows[PERFECT_FORESIGHT] = {
        "Revenue (GBP)": perfect,
        "Cycles": np.nan,
        "Capture rate": 1.0 if perfect > 0 else np.nan,
        "Days": len(days),
    }
    return pd.DataFrame.from_dict(rows, orient="index")[columns]


def cumulative_revenue(daily: pd.DataFrame) -> pd.DataFrame:
    """Running total of realised revenue per model, and of perfect foresight, by day.

    Args:
        daily: Output of :func:`for_battery`.

    Returns:
        Indexed by delivery day (the settled days only), one column per model plus
        :data:`~gb_price_sandbox.optimise.PERFECT_FORESIGHT`, in GBP.
    """
    days = settled_days(daily)
    d = daily[daily["delivery_day"].isin(days)]
    # One row per (day, model) after for_battery, so "first" just reshapes.
    wide = d.pivot_table(
        index="delivery_day", columns="model_name", values="realised_revenue", aggfunc="first"
    )
    wide[PERFECT_FORESIGHT] = d.drop_duplicates("delivery_day").set_index("delivery_day")[
        "perfect_revenue"
    ]
    wide.columns.name = None
    return wide.sort_index().cumsum()


#: Leaderboard metric -> how to read it off one day's scores.
DAILY_METRICS = {
    "MAE": lambda d: d["mae"],
    "RMSE": lambda d: d["rmse"],
    "Pinball": lambda d: d["pinball"],
    "CRPS": lambda d: d["crps"],
    "Coverage error": lambda d: (d["coverage"] - 0.8).abs(),
}


def daily_metric(daily: pd.DataFrame, metric: str) -> pd.DataFrame:
    """One forecast metric per model, day by day, on the days every model was scored.

    Args:
        daily: Output of :func:`for_battery`.
        metric: A key of :data:`DAILY_METRICS`.

    Returns:
        Indexed by delivery day, one column per model.
    """
    d = daily[daily["delivery_day"].isin(scored_days(daily))]
    wide = d.assign(value=DAILY_METRICS[metric](d)).pivot_table(
        index="delivery_day", columns="model_name", values="value", aggfunc="first"
    )
    wide.columns.name = None
    return wide.sort_index()


def daily_price_summary(
    realised: pd.Series, forecasts: pd.DataFrame, actual_name: str
) -> pd.DataFrame:
    """Each day's spread of real prices and of each model's forecast, for a daily chart.

    Args:
        realised: Half-hourly realised prices, indexed by period start (UTC).
        forecasts: Long frame from
            :func:`~gb_price_sandbox.db.store.read_predictions_between`.
        actual_name: Label for the realised prices in the ``source`` column.

    Returns:
        One row per (day, source) with ``low``, ``mean`` and ``high`` (of the realised price, or
        of a model's median forecast), and for models ``band_low`` and ``band_high``: the lowest
        q10 and highest q90 of the day, how far the model thought prices *might* go. Days are
        London delivery days.
    """
    actual = realised.dropna()
    a = actual.groupby(delivery_day(actual.index)).agg(["min", "mean", "max"])
    a = a.rename(columns={"min": "low", "max": "high"}).assign(source=actual_name)
    f = forecasts.groupby(["delivery_day", "model_name"]).agg(
        low=("q50", "min"),
        mean=("q50", "mean"),
        high=("q50", "max"),
        band_low=("q10", "min"),
        band_high=("q90", "max"),
    )
    f = f.reset_index("model_name").rename(columns={"model_name": "source"})
    out = pd.concat([a, f]).rename_axis("delivery_day").reset_index()
    return out.sort_values(["delivery_day", "source"], ignore_index=True)


def peak_period(realised: pd.Series) -> pd.Timestamp | None:
    """Start (UTC) of the half-hour with the highest realised price, or ``None``."""
    actual = realised.dropna()
    return None if actual.empty else actual.idxmax()
