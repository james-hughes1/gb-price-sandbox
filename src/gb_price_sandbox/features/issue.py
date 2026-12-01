"""Live issue path: build the feature rows for delivery day D as of the D-1 issue time.

The backtest builds one big dataset over the whole study period and slices it. A live forecast
can't: on the morning of D-1 only some of the data exists. This module builds a short window
ending on D with the *same* functions the backtest uses
(:func:`~gb_price_sandbox.features.dataset.assemble_raw`,
:func:`~gb_price_sandbox.features.dataset.add_calendar_and_lag_features` and
:func:`~gb_price_sandbox.features.explore.add_exploration_features`), after hiding every
realised value that would not have been published by the issue time.

Sharing those functions is what prevents training/serving skew. ``tests/test_issue.py`` checks
that D's model inputs built this way match the backtest's exactly. Because the issue path hides
all unpublished data, that test also fails if any feature leaks information from after the
issue time.

Known, accepted differences from the backtest: Elexon and PV_Live can revise recent values after
first publishing them, while the backtest only ever sees the final revision.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from gb_price_sandbox.backtest.walk_forward import HISTORY_DAYS
from gb_price_sandbox.config import Settings
from gb_price_sandbox.data.calendar import bank_holiday_dates, load_bank_holidays
from gb_price_sandbox.data.pv_live import load_solar_outturn
from gb_price_sandbox.features.dataset import (
    FEATURE_COLUMNS,
    PRICE_LAG_DAYS,
    add_calendar_and_lag_features,
    assemble_raw,
    london_midnight,
)
from gb_price_sandbox.features.explore import VOLATILITY_DAYS, add_exploration_features
from gb_price_sandbox.features.sets import FEATURE_GROUPS
from gb_price_sandbox.timing import PERIOD, published_cutoff

#: Days of history before D that the window includes. It must cover the longest price lag, the
#: D-2 volatility window and the published prices a history model is given, plus a week of
#: margin; tests fail if it is too short.
ISSUE_LOOKBACK_DAYS = max(max(PRICE_LAG_DAYS), VOLATILITY_DAYS + 2, HISTORY_DAYS + 1) + 7

#: Every column any model can be given: the core set plus every optional feature group.
MODEL_INPUT_COLUMNS: tuple[str, ...] = (
    *FEATURE_COLUMNS,
    *(c for g in FEATURE_GROUPS for c in g.columns),
)

#: Realised (outturn) series, hidden for periods not yet published at the issue time.
REALISED_COLUMNS: tuple[str, ...] = ("price", "volume_mwh", "solar_mw")


def mask_unpublished(frame: pd.DataFrame, day: dt.date, hour: int = 10) -> pd.DataFrame:
    """Set realised columns to NaN for periods that end after the publication cutoff.

    The cutoff is :func:`~gb_price_sandbox.timing.published_cutoff`.

    Applied even when the source has no data yet, so a late or repeated run (say a backfill at
    15:00 on D-1, or a week later) builds exactly what a run at the issue time would have.
    """
    out = frame.copy()
    late = out.index + PERIOD > published_cutoff(day, hour)
    for col in REALISED_COLUMNS:
        if col in out:
            out.loc[late, col] = float("nan")
    return out


def issue_features(
    raw: pd.DataFrame,
    day: dt.date,
    *,
    solar: pd.DataFrame | None = None,
    holidays: set[dt.date] | None = None,
    hour: int = 10,
) -> pd.DataFrame:
    """Every feature for the window in ``raw``, as known at delivery day ``day``'s issue time.

    Args:
        raw: Output of :func:`~gb_price_sandbox.features.dataset.assemble_raw` for a window
            ending on ``day`` (complete half-hourly UTC grid). Realised values after the issue
            time may be present: they are masked here.
        day: Delivery day D being forecast.
        solar: Half-hourly ``solar_mw`` (PV_Live outturn), masked the same way.
        holidays: Bank holiday dates.
        hour: Issue hour, London time on D-1.

    Returns:
        The window with the dataset and exploration columns. Rows of ``day`` hold its model
        inputs, and ``price`` is NaN wherever it was unknown at the issue time. Columns
        normalised over the whole frame (``demand_z`` and the ``*_asinh`` variants) depend on
        the window and are not model inputs.
    """
    frame = raw.copy()
    if solar is not None:
        frame["solar_mw"] = solar["solar_mw"].reindex(frame.index)
    frame = mask_unpublished(frame, day, hour)
    solar_masked = frame.pop("solar_mw").to_frame() if "solar_mw" in frame else None

    frame = add_calendar_and_lag_features(frame, PRICE_LAG_DAYS, hour)
    return add_exploration_features(frame, solar=solar_masked, holidays=holidays, hour=hour)


def build_issue_frame(
    day: dt.date,
    settings: Settings,
    *,
    hour: int = 10,
    lookback_days: int = ISSUE_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Load data and build the feature window for forecasting delivery day ``day``.

    Covers delivery days ``[day - lookback_days, day]``. Pass it to
    :func:`issue_rows` for D's model inputs. A model that also needs recent published prices
    (a :class:`~gb_price_sandbox.models.base.HistoryForecaster`) can take them from the
    earlier rows.

    Args:
        day: Delivery day D being forecast.
        settings: Application settings.
        hour: Issue hour, London time on D-1.
        lookback_days: Days of history before D to include.

    Returns:
        See :func:`issue_features`.
    """
    start_day = day - dt.timedelta(days=lookback_days)
    end_day = day + dt.timedelta(days=1)
    raw = assemble_raw(start_day, end_day, settings, hour=hour)
    start, end = london_midnight(start_day), london_midnight(end_day)
    # Outturn after the issue-time cutoff would be masked anyway, so don't ask for it (on the
    # live morning it doesn't exist yet).
    solar = load_solar_outturn(start, min(end, published_cutoff(day, hour)), settings)
    holidays = bank_holiday_dates(load_bank_holidays(settings, until=day))
    return issue_features(raw, day, solar=solar, holidays=holidays, hour=hour)


def issue_rows(frame: pd.DataFrame, day: dt.date) -> pd.DataFrame:
    """Delivery day ``day``'s rows of an issue frame (46, 48 or 50 periods)."""
    return frame[frame["delivery_day"] == day]
