"""Live issue path: D's features built at issue time must match the backtest's exactly.

The reference is the backtest pipeline run over the whole period with every realised value
present, including D's own prices. The issue path builds a short window and hides everything
published after the D-1 issue time. If the two disagree, either the live features are skewed
from what the models were trained on, or a backtest feature uses data from after the issue time
(a leak). Both are bugs.
"""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from gb_price_sandbox.features import issue
from gb_price_sandbox.features.dataset import add_calendar_and_lag_features, london_midnight
from gb_price_sandbox.features.explore import add_exploration_features
from gb_price_sandbox.features.issue import (
    ISSUE_LOOKBACK_DAYS,
    MODEL_INPUT_COLUMNS,
    build_issue_frame,
    issue_features,
    issue_rows,
    mask_unpublished,
)
from gb_price_sandbox.timing import LONDON, PERIOD, published_cutoff

FIRST, LAST = dt.date(2024, 1, 1), dt.date(2024, 12, 1)
HOLIDAYS = {dt.date(2024, 5, 6), dt.date(2024, 8, 26)}


def _raw(first=FIRST, last=LAST, missing_share=0.01, seed=0):
    """Synthetic assemble_raw output plus PV_Live solar, with a sprinkle of missing values."""
    grid = pd.date_range(
        london_midnight(first),
        london_midnight(last),
        freq=PERIOD,
        inclusive="left",
        name="start_time",
    )
    rng = np.random.default_rng(seed)
    n = len(grid)
    raw = pd.DataFrame(index=grid)
    raw["price"] = rng.normal(80, 40, n)  # some negatives, like the real series
    raw["volume_mwh"] = rng.uniform(0, 3000, n)
    raw["demand_mw"] = rng.normal(28000, 4000, n)
    raw["wind_mw"] = rng.uniform(0, 15000, n)
    raw["residual_demand_mw"] = raw["demand_mw"] - raw["wind_mw"]
    solar = pd.DataFrame({"solar_mw": rng.uniform(0, 10000, n)}, index=grid)
    if missing_share:
        raw.loc[rng.random(n) < missing_share, "price"] = np.nan
        solar.loc[rng.random(n) < missing_share, "solar_mw"] = np.nan
    return raw, solar


def _backtest_features(raw, solar):
    """What the backtest sees: the whole period, every value present."""
    data = add_calendar_and_lag_features(raw)
    return add_exploration_features(data, solar=solar, holidays=HOLIDAYS)


def _window(frame, day):
    start, end = (
        london_midnight(day - dt.timedelta(days=ISSUE_LOOKBACK_DAYS)),
        london_midnight(day + dt.timedelta(days=1)),
    )
    return frame[(frame.index >= start) & (frame.index < end)]


DAYS = [
    dt.date(2024, 6, 12),  # ordinary Wednesday
    dt.date(2024, 3, 31),  # spring clock change: 46 periods
    dt.date(2024, 4, 1),  # day after, lags reach back across the change
    dt.date(2024, 10, 27),  # autumn clock change: 50 periods
    dt.date(2024, 10, 28),
    dt.date(2024, 5, 6),  # bank holiday
    dt.date(2024, 11, 25),  # near the end of the synthetic data
]


@pytest.mark.parametrize("day", DAYS, ids=str)
def test_issue_features_match_backtest(day):
    raw, solar = _raw()
    expected = issue_rows(_backtest_features(raw, solar), day)[list(MODEL_INPUT_COLUMNS)]
    # The window still holds D's realised prices and solar: issue_features must hide them.
    live = issue_features(_window(raw, day), day, solar=_window(solar, day), holidays=HOLIDAYS)
    got = issue_rows(live, day)[list(MODEL_INPUT_COLUMNS)]
    pd.testing.assert_frame_equal(got, expected, check_exact=False, rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize("day", DAYS, ids=str)
def test_lookback_covers_every_feature(day):
    # With complete data every model input of D is filled, so the window is long enough.
    raw, solar = _raw(missing_share=0)
    live = issue_features(_window(raw, day), day, solar=_window(solar, day), holidays=HOLIDAYS)
    rows = issue_rows(live, day)[list(MODEL_INPUT_COLUMNS)]
    assert not rows.isna().any().any(), rows.columns[rows.isna().any()].tolist()


def test_unpublished_values_are_hidden():
    day = dt.date(2024, 6, 12)
    raw, solar = _raw(missing_share=0)
    live = issue_features(_window(raw, day), day, solar=_window(solar, day), holidays=HOLIDAYS)
    cutoff = published_cutoff(day)
    known = live.index + PERIOD <= cutoff
    assert live.loc[~known, ["price", "volume_mwh", "solar_outturn_gw"]].isna().all().all()
    assert live.loc[known, ["price", "volume_mwh", "solar_outturn_gw"]].notna().all().all()
    # With a 10:00 issue time, D-1 prices up to the 08:30-09:00 period are known.
    last_known = live.index[known][-1].tz_convert(LONDON)
    assert (last_known.date(), last_known.hour, last_known.minute) == (
        day - dt.timedelta(days=1),
        8,
        30,
    )


def test_mask_is_idempotent_and_leaves_forecasts_alone():
    day = dt.date(2024, 6, 12)
    raw, _ = _raw(missing_share=0)
    once = mask_unpublished(raw, day)
    pd.testing.assert_frame_equal(mask_unpublished(once, day), once)
    pd.testing.assert_frame_equal(once[["demand_mw", "wind_mw"]], raw[["demand_mw", "wind_mw"]])


def test_build_issue_frame_loads_the_window(monkeypatch):
    day = dt.date(2024, 6, 12)
    raw, solar = _raw(missing_share=0)
    calls = {}

    def fake_assemble(start_day, end_day, settings, *, hour):
        calls["window"] = (start_day, end_day)
        start, end = london_midnight(start_day), london_midnight(end_day)
        return raw[(raw.index >= start) & (raw.index < end)]

    monkeypatch.setattr(issue, "assemble_raw", fake_assemble)

    def fake_solar(start, end, settings):
        calls["solar_end"] = end
        return solar

    monkeypatch.setattr(issue, "load_solar_outturn", fake_solar)
    monkeypatch.setattr(
        issue,
        "load_bank_holidays",
        lambda settings, until: pd.DataFrame({"date": pd.to_datetime(sorted(HOLIDAYS))}),
    )
    frame = build_issue_frame(day, settings=None)

    assert calls["window"] == (day - dt.timedelta(days=ISSUE_LOOKBACK_DAYS), day + dt.timedelta(1))
    assert len(issue_rows(frame, day)) == 48
    assert issue_rows(frame, day)["price"].isna().all()
    # Solar is only requested up to the issue-time cutoff: later outturn doesn't exist yet.
    assert calls["solar_end"] == published_cutoff(day)
