"""Track record roll-ups: same days for every model, pooled (not averaged) totals."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from gb_price_sandbox import app_data
from gb_price_sandbox import track_record as tr
from gb_price_sandbox.db.store import LatestForecast
from gb_price_sandbox.optimise import PERFECT_FORESIGHT

D1, D2, D3 = dt.date(2026, 12, 1), dt.date(2026, 12, 2), dt.date(2026, 12, 3)
BATTERY = {"power_mw": 1.0, "energy_mwh": 2.0}
OTHER = {"power_mw": 5.0, "energy_mwh": 10.0}


def _row(day, model, *, mae=10.0, rmse=12.0, periods=48, earned=50.0, perfect=100.0, **kw):
    issued = pd.Timestamp(day - dt.timedelta(days=1)).tz_localize("Europe/London").replace(hour=10)
    row = {
        "delivery_day": day,
        "model_name": model,
        "model_version_id": 1,
        "issued_at": issued.tz_convert("UTC"),
        "created_at": (issued + pd.Timedelta(minutes=16)).tz_convert("UTC"),
        "periods": periods,
        "mae": mae,
        "rmse": rmse,
        "pinball": mae / 2,
        "crps": mae * 0.8,
        "coverage": 0.8,
        "battery": BATTERY,
        "expected_revenue": 60.0,
        "realised_revenue": earned,
        "perfect_revenue": perfect,
        "capture_rate": earned / perfect if earned is not None and perfect else np.nan,
        "cycles": 1.0,
    }
    row.update(kw)
    return row


def frame(rows):
    out = pd.DataFrame(rows)
    num = ["realised_revenue", "perfect_revenue", "capture_rate", "mae"]
    out[num] = out[num].astype(float)
    return out


def test_is_live():
    scores = frame([_row(D1, "LEAR"), _row(D2, "LEAR")])
    # Backfilled: stored a week after D2 was delivered.
    scores.loc[1, "created_at"] = pd.Timestamp("2026-12-09 12:00", tz="UTC")
    assert tr.is_live(scores).tolist() == [True, False]


def test_for_battery_keeps_one_row_per_day_and_model():
    scores = frame(
        [
            _row(D1, "LEAR", earned=50.0),
            _row(D1, "LEAR", earned=999.0, battery=OTHER),  # same run, another battery's plan
            _row(D1, "LightGBM", battery=None, earned=None, perfect=None),  # no plan yet
        ]
    )
    daily = tr.for_battery(scores, BATTERY)
    assert len(daily) == 2
    assert daily.set_index("model_name").loc["LEAR", "realised_revenue"] == 50.0
    assert np.isnan(daily.set_index("model_name").loc["LightGBM", "realised_revenue"])


def test_capture_rate_is_pooled_over_common_days():
    daily = tr.for_battery(
        frame(
            [
                _row(D1, "LEAR", earned=90.0, perfect=100.0),  # a big day: 90%
                _row(D1, "LightGBM", earned=80.0, perfect=100.0),
                _row(D2, "LEAR", earned=1.0, perfect=10.0),  # a flat day: 10%
                _row(D2, "LightGBM", earned=9.0, perfect=10.0),
                _row(D3, "LEAR", earned=100.0, perfect=100.0),  # LightGBM has no D3: dropped
            ]
        ),
        BATTERY,
    )
    table = tr.capture_table(daily)
    assert table.loc["LEAR", "Capture rate"] == pytest.approx(91 / 110)  # not mean(0.9, 0.1)
    assert table.loc["LightGBM", "Capture rate"] == pytest.approx(89 / 110)
    assert table.loc[PERFECT_FORESIGHT, "Revenue (GBP)"] == 110.0
    assert (table["Days"] == 2).all()

    cum = tr.cumulative_revenue(daily)
    assert list(cum.index) == [D1, D2]
    assert cum.loc[D2].to_dict() == {"LEAR": 91.0, "LightGBM": 89.0, PERFECT_FORESIGHT: 110.0}


def test_unsettled_day_counts_for_accuracy_but_not_revenue():
    daily = tr.for_battery(
        frame(
            [
                _row(D1, "LEAR"),
                _row(D2, "LEAR", earned=None, perfect=None, periods=47),  # unpriced half-hour
            ]
        ),
        BATTERY,
    )
    assert tr.scored_days(daily) == [D1, D2]
    assert tr.settled_days(daily) == [D1]
    assert tr.capture_table(daily).loc["LEAR", "Days"] == 1
    assert tr.forecast_leaderboard(daily).loc["LEAR", "Days"] == 2


def test_forecast_metrics_are_pooled_over_half_hours():
    daily = tr.for_battery(
        frame(
            [
                _row(D1, "LEAR", mae=10.0, rmse=10.0, periods=48),
                _row(D2, "LEAR", mae=40.0, rmse=40.0, periods=46),  # spring clock change
            ]
        ),
        BATTERY,
    )
    board = tr.forecast_leaderboard(daily)
    assert board.loc["LEAR", "MAE"] == pytest.approx((10 * 48 + 40 * 46) / 94)
    assert board.loc["LEAR", "RMSE"] == pytest.approx(np.sqrt((100 * 48 + 1600 * 46) / 94))


def test_empty_record():
    daily = tr.for_battery(frame([_row(D1, "LEAR")]).iloc[:0], BATTERY)
    assert tr.forecast_leaderboard(daily).empty
    assert tr.capture_table(daily).empty
    assert tr.cumulative_revenue(daily).empty


def test_forecast_is_stale():
    latest = LatestForecast(
        D2, pd.Timestamp("2026-12-01 10:00", tz="UTC"), pd.Timestamp("2026-12-01 10:16", tz="UTC")
    )
    assert not app_data.forecast_is_stale(latest, now=pd.Timestamp("2026-12-02 10:20", tz="UTC"))
    assert app_data.forecast_is_stale(latest, now=pd.Timestamp("2026-12-02 12:30", tz="UTC"))
    assert not app_data.forecast_is_stale(None)


def test_leaderboard_has_coverage_error():
    daily = tr.for_battery(frame([_row(D1, "LEAR", coverage=0.65)]), BATTERY)
    assert tr.forecast_leaderboard(daily).loc["LEAR", "Coverage error"] == pytest.approx(0.15)


def test_daily_metric_uses_common_days():
    daily = tr.for_battery(
        frame(
            [
                _row(D1, "LEAR", mae=10.0, coverage=0.9),
                _row(D1, "LightGBM", mae=8.0, coverage=0.8),
                _row(D2, "LEAR", mae=50.0),  # LightGBM missing on D2
            ]
        ),
        BATTERY,
    )
    mae = tr.daily_metric(daily, "MAE")
    assert list(mae.index) == [D1]
    assert mae.loc[D1].to_dict() == {"LEAR": 10.0, "LightGBM": 8.0}
    assert tr.daily_metric(daily, "Coverage error").loc[D1, "LEAR"] == pytest.approx(0.1)


def test_daily_price_summary_and_peak():
    periods = pd.date_range("2026-12-01 00:00", periods=96, freq="30min", tz="Europe/London")
    realised = pd.Series(50.0, index=periods.tz_convert("UTC"))
    realised.iloc[37] = 900.0  # a spike at 18:30 on D1
    realised.iloc[60] = np.nan  # an unpriced half-hour on D2
    forecasts = pd.DataFrame(
        {
            "delivery_day": [D1] * 48 + [D2] * 48,
            "model_name": "LEAR",
            "period_start": realised.index,
            "q10": 30.0,
            "q50": 60.0,
            "q90": 120.0,
        }
    )
    forecasts.loc[37, "q90"] = 400.0
    s = tr.daily_price_summary(realised, forecasts, "Actual").set_index(["delivery_day", "source"])
    assert s.loc[(D1, "Actual"), "high"] == 900.0
    assert s.loc[(D1, "Actual"), "low"] == 50.0
    assert s.loc[(D2, "Actual"), "mean"] == 50.0  # the gap is skipped, not zero
    assert s.loc[(D1, "LEAR"), "high"] == 60.0
    assert s.loc[(D1, "LEAR"), "band_high"] == 400.0
    assert tr.peak_period(realised) == pd.Timestamp("2026-12-01 18:30", tz="Europe/London")
    assert tr.peak_period(realised.iloc[:0]) is None
