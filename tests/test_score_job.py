"""Scoring job: live scores match the backtest's metrics and battery settlement, stored once."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from gb_price_sandbox.backtest.evaluate import leaderboard
from gb_price_sandbox.config import Settings
from gb_price_sandbox.db.store import (
    pending_scores,
    read_dispatch,
    read_predictions,
    read_realised_prices,
    read_scores,
    write_realised_prices,
)
from gb_price_sandbox.jobs import forecast as forecast_job
from gb_price_sandbox.jobs import score as job
from gb_price_sandbox.jobs.retrain import retrain
from gb_price_sandbox.models import QUANTILE_COLUMNS
from gb_price_sandbox.optimise.battery import BatterySpec, optimise_dispatch, settle
from gb_price_sandbox.timing import day_periods
from tests.test_backtest import synthetic_dataset
from tests.test_forecast_job import DAY, FAST, _forecast

#: The morning after DAY: the daily job's run time.
NEXT_MORNING = pd.Timestamp("2024-03-21 10:15", tz="Europe/London")


# --- pure functions --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        ("2024-03-21 10:15", DAY),  # the daily run: yesterday
        ("2024-03-21 01:00", DAY),  # the last period of DAY is published by now
        ("2024-03-21 00:59", DAY - dt.timedelta(days=1)),  # not quite
        ("2024-03-31 10:15", dt.date(2024, 3, 30)),  # clock change day (23 hours)
    ],
)
def test_scoreable_through(now, expected):
    assert job.scoreable_through(pd.Timestamp(now, tz="Europe/London")) == expected


def test_consecutive_runs():
    d = dt.date(2024, 3, 1)
    days = [d, d + dt.timedelta(days=1), d + dt.timedelta(days=2), d + dt.timedelta(days=9)]
    assert job._consecutive_runs(days) == [
        (d, d + dt.timedelta(days=2)),
        (d + dt.timedelta(days=9), d + dt.timedelta(days=9)),
    ]
    assert job._consecutive_runs([]) == []


def test_forecast_score_skips_unpriced_periods():
    index = pd.date_range("2024-03-20", periods=4, freq="30min", tz="UTC")
    forecast = pd.DataFrame({"q10": [0.0] * 4, "q50": [10.0] * 4, "q90": [20.0] * 4}, index=index)
    realised = pd.Series([12.0, 30.0, np.nan, 8.0], index=index)
    s = job.forecast_score(forecast, realised)
    assert s["periods"] == 3
    assert s["mae"] == pytest.approx((2 + 20 + 2) / 3)
    assert s["coverage"] == pytest.approx(2 / 3)  # 30 is outside [0, 20]
    with pytest.raises(ValueError, match="no period"):
        job.forecast_score(forecast, realised * np.nan)


def test_dispatch_score_by_hand():
    """Charge 1 MW for one half-hour at £10, discharge at £50: £20 earned of £22.86 possible."""
    battery = BatterySpec(power_mw=1.0, energy_mwh=1.0, round_trip_efficiency=0.81, soc_initial=0)
    index = pd.date_range("2024-03-20", periods=2, freq="30min", tz="UTC")
    plan = pd.DataFrame({"charge_mw": [1.0, 0.0], "discharge_mw": [0.0, 0.9]}, index=index)
    realised = pd.Series([10.0, 50.0], index=index)
    out = job.dispatch_score(plan, realised, battery, perfect_revenue=25.0)
    assert out["realised_revenue"] == pytest.approx(-10 * 0.5 + 50 * 0.9 * 0.5)  # 17.5
    assert out["capture_rate"] == pytest.approx(17.5 / 25.0)
    assert out["cycles"] == pytest.approx(0.45)

    unsettled = job.dispatch_score(plan, realised.where(realised > 20), battery, None)
    assert unsettled["realised_revenue"] is None and unsettled["capture_rate"] is None
    assert unsettled["cycles"] == pytest.approx(0.45)

    flat = job.dispatch_score(plan, realised, battery, perfect_revenue=0.0)
    assert flat["capture_rate"] is None


# --- the job, against a database -------------------------------------------------------------


@pytest.fixture(scope="module")
def data():
    return synthetic_dataset()


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path)


@pytest.fixture
def trained(engine, settings, data):
    retrain(DAY, settings, engine, models=FAST, data=data)


class FakeElexon:
    """Serves the synthetic data's prices like ``fetch_market_index_price``, and records calls."""

    def __init__(self, frame, drop=()):
        self.prices = frame[["price", "volume_mwh"]].rename(columns={"volume_mwh": "volume"})
        self.prices.loc[list(drop), "price"] = np.nan
        self.calls = []

    def __call__(self, start, end):
        self.calls.append((start, end))
        return self.prices[(self.prices.index >= start) & (self.prices.index < end)]


@pytest.fixture
def forecast_and_plans(engine, settings, data, trained):
    _forecast(engine, settings, data)
    forecast_job.plan_dispatch(DAY, engine)


def _score(engine, settings, fetch, now=NEXT_MORNING, **kwargs):
    outcomes = job.score(settings, engine, now=now, fetch=fetch, **kwargs)
    return {o.model_name: o for o in outcomes}


def test_scores_match_the_backtest(engine, settings, data, forecast_and_plans):
    out = _score(engine, settings, FakeElexon(data))
    assert set(out) == set(FAST)
    assert {o.status for o in out.values()} == {"done"}

    actual = data.loc[day_periods(DAY), "price"]
    battery = forecast_job.LIVE_BATTERY
    perfect = optimise_dispatch(actual, battery)["revenue"].sum()
    with engine.connect() as conn:
        scores = read_scores(conn).set_index("model_name")
        forecasts = read_predictions(conn, DAY)
        plans = read_dispatch(conn, DAY)
        np.testing.assert_allclose(read_realised_prices(conn, DAY), actual)

    for name in FAST:
        f = forecasts[forecasts["model_name"] == name].set_index("period_start")
        expected = leaderboard({name: f[list(QUANTILE_COLUMNS)].assign(y=actual)}).loc[name]
        row = scores.loc[name]
        assert row["periods"] == 48
        assert row["mae"] == pytest.approx(expected["MAE"])
        assert row["crps"] == pytest.approx(expected["CRPS"])
        assert row["coverage"] == pytest.approx(expected["Coverage 80%"])

        plan = plans[plans["model_name"] == name].set_index("period_start")
        revenue = settle(plan, actual).sum()
        assert row["realised_revenue"] == pytest.approx(revenue)
        assert row["perfect_revenue"] == pytest.approx(perfect)
        assert row["capture_rate"] == pytest.approx(revenue / perfect)
        assert row["capture_rate"] <= 1 + 1e-9  # nothing beats perfect foresight
        assert row["expected_revenue"] == pytest.approx(plan["expected_revenue"].iloc[0])


def test_rerun_is_a_no_op(engine, settings, data, forecast_and_plans):
    _score(engine, settings, FakeElexon(data))
    fetch = FakeElexon(data)
    assert _score(engine, settings, fetch) == {}
    assert fetch.calls == []  # nothing to score, so nothing fetched
    with engine.connect() as conn:
        assert len(read_scores(conn)) == len(FAST)


def test_not_scored_before_the_day_is_published(engine, settings, data, forecast_and_plans):
    fetch = FakeElexon(data)
    late_evening = pd.Timestamp("2024-03-20 23:30", tz="Europe/London")
    assert _score(engine, settings, fetch, now=late_evening) == {}
    assert fetch.calls == []


def test_missing_prices_wait_then_score_without_revenue(engine, settings, data, forecast_and_plans):
    gap = day_periods(DAY)[30]
    fetch = FakeElexon(data, drop=[gap])
    out = _score(engine, settings, fetch)
    assert {o.status for o in out.values()} == {"waiting"}
    with engine.connect() as conn:
        assert read_scores(conn).empty

    out = _score(engine, settings, fetch, now=NEXT_MORNING + pd.Timedelta(days=2))
    assert {o.status for o in out.values()} == {"done"}
    with engine.connect() as conn:
        scores = read_scores(conn)
    assert (scores["periods"] == 47).all()
    assert scores["realised_revenue"].isna().all()
    assert scores["capture_rate"].isna().all()
    assert scores["cycles"].notna().all()


def test_late_price_arrives_within_the_grace_period(engine, settings, data, forecast_and_plans):
    gap = day_periods(DAY)[30]
    _score(engine, settings, FakeElexon(data, drop=[gap]))
    out = _score(engine, settings, FakeElexon(data), now=NEXT_MORNING + pd.Timedelta(hours=6))
    assert {o.status for o in out.values()} == {"done"}
    with engine.connect() as conn:
        scores = read_scores(conn)
        assert read_realised_prices(conn, DAY).notna().all()
    assert (scores["periods"] == 48).all()
    assert scores["capture_rate"].notna().all()


def test_fetch_failure_fails_every_model(engine, settings, data, forecast_and_plans):
    def broken(start, end):
        raise ConnectionError("Elexon is down")

    out = _score(engine, settings, broken)
    assert {o.status for o in out.values()} == {"failed"}
    assert "Elexon is down" in out["LEAR"].reason


def test_plan_made_after_scoring_is_scored_later(engine, settings, data, trained):
    _forecast(engine, settings, data)
    _score(engine, settings, FakeElexon(data))
    with engine.connect() as conn:
        assert read_scores(conn)["realised_revenue"].isna().all()  # no plans yet

    forecast_job.plan_dispatch(DAY, engine)
    with engine.connect() as conn:
        pending = pending_scores(conn, DAY)
    assert pending["run_scored"].all() and pending["plan_id"].notna().all()
    out = _score(engine, settings, FakeElexon(data))
    assert {o.status for o in out.values()} == {"done"}
    assert "MAE" not in out["LEAR"].reason  # only the plan was scored this time
    with engine.connect() as conn:
        assert read_scores(conn)["capture_rate"].notna().all()


def test_realised_prices_upsert_only_changes(engine, data):
    prices = FakeElexon(data)(day_periods(DAY)[0], day_periods(DAY)[-1])
    with engine.begin() as conn:
        assert write_realised_prices(conn, prices) == len(prices)
        assert write_realised_prices(conn, prices) == 0
        revised = prices.copy()
        revised.iloc[0, 0] += 1.0
        assert write_realised_prices(conn, revised) == 1
        assert read_realised_prices(conn, DAY).iloc[0] == pytest.approx(revised.iloc[0, 0])


# --- the daily job runs scoring --------------------------------------------------------------


@pytest.mark.parametrize("too_early", [False, True])
def test_daily_job_scores_even_when_too_early_to_forecast(monkeypatch, too_early):
    from gb_price_sandbox.jobs import daily

    calls = []

    def fake_forecast(*args, **kwargs):
        calls.append("forecast")
        if too_early:
            raise forecast_job.TooEarlyError("too early")
        return []

    monkeypatch.setattr(daily, "engine_from_settings", lambda s: None)
    monkeypatch.setattr(daily.migrate, "upgrade", lambda url: None)
    monkeypatch.setattr(daily, "retrain", lambda *a, **k: [])
    monkeypatch.setattr(daily, "forecast", fake_forecast)
    monkeypatch.setattr(daily, "plan_dispatch", lambda *a, **k: calls.append("plan") or [])
    monkeypatch.setattr(daily, "score", lambda *a, **k: calls.append("score") or [])
    monkeypatch.setattr(daily, "get_settings", lambda: type("S", (), {"database_url": "x"})())

    assert daily.main(["--day", "2024-03-21"]) == (1 if too_early else 0)
    assert calls == ["forecast", "plan", "score"]


# --- the app's track record reads the scores -------------------------------------------------


def test_app_track_record(engine, settings, data, forecast_and_plans, monkeypatch):
    from gb_price_sandbox import app_data

    _score(engine, settings, FakeElexon(data))
    monkeypatch.setattr(app_data, "live_engine", lambda: engine)

    # These forecasts for 2024 were stored today, so they count as backfilled, not live.
    live_only = app_data.track_record()
    assert live_only.days == [] and live_only.backfilled_days == 1
    assert live_only.latest.delivery_day == DAY

    record = app_data.track_record(include_backfill=True)
    assert record.days == [DAY]
    assert set(record.leaderboard.index) == set(FAST)
    with engine.connect() as conn:
        stored = read_scores(conn).set_index("model_name")
    for name in FAST:
        assert record.capture.loc[name, "Capture rate"] == pytest.approx(
            stored.loc[name, "capture_rate"]
        )
        assert record.leaderboard.loc[name, "MAE"] == pytest.approx(stored.loc[name, "mae"])
    assert record.cumulative.loc[DAY, "Perfect foresight"] == pytest.approx(
        stored["perfect_revenue"].iloc[0]
    )
    assert len(record.daily_table()) == len(FAST)


def test_app_price_record(engine, settings, data, forecast_and_plans, monkeypatch):
    from gb_price_sandbox import app_data

    _score(engine, settings, FakeElexon(data))
    monkeypatch.setattr(app_data, "live_engine", lambda: engine)
    prices = app_data.price_record((DAY,))
    actual = data.loc[day_periods(DAY), "price"]
    np.testing.assert_allclose(prices.realised, actual)
    assert prices.peak == actual.idxmax()
    assert set(prices.models) == set(FAST)
    forecasts, realised = prices.day(DAY)
    assert len(forecasts) == 48 * len(FAST) and len(realised) == 48
    at_peak = prices.forecast_at(prices.peak, "LEAR")
    assert at_peak["q10"] <= at_peak["q50"] <= at_peak["q90"]
    daily = prices.daily().set_index("source")
    assert daily.loc["Actual", "high"] == pytest.approx(actual.max())
    assert app_data.price_record(()).peak is None
