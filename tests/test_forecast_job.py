"""Forecast and dispatch jobs: live forecasts match the backtest, storage is idempotent."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from gb_price_sandbox import app_data
from gb_price_sandbox.backtest import fit_for_issue, predict_for_issue, walk_forward
from gb_price_sandbox.config import Settings
from gb_price_sandbox.db.store import read_dispatch, read_predictions
from gb_price_sandbox.features.dataset import london_midnight
from gb_price_sandbox.features.issue import ISSUE_LOOKBACK_DAYS, issue_features
from gb_price_sandbox.jobs import forecast as job
from gb_price_sandbox.jobs.retrain import retrain
from gb_price_sandbox.models import MODELS, QUANTILE_COLUMNS
from gb_price_sandbox.optimise.battery import optimise_dispatch
from tests.test_backtest import synthetic_dataset

DAY = dt.date(2024, 3, 20)
FAST = ("Seasonal naive", "LEAR")
RAW_COLUMNS = ["price", "volume_mwh", "demand_mw", "wind_mw", "residual_demand_mw"]


@pytest.fixture(scope="module")
def data():
    return synthetic_dataset()


def issue_frame(data, day=DAY):
    """What build_issue_frame would return on the morning of D-1, from the synthetic data."""
    start = london_midnight(day - dt.timedelta(days=ISSUE_LOOKBACK_DAYS))
    end = london_midnight(day + dt.timedelta(days=1))
    raw = data.loc[(data.index >= start) & (data.index < end), RAW_COLUMNS]
    return issue_features(raw, day)


def backtest_forecast(data, name, day=DAY):
    return walk_forward(data, MODELS[name], day, day + dt.timedelta(days=1))[list(QUANTILE_COLUMNS)]


# --- live prediction matches the backtest (no database) --------------------------------------


@pytest.mark.parametrize("name", ["LEAR", "MSTL + AR"])  # a plain model and a history model
def test_live_prediction_matches_backtest(data, name):
    model = fit_for_issue(data, MODELS[name], DAY)
    live = predict_for_issue(model, issue_frame(data), DAY)
    pd.testing.assert_frame_equal(live, backtest_forecast(data, name), check_freq=False)


# --- the jobs, against a database ------------------------------------------------------------


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path)


@pytest.fixture
def trained(engine, settings, data):
    retrain(DAY, settings, engine, models=FAST, data=data)


def _forecast(engine, settings, data, frame=None, models=FAST):
    frame = issue_frame(data) if frame is None else frame
    return {
        o.model_name: o for o in job.forecast(DAY, settings, engine, models=models, frame=frame)
    }


def test_stored_forecast_equals_the_backtest(engine, settings, data, trained):
    out = _forecast(engine, settings, data)
    assert {o.status for o in out.values()} == {"done"}
    with engine.connect() as conn:
        stored = read_predictions(conn, DAY)
    for name in FAST:
        got = stored[stored["model_name"] == name].set_index("period_start")[list(QUANTILE_COLUMNS)]
        expected = backtest_forecast(data, name)
        np.testing.assert_allclose(got.to_numpy(), expected.to_numpy())
        assert got.index.equals(expected.index)


def test_rerun_is_a_no_op(engine, settings, data, trained):
    _forecast(engine, settings, data)
    out = _forecast(engine, settings, data)
    assert {o.status for o in out.values()} == {"already_done"}


def test_untrained_model_fails_alone(engine, settings, data, trained):
    out = _forecast(engine, settings, data, models=("LEAR", "LightGBM"))
    assert out["LEAR"].status == "done"
    assert out["LightGBM"].status == "failed"
    assert "ModelNotTrainedError" in out["LightGBM"].reason


def test_incomplete_forecast_is_not_stored_so_a_rerun_can_fix_it(engine, settings, data, trained):
    late = issue_frame(data)
    late.loc[late["delivery_day"] == DAY, "price_lag_7d"] = np.nan  # seasonal naive's input
    out = _forecast(engine, settings, data, frame=late, models=("Seasonal naive",))
    assert out["Seasonal naive"].status == "failed"
    assert "IncompleteForecastError" in out["Seasonal naive"].reason
    with engine.connect() as conn:
        assert read_predictions(conn, DAY).empty
    out = _forecast(engine, settings, data, models=("Seasonal naive",))
    assert out["Seasonal naive"].status == "done"


def test_refuses_to_forecast_before_the_issue_time(engine, settings, data, trained):
    early = pd.Timestamp("2024-03-19 09:59", tz="Europe/London")
    with pytest.raises(job.TooEarlyError):
        job.forecast(DAY, settings, engine, models=FAST, frame=issue_frame(data), now=early)
    with engine.connect() as conn:
        assert read_predictions(conn, DAY).empty
    on_time = pd.Timestamp("2024-03-19 10:00", tz="Europe/London")
    out = job.forecast(DAY, settings, engine, models=FAST, frame=issue_frame(data), now=on_time)
    assert {o.status for o in out} == {"done"}


def test_frame_is_only_built_when_needed(engine, settings, data, trained, monkeypatch):
    calls = []

    def fake_build(day, settings, hour):
        calls.append(day)
        return issue_frame(data, day)

    monkeypatch.setattr(job, "build_issue_frame", fake_build)
    job.forecast(DAY, settings, engine, models=FAST)
    job.forecast(DAY, settings, engine, models=FAST)
    assert calls == [DAY]


def test_dispatch_plans_follow_the_stored_forecasts(engine, settings, data, trained):
    _forecast(engine, settings, data)
    out = {o.model_name: o for o in job.plan_dispatch(DAY, engine)}
    assert {o.status for o in out.values()} == {"done"}
    assert {o.status for o in job.plan_dispatch(DAY, engine)} == {"already_done"}

    with engine.connect() as conn:
        plans = read_dispatch(conn, DAY)
        stored = read_predictions(conn, DAY)
    lear = plans[plans["model_name"] == "LEAR"].set_index("period_start")
    prices = stored[stored["model_name"] == "LEAR"].set_index("period_start")["q50"]
    expected = optimise_dispatch(prices, job.LIVE_BATTERY)
    assert len(lear) == 48
    np.testing.assert_allclose(lear["planned_price"], prices)
    np.testing.assert_allclose(lear["soc_mwh"], expected["soc_mwh"].clip(lower=0), atol=1e-6)
    assert lear["expected_revenue"].iloc[0] == pytest.approx(expected["revenue"].sum())
    assert lear["battery"].iloc[0]["energy_mwh"] == 2.0


def test_app_reads_the_live_day(engine, settings, data, trained, monkeypatch):
    _forecast(engine, settings, data)
    job.plan_dispatch(DAY, engine)
    monkeypatch.setattr(app_data, "live_engine", lambda: engine)

    assert app_data.live_days() == [DAY]
    view = app_data.live_day(DAY)
    assert set(view.models) == set(FAST)
    summary = view.summary()
    assert summary.loc["LEAR", "Plan expects (£)"] > 0
    assert view.plan("LightGBM") is None
    assert view.issued_at == pd.Timestamp("2024-03-19 10:00", tz="UTC")


def test_default_live_day_prefers_tomorrow(monkeypatch):
    monkeypatch.setattr(app_data, "today_london", lambda: dt.date(2024, 3, 19))
    assert app_data.default_live_day([dt.date(2024, 3, 18), DAY]) == DAY
    assert app_data.default_live_day([dt.date(2024, 3, 18)]) == dt.date(2024, 3, 18)
