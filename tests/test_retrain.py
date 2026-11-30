"""Retrain job: artifacts, training parity with the backtest, and when models refit."""

import datetime as dt
import json

import pandas as pd
import pytest
import sqlalchemy as sa

from gb_price_sandbox.artifacts import (
    ArtifactIntegrityError,
    current_git_sha,
    load_artifact,
    load_model_version,
    save_artifact,
)
from gb_price_sandbox.backtest import fit_for_issue, walk_forward
from gb_price_sandbox.backtest.walk_forward import _predict_with_history
from gb_price_sandbox.config import Settings
from gb_price_sandbox.db.store import ModelVersion, latest_model_version
from gb_price_sandbox.features.dataset import FEATURE_COLUMNS
from gb_price_sandbox.jobs import retrain as job
from gb_price_sandbox.models import MODEL_SPECS_BY_NAME, MODELS, QUANTILE_COLUMNS
from tests.test_backtest import synthetic_dataset

DAY = dt.date(2024, 3, 20)
FAST = ("Seasonal naive", "LEAR")


@pytest.fixture(scope="module")
def data():
    return synthetic_dataset()


def _rows(data, day):
    return data[data["delivery_day"] == day]


# --- training parity -------------------------------------------------------------------------


def test_fit_for_issue_matches_the_backtest_refit(data):
    # The backtest's first refit for DAY and the live job's fit must forecast identically.
    backtest = walk_forward(data, MODELS["LEAR"], DAY, DAY + dt.timedelta(days=1))
    model = fit_for_issue(data, MODELS["LEAR"], DAY)
    live = model.predict_quantiles(_rows(data, DAY)[list(FEATURE_COLUMNS)])
    pd.testing.assert_frame_equal(live, backtest[list(QUANTILE_COLUMNS)], check_freq=False)


# --- artifacts -------------------------------------------------------------------------------


def _save(model, tmp_path, name="LEAR"):
    return save_artifact(
        model,
        Settings(data_dir=tmp_path),
        model_name=name,
        trained_through=DAY - dt.timedelta(days=2),
        fingerprint="abc123",
        metadata={"train_rows": 10},
    )


def test_artifact_round_trip_and_metadata(data, tmp_path):
    model = fit_for_issue(data, MODELS["LEAR"], DAY)
    saved = _save(model, tmp_path)
    assert saved.uri == "models/lear/2024-03-18/abc123/model.joblib"
    loaded = load_artifact(saved.uri, Settings(data_dir=tmp_path), sha256=saved.sha256)
    X = _rows(data, DAY)[list(FEATURE_COLUMNS)]
    pd.testing.assert_frame_equal(loaded.predict_quantiles(X), model.predict_quantiles(X))
    meta = json.loads((tmp_path / saved.uri).with_name("metadata.json").read_text())
    assert meta["sha256"] == saved.sha256 and meta["train_rows"] == 10
    assert not list(tmp_path.rglob("*.tmp"))


def test_tampered_artifact_is_refused(data, tmp_path):
    saved = _save(fit_for_issue(data, MODELS["LEAR"], DAY), tmp_path)
    with (tmp_path / saved.uri).open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ArtifactIntegrityError):
        load_artifact(saved.uri, Settings(data_dir=tmp_path), sha256=saved.sha256)


@pytest.fixture(scope="module")
def long_data():
    # Long enough for QRA's 90-day minimum plus its calibration window (as in test_models).
    return synthetic_dataset(dt.date(2023, 10, 1), dt.date(2024, 3, 8))


def _forecast(model, data, day):
    if getattr(model, "uses_history", False):
        return _predict_with_history(model, data, [day], list(FEATURE_COLUMNS), 10)
    return model.predict_quantiles(_rows(data, day)[list(FEATURE_COLUMNS)])


@pytest.mark.parametrize("name", list(MODELS))
def test_every_model_survives_save_and_load(long_data, tmp_path, name):
    day = dt.date(2024, 3, 1)
    spec = MODEL_SPECS_BY_NAME[name]
    model = fit_for_issue(long_data, MODELS[name], day, max_train_days=spec.max_train_days)
    saved = _save(model, tmp_path, name)
    loaded = load_artifact(saved.uri, Settings(data_dir=tmp_path), sha256=saved.sha256)
    # The loaded model forecasts exactly like the one that was saved.
    pd.testing.assert_frame_equal(
        _forecast(loaded, long_data, day), _forecast(model, long_data, day)
    )


def test_git_sha_prefers_the_environment(monkeypatch):
    monkeypatch.setenv("GBPS_GIT_SHA", "abc1234")
    assert current_git_sha() == "abc1234"


# --- when to refit (no database) -------------------------------------------------------------


def _version(trained_through):
    return ModelVersion(1, "LEAR", "fp", trained_through, "uri", None, {}, None)


@pytest.mark.parametrize(
    "latest,expected",
    [
        (None, "no version built from the current code"),
        (dt.date(2024, 3, 12), None),  # 6 days old
        (dt.date(2024, 3, 11), "newest version is 7 days old (refits every 7)"),
    ],
)
def test_retrain_reason(latest, expected):
    latest = None if latest is None else _version(latest)
    assert job.retrain_reason(latest, dt.date(2024, 3, 18), 7) == expected


def test_next_delivery_day_uses_london_time():
    # 23:30 UTC on 1 June is 00:30 BST on 2 June, so tomorrow is 3 June.
    assert job.next_delivery_day(pd.Timestamp("2024-06-01 23:30", tz="UTC")) == dt.date(2024, 6, 3)


def test_unknown_model_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown models"):
        job.retrain(DAY, Settings(data_dir=tmp_path), engine=None, models=["Nope"])


# --- the job, against a database -------------------------------------------------------------


def _run(engine, tmp_path, data, day=DAY, **kwargs):
    outcomes = job.retrain(
        day, Settings(data_dir=tmp_path), engine, models=FAST, data=data, **kwargs
    )
    return {o.model_name: o for o in outcomes}


def _count(engine):
    with engine.connect() as conn:
        return conn.execute(sa.text("SELECT count(*) FROM model_versions")).scalar()


def test_first_run_trains_saves_and_registers(engine, tmp_path, data):
    out = _run(engine, tmp_path, data)
    assert {o.status for o in out.values()} == {"trained"}
    with engine.connect() as conn:
        version = latest_model_version(conn, "LEAR")
    assert version.trained_through == DAY - dt.timedelta(days=2)
    assert version.config["features"] == list(FEATURE_COLUMNS)
    assert version.config["train_rows"] > 0
    model = load_model_version(version, Settings(data_dir=tmp_path))
    expected = fit_for_issue(data, MODELS["LEAR"], DAY)
    X = _rows(data, DAY)[list(FEATURE_COLUMNS)]
    pd.testing.assert_frame_equal(model.predict_quantiles(X), expected.predict_quantiles(X))


def test_reruns_only_refit_when_due(engine, tmp_path, data):
    _run(engine, tmp_path, data)
    assert {o.status for o in _run(engine, tmp_path, data).values()} == {"up_to_date"}
    later = _run(engine, tmp_path, data, day=DAY + dt.timedelta(days=3))
    assert {o.status for o in later.values()} == {"up_to_date"}
    week = _run(engine, tmp_path, data, day=DAY + dt.timedelta(days=7))
    assert {o.status for o in week.values()} == {"trained"}
    assert _count(engine) == 4


def test_force_refits_but_never_duplicates(engine, tmp_path, data):
    _run(engine, tmp_path, data)
    assert {o.status for o in _run(engine, tmp_path, data, force=True).values()} == {"up_to_date"}
    next_day = _run(engine, tmp_path, data, day=DAY + dt.timedelta(days=1), force=True)
    assert {o.reason for o in next_day.values()} == {"forced"}
    assert _count(engine) == 4


def test_code_change_triggers_a_refit(engine, tmp_path, data, monkeypatch):
    _run(engine, tmp_path, data)
    monkeypatch.setattr(job, "model_fingerprint", lambda factory: "changed")
    out = _run(engine, tmp_path, data, day=DAY + dt.timedelta(days=1))
    assert out["LEAR"].reason == "no version built from the current code"


def test_one_failure_does_not_stop_the_others(engine, tmp_path, data, monkeypatch):
    real = job.fit_for_issue

    def flaky(data, make_model, *args, **kwargs):
        if make_model is MODELS["LEAR"]:
            raise RuntimeError("boom")
        return real(data, make_model, *args, **kwargs)

    monkeypatch.setattr(job, "fit_for_issue", flaky)
    out = _run(engine, tmp_path, data)
    assert out["LEAR"].status == "failed" and "boom" in out["LEAR"].reason
    assert out["Seasonal naive"].status == "trained"
    assert _count(engine) == 1


def test_data_is_only_built_when_something_is_due(engine, tmp_path, data, monkeypatch):
    calls = []
    monkeypatch.setattr(job, "build_dataset", lambda *a, **k: calls.append(a) or data)
    _run(engine, tmp_path, None)
    _run(engine, tmp_path, None)
    assert len(calls) == 1
