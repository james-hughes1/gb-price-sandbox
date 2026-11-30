"""Issue-path parity on real data: live features for a past day vs the backtest dataset.

Hits the APIs for anything not cached (the current month is never cached), so it is deselected
by default. Run with ``uv run pytest -m network tests/test_issue_network.py``.
"""

import datetime as dt

import pandas as pd
import pytest

from gb_price_sandbox import app_data
from gb_price_sandbox.config import get_settings
from gb_price_sandbox.data.calendar import bank_holiday_dates, load_bank_holidays
from gb_price_sandbox.data.pv_live import load_solar_outturn
from gb_price_sandbox.features.dataset import STUDY_START, london_midnight
from gb_price_sandbox.features.explore import add_exploration_features
from gb_price_sandbox.features.issue import MODEL_INPUT_COLUMNS, build_issue_frame, issue_rows

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def backtest_frame():
    """The backtest's dataset plus the optional feature groups, built as the Sandbox does."""
    settings = get_settings()
    data = app_data.load_study_data()
    start, end = london_midnight(STUDY_START), london_midnight(app_data.data_end())
    solar = load_solar_outturn(start, end, settings)
    holidays = bank_holiday_dates(load_bank_holidays(settings, until=app_data.data_end()))
    return add_exploration_features(data, solar=solar, holidays=holidays)


@pytest.mark.parametrize(
    "days_ago",
    [3, 45],  # 3: current month, fetched fresh (the live code path); 45: from the cache
)
def test_live_features_match_backtest_on_real_data(backtest_frame, days_ago):
    day = app_data.today_london() - dt.timedelta(days=days_ago)
    expected = issue_rows(backtest_frame, day)[list(MODEL_INPUT_COLUMNS)]
    got = issue_rows(build_issue_frame(day, get_settings()), day)[list(MODEL_INPUT_COLUMNS)]
    assert len(got) in (46, 48, 50)
    # Parquet round trips change the timestamp unit (s vs ms); the instants are what matter.
    got.index, expected.index = got.index.as_unit("ns"), expected.index.as_unit("ns")
    pd.testing.assert_frame_equal(
        got, expected, check_exact=False, rtol=1e-9, atol=1e-6, check_freq=False
    )
