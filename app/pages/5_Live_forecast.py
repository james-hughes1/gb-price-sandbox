import streamlit as st

from gb_price_sandbox import app_data
from gb_price_sandbox.db.store import DatabaseNotConfiguredError
from gb_price_sandbox.viz import live as lv

st.set_page_config(page_title="Live forecast", layout="wide")
dark = st.context.theme.type == "dark"
colors = app_data.model_colors(dark)

st.title("Live forecast")
st.markdown(
    "Every morning a scheduled job forecasts **tomorrow's** half-hourly prices with each live "
    "model, as of 10:00 the day before, and plans a battery against each forecast. Nothing here "
    "is a backtest: each forecast was stored before the prices it predicts were known, and can't "
    "be changed afterwards."
)


@st.cache_data(ttl="10m", show_spinner=False)
def _days():
    return app_data.live_days()


@st.cache_data(ttl="10m", show_spinner="Loading the forecast…")
def _day(day):
    return app_data.live_day(day)


try:
    days = _days()
except DatabaseNotConfiguredError:
    st.info("Live forecasts need a database. Set `GBPS_DATABASE_URL` to show them.")
    st.stop()
if not days:
    st.info(
        "No live forecasts yet. Run `uv run python -m gb_price_sandbox.jobs.daily` to make the "
        "first one."
    )
    st.stop()

day = st.select_slider(
    "Delivery day",
    options=days,
    value=app_data.default_live_day(days),
    format_func=lambda d: f"{d:%a %d %b %Y}",
)
view = _day(day)
plan_model = st.radio("Battery plan from", view.models, horizontal=True)
st.caption(
    f"Issued {view.issued_at.tz_convert('Europe/London'):%H:%M on %a %d %b} (London) · "
    "1 MW / 2 MWh battery, 88% round trip, at most one cycle a day"
)

summary = view.summary()
c = st.columns(3)
row = summary.loc[plan_model]
c[0].metric(
    f"{plan_model}: cheapest half-hour",
    f"£{row['Median low (£/MWh)']:,.0f}/MWh",
)
c[1].metric(
    f"{plan_model}: dearest half-hour",
    f"£{row['Median high (£/MWh)']:,.0f}/MWh",
)
c[2].metric(
    "Plan expects to earn",
    "n/a" if row["Plan expects (£)"] is None else f"£{row['Plan expects (£)']:,.0f}",
    help="If the forecast median turns out exactly right. The real revenue is known once the "
    "day's prices are published.",
)

st.plotly_chart(
    lv.fig_live_day(
        view.forecasts, view.plan(plan_model), plan_model, colors, dark, app_data.model_dashes()
    ),
    width="stretch",
    theme=None,
)
st.dataframe(
    summary.style.format(
        {
            "Median low (£/MWh)": "£{:,.0f}",
            "Median high (£/MWh)": "£{:,.0f}",
            "Plan expects (£)": "£{:,.0f}",
            "Discharged (MWh)": "{:,.2f}",
        },
        na_rep="n/a",
    ),
    width="stretch",
)

st.divider()
st.subheader("How the live pipeline works")
st.markdown(
    """
**Why 10:00 the day before?** Most GB electricity for a given day is traded ahead of time, with
the day-ahead auctions on the morning before delivery the main venue for fixing a battery's
schedule. A forecast is only useful if it exists before that point, so every input here is
restricted to what was published by 10:00 on D-1: NESO's latest demand and wind forecasts, and
prices up to 09:00. The cutoff is a modelling assumption rather than a specific auction's gate
closure.

**What runs each morning.** One scheduled job, in three idempotent steps:

1. **Retrain** each model whose newest version is as old as its refit cadence, using exactly
   the training code the backtest used, and record it in the model registry.
2. **Forecast** tomorrow with each model's registered version. The inputs are built with the
   same functions as the backtest's, and a test checks the two match exactly for past days.
3. **Plan** the battery against each forecast's median: the same optimiser as the Battery
   page, solved for one day.

Forecasts and plans go into a Postgres database. The first forecast for a day is final:
re-running the job fills gaps but never overwrites, so the track record can't be improved
after the fact.

**Reading the chart.** Shaded bands are each model's 10-90% range: on a well-calibrated day,
the real price should land outside the band in about one half-hour in five. The bottom panel
is the plan: bars above zero are discharging (selling), below zero charging (buying). The plan
buys in the forecast's cheap periods and sells in its dear ones, so a forecast that misplaces
the evening peak by an hour moves the plan with it.

*Illustrative only:* the plan assumes it can trade at the Market Index Price in every half-hour
and ignores balancing, ancillary services and degradation beyond the cycle cap, as on the
Battery page. It is not trading advice.
"""
)
