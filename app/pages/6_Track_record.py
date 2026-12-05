import streamlit as st

from gb_price_sandbox import app_data
from gb_price_sandbox.db.store import DatabaseNotConfiguredError
from gb_price_sandbox.viz import battery as bv
from gb_price_sandbox.viz import forecast as fv
from gb_price_sandbox.viz import live as lv

st.set_page_config(page_title="Track record", layout="wide")
dark = st.context.theme.type == "dark"
colors = app_data.model_colors(dark)
dashes = app_data.model_dashes()

st.title("Track record")
st.markdown(
    "How the live forecasts have actually done. Each morning, once yesterday's prices are "
    "published, the daily job scores every model's forecast for that day and settles its "
    "battery plan at the real prices. This page adds those days up since go-live. Unlike the "
    "backtests, every forecast here was stored before the prices it's scored on existed."
)


@st.cache_data(ttl="10m", show_spinner="Loading the track record…")
def _record(include_backfill):
    return app_data.track_record(include_backfill)


@st.cache_data(ttl="10m", show_spinner="Loading prices…")
def _prices(days):
    return app_data.price_record(days)


try:
    record = _record(False)
except DatabaseNotConfiguredError:
    st.info("The track record needs a database. Set `GBPS_DATABASE_URL` to show it.")
    st.stop()

if record.backfilled_days and st.toggle(
    f"Include {record.backfilled_days} backfilled day(s)",
    help="Forecasts made after their delivery day had begun, e.g. by re-running the job for a "
    "past day. Their inputs are still as of 10:00 the day before, but they weren't made live, "
    "so they're left out by default.",
):
    record = _record(True)

latest = record.latest
if latest is not None:
    stored = latest.created_at.tz_convert("Europe/London")
    freshness = (
        f"Last forecast stored {stored:%H:%M on %a %d %b} (London), "
        f"for delivery on {latest.delivery_day:%a %d %b}."
    )
    if app_data.forecast_is_stale(latest):
        st.warning(f"{freshness} That's more than a day ago: the daily job may have failed.")
    else:
        st.caption(freshness)

if not record.days:
    st.info(
        "No scored days yet. A forecast is scored the morning after its delivery day, once the "
        "day's prices are published."
    )
    st.stop()

view = (
    st.segmented_control(
        "Show",
        ["Battery", "Accuracy", "Prices"],
        default="Battery",
        help="Battery: what each forecast's plan earned. Accuracy: how close each forecast was. "
        "Prices: the real prices against the forecasts, day by day and half-hour by half-hour.",
    )
    or "Battery"
)
champ = record.champion
capture, board = record.capture, record.leaderboard
period = f"{record.days[0]:%d %b %Y} to {record.days[-1]:%d %b %Y} · {len(record.days)} days scored"

# --- Battery ---------------------------------------------------------------------------------
if view == "Battery":
    c = st.columns(4)
    if champ in capture.index:
        row = capture.loc[champ]
        perfect = capture.loc["Perfect foresight", "Revenue (GBP)"]
        c[0].metric(
            f"{champ} capture rate",
            f"{row['Capture rate']:.0%}",
            help="Revenue earned by the plan made on this forecast, as a share of what the same "
            "battery would have earned knowing the real prices in advance. Pooled over all days.",
        )
        c[1].metric(f"{champ} earned", f"£{row['Revenue (GBP)']:,.0f}", f"of £{perfect:,.0f}")
    c[2].metric("Days scored", f"{len(record.days)}")
    if champ in board.index:
        c[3].metric(f"{champ} MAE", f"£{board.loc[champ, 'MAE']:,.1f}/MWh")
    st.caption(
        f"{period} · the live battery: 1 MW / 2 MWh, 88% round trip, at most one cycle a day"
    )

    if capture.empty:
        st.info("No day has every battery plan settled yet, so there's no capture rate to show.")
    else:
        st.subheader("Capture rate since go-live")
        st.plotly_chart(bv.fig_capture_rates(capture, colors, dark), width="stretch", theme=None)
        st.subheader("Revenue, day by day")
        st.plotly_chart(
            lv.fig_cumulative_revenue(
                record.cumulative, colors, dark, dashes, reference="Perfect foresight"
            ),
            width="stretch",
            theme=None,
        )
        st.dataframe(
            capture.style.format(
                {
                    "Revenue (GBP)": "£{:,.0f}",
                    "Cycles": "{:,.1f}",
                    "Capture rate": "{:.1%}",
                    "Days": "{:,.0f}",
                },
                na_rep="",
            ),
            width="stretch",
        )

# --- Accuracy --------------------------------------------------------------------------------
elif view == "Accuracy":
    c = st.columns(4)
    if champ in board.index:
        b = board.loc[champ]
        c[0].metric(f"{champ} MAE", f"£{b['MAE']:,.1f}/MWh", help=app_data.ACCURACY_METRICS["MAE"])
        c[1].metric(
            f"{champ} CRPS", f"£{b['CRPS']:,.1f}/MWh", help=app_data.ACCURACY_METRICS["CRPS"]
        )
        c[2].metric(
            f"{champ} band coverage",
            f"{b['Coverage 80%']:.0%}",
            help="Share of half-hours where the real price fell inside the 10-90% band. A "
            "well-calibrated forecast scores about 80%.",
        )
    c[3].metric("Days scored", f"{len(record.days)}")
    st.caption(period)

    metrics = list(app_data.ACCURACY_METRICS)
    metric = st.segmented_control("Metric", metrics, default="MAE") or "MAE"
    st.caption(app_data.ACCURACY_METRICS[metric])
    st.subheader("Accuracy since go-live")
    st.plotly_chart(fv.fig_metric_bars(board, metric, colors, dark), width="stretch", theme=None)
    st.subheader("Accuracy, day by day")
    st.plotly_chart(
        lv.fig_daily_metric(record.daily_metric(metric), metric, colors, dark, dashes),
        width="stretch",
        theme=None,
    )
    st.dataframe(
        board.style.format(
            {
                "MAE": "£{:,.1f}",
                "RMSE": "£{:,.1f}",
                "Pinball": "{:,.2f}",
                "CRPS": "{:,.1f}",
                "Coverage 80%": "{:.0%}",
                "Coverage error": "{:.0%}",
                "Days": "{:,.0f}",
            }
        ),
        width="stretch",
    )

# --- Prices ----------------------------------------------------------------------------------
else:
    prices = _prices(tuple(record.days))
    peak = prices.peak
    if peak is None:
        st.info("No real prices stored for these days yet.")
        st.stop()
    peak_local = peak.tz_convert("Europe/London")
    c = st.columns(1 + len(prices.models))
    c[0].metric(
        "Highest real price",
        f"£{prices.realised[peak]:,.0f}/MWh",
        f"{peak_local:%H:%M %a %d %b}",
        delta_color="off",
    )
    for col, name in zip(c[1:], prices.models, strict=True):
        f = prices.forecast_at(peak, name)
        if f is None:
            col.metric(f"{name} forecast for it", "n/a")
        else:
            col.metric(
                f"{name} forecast for it",
                f"£{f['q50']:,.0f}",
                f"10-90%: £{f['q10']:,.0f} to £{f['q90']:,.0f}",
                delta_color="off",
                help="The model's median forecast for that half-hour, made at 10:00 the day "
                "before, and its 10-90% band.",
            )
    st.caption(period)

    model = (
        st.segmented_control("Compare with", prices.models, default=prices.models[0])
        or prices.models[0]
    )
    st.subheader("Daily price range")
    st.caption(
        "Lines: each day's average price. Bands: from the day's cheapest to its dearest "
        "half-hour. Grey is the real price; colour is the chosen model's median forecast."
    )
    st.plotly_chart(
        lv.fig_daily_prices(prices.daily(), model, app_data.ACTUAL, colors, dark),
        width="stretch",
        theme=None,
    )
    st.subheader("One day, half-hour by half-hour")
    day = st.select_slider(
        "Delivery day",
        options=record.days,
        value=peak_local.date(),
        format_func=lambda d: f"{d:%a %d %b %Y}",
        help="Opens on the day with the highest real price.",
    )
    day_forecasts, day_realised = prices.day(day)
    st.plotly_chart(
        lv.fig_day_vs_actual(
            day_forecasts, day_realised, model, app_data.ACTUAL, colors, dark, dashes
        ),
        width="stretch",
        theme=None,
    )

if view != "Prices":
    with st.expander("Every scored day"):
        st.dataframe(
            record.daily_table().style.format(
                {
                    "MAE (£/MWh)": "£{:,.1f}",
                    "Coverage 80%": "{:.0%}",
                    "Plan expected (£)": "£{:,.0f}",
                    "Earned (£)": "£{:,.0f}",
                    "Perfect foresight (£)": "£{:,.0f}",
                    "Capture rate": "{:.0%}",
                },
                na_rep="n/a",
            ),
            width="stretch",
            hide_index=True,
        )

st.divider()
st.subheader("How the track record is kept")
st.markdown(
    """
**Why a live track record at all?** A backtest, however careful, is run by someone who already
knows how the story ends: which models worked, which features helped, which period to test on.
A live record can't be tuned after the fact. Each forecast is stored once, before delivery, and
scored later by a job that has no say in what was forecast. It is the only evidence that
convinces a sceptical trader, and the reason trading desks track "paper" strategies for months
before trusting them with money.

**How each day is scored.** The morning after delivery, the job fetches the day's Market Index
Prices from Elexon and computes, for each model:

- **Forecast accuracy**, with the backtest's own code: MAE and RMSE of the median, pinball loss,
  CRPS, and how often the real price fell inside the 10-90% band (ideally 80% of half-hours).
- **What the battery plan earned**: the plan made the day before, paid the real prices.
- **Perfect foresight**: the same battery optimised on the real prices, the most it could have
  earned. The **capture rate** is the first divided by the second.

**Reading the numbers.** Totals use only days on which every model has a score, so no model
benefits from missing a hard day. Totals are pooled rather than averaged: the capture rate is
total earned over total possible, so a volatile day with £300 at stake counts for more than a flat
day with £3, and accuracy is pooled over half-hours. The Battery optimiser and Forecast sandbox
pages are built the same way, so live and backtest numbers compare directly.
"""
)
if view == "Accuracy":
    st.markdown(
        """
**Reading the accuracy view.** MAE is the easiest to read: the typical miss of the central
forecast in £/MWh. CRPS also rewards a sensible spread, so a model with an honest 10-90% band
beats one that is just as close but overconfident. Watch the day-by-day chart for days when
every model's error jumps at once: that's usually an event no model could see from 10:00 the day
before (a plant trip, a wind forecast bust), rather than one model failing.
"""
    )
elif view == "Prices":
    st.markdown(
        """
**Reading the prices view.** The daily chart shows each day's real price range (the grey band,
cheapest to dearest half-hour) against the chosen model's forecast range. Forecasts are smoother
than reality, because a median averages over everything that might happen, so the real band is
usually wider. A spike shows as the real band's top edge leaping above the model's.

The half-hourly chart is where to judge a spike. A model "saw it coming" if its median rose in
the right hours, or at least if its 10-90% band stretched up towards the real price. A narrow
band far below the spike means the model was confident and wrong; a wide band that reached it
means the model knew prices were uncertain that evening, which is often the best a day-ahead
forecast can do. For a battery, timing matters more than height: a plan that discharges in the
right half-hour captures most of a spike even if the forecast undershot it.
"""
    )
else:
    st.markdown(
        """
**How much to trust it.** Daily revenue is noisy: one evening spike can decide a week. With a few
weeks of days, differences of a few percentage points between models are well within chance, so
read the early numbers as a sanity check that live performance resembles the backtest, not as a
ranking. A day with half-hours where nothing traded (about 1% of days) gets forecast scores but
no capture rate, since the plan can't be settled; the backtest skips such days too.
"""
    )
st.markdown(
    "*Illustrative only:* the battery trades at the Market Index Price in every half-hour and "
    "ignores balancing, ancillary services and degradation beyond the cycle cap. It is not "
    "trading advice."
)
