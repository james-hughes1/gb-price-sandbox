"""Figures for the Live forecast tab."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from gb_price_sandbox.timing import LONDON
from gb_price_sandbox.viz.theme import palette, style


def _alpha(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def fig_live_day(
    forecasts: pd.DataFrame,
    plan: pd.DataFrame | None,
    plan_model: str,
    colors: dict[str, str],
    dark: bool,
    dashes: dict[str, str] | None = None,
) -> go.Figure:
    """One delivery day: every model's forecast (top) and one model's battery plan (bottom).

    Args:
        forecasts: Long frame from :func:`~gb_price_sandbox.db.store.read_predictions`.
        plan: The plan's periods (rows of :func:`~gb_price_sandbox.db.store.read_dispatch` for
            ``plan_model``), or ``None`` if there isn't one.
        plan_model: Model whose plan is drawn; its forecast is drawn on top with its band.
        colors: Fixed colour per model.
        dark: Dark mode.
        dashes: Optional line dash per model, for models sharing a family colour.
    """
    pal = palette(dark)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        row_heights=[0.6, 0.4],
        subplot_titles=(
            "Forecast price (£/MWh): median, with 10-90% band",
            f"Battery plan on the {plan_model} forecast (MW; up = discharge)",
        ),
    )
    names = list(dict.fromkeys(forecasts["model_name"]))
    # The plan's model last, so its line and band sit on top.
    names = [n for n in names if n != plan_model] + [n for n in names if n == plan_model]
    for name in names:
        f = forecasts[forecasts["model_name"] == name]
        x = f["period_start"].dt.tz_convert(LONDON)
        color = colors.get(name, pal.muted)
        lead = name == plan_model
        has_band = (f["q90"] - f["q10"]).abs().max() > 0
        if has_band:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([x, x[::-1]]),
                    y=pd.concat([f["q90"], f["q10"][::-1]]),
                    fill="toself",
                    fillcolor=_alpha(color, 0.18 if lead else 0.07),
                    line={"width": 0, "shape": "hv"},
                    hoverinfo="skip",
                    showlegend=False,
                    legendgroup=name,
                ),
                row=1,
                col=1,
            )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=f["q50"],
                name=name,
                mode="lines",
                line={
                    "width": 2.5 if lead else 1.5,
                    "color": color,
                    "shape": "hv",
                    "dash": (dashes or {}).get(name, "solid"),
                },
                opacity=1.0 if lead else 0.75,
                legendgroup=name,
                customdata=f[["q10", "q90"]].to_numpy(),
                hovertemplate=(
                    f"{name} £%{{y:.0f}}"
                    + (" (£%{customdata[0]:.0f} to £%{customdata[1]:.0f})" if has_band else "")
                    + "<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
    if plan is not None and not plan.empty:
        x = plan["period_start"].dt.tz_convert(LONDON)
        net = plan["discharge_mw"] - plan["charge_mw"]
        discharge_color = colors.get(plan_model, pal.series[0])
        fig.add_trace(
            go.Bar(
                x=x,
                y=net,
                marker={
                    "color": [discharge_color if v >= 0 else pal.muted for v in net],
                    "line": {"width": 0},
                },
                customdata=plan[["soc_mwh"]].to_numpy(),
                name="Plan",
                showlegend=False,
                hovertemplate=(
                    "%{y:+.2f} MW, battery holds %{customdata[0]:.2f} MWh after<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )
    fig.update_layout(hovermode="x unified", bargap=0.15)
    fig = style(fig, dark, height=560)
    fig.update_layout(margin_t=72, legend_y=1.1)
    fig.update_annotations(font={"color": pal.ink_secondary, "size": 13}, x=0, xanchor="left")
    fig.update_yaxes(zeroline=True, zerolinecolor=pal.baseline, row=2, col=1)
    return fig


#: End labels are dropped if any two line ends are closer than this share of the y-range.
_LABEL_MIN_GAP = 0.06


def fig_cumulative_revenue(
    cumulative: pd.DataFrame,
    colors: dict[str, str],
    dark: bool,
    dashes: dict[str, str] | None = None,
    reference: str | None = None,
) -> go.Figure:
    """Running total of realised revenue per model, with perfect foresight as the ceiling.

    Args:
        cumulative: Indexed by delivery day, one column per model (GBP), as from
            :func:`~gb_price_sandbox.track_record.cumulative_revenue`.
        colors: Fixed colour per model (and for ``reference``).
        dark: Dark mode.
        dashes: Optional line dash per model.
        reference: Column drawn as a dotted reference line (perfect foresight).
    """
    pal = palette(dark)
    fig = go.Figure()
    few = len(cumulative) <= 14  # with only a few days, dots make each day visible
    for name in cumulative.columns:
        is_ref = name == reference
        fig.add_trace(
            go.Scatter(
                x=cumulative.index,
                y=cumulative[name],
                name=name,
                mode="lines+markers" if few else "lines",
                line={
                    "width": 2,
                    "color": colors.get(name, pal.muted),
                    "dash": "dot" if is_ref else (dashes or {}).get(name, "solid"),
                },
                marker={"size": 8, "line": {"width": 2, "color": pal.surface}},
                hovertemplate=f"{name} £%{{y:,.0f}}<extra></extra>",
            )
        )
    # End markers and labels: name and total, in text ink, unless line ends crowd together.
    if len(cumulative):
        ends = cumulative.iloc[-1].sort_values()
        span = float(cumulative.max().max() - min(0.0, cumulative.min().min())) or 1.0
        gaps = ends.diff().dropna()
        if gaps.empty or gaps.min() / span >= _LABEL_MIN_GAP:
            for name, value in ends.items():
                # Pinned to the plot's right edge (paper x), so the labels sit in the margin
                # rather than stretching the date axis past the last day.
                fig.add_annotation(
                    x=1,
                    xref="paper",
                    y=value,
                    text=f"{name}  £{value:,.0f}",
                    showarrow=False,
                    xanchor="left",
                    xshift=8,
                    font={"color": pal.ink_secondary, "size": 12},
                )
    fig.update_layout(hovermode="x unified")
    fig = style(fig, dark, height=400)
    if fig.layout.annotations:
        fig.update_layout(margin_r=190)  # room for the end labels (style() resets margins)
    fig.update_yaxes(
        title="Cumulative revenue (£)", tickprefix="£", tickformat=",.0f", rangemode="tozero"
    )
    # One tick per day at most: with only a few days Plotly would add repeated sub-day ticks.
    fig.update_xaxes(tickformat="%d %b", dtick=86_400_000 if few else None)
    return fig


def fig_daily_metric(
    wide: pd.DataFrame,
    metric: str,
    colors: dict[str, str],
    dark: bool,
    dashes: dict[str, str] | None = None,
) -> go.Figure:
    """One accuracy metric per model, day by day (lower is better).

    Args:
        wide: Indexed by delivery day, one column per model, as from
            :func:`~gb_price_sandbox.track_record.daily_metric`.
        metric: The metric's name, for the axis; ``"Coverage error"`` is a share.
        colors: Fixed colour per model.
        dark: Dark mode.
        dashes: Optional line dash per model.
    """
    pal = palette(dark)
    share = metric == "Coverage error"
    few = len(wide) <= 14
    fig = go.Figure()
    for name in wide.columns:
        fig.add_trace(
            go.Scatter(
                x=wide.index,
                y=wide[name],
                name=name,
                mode="lines+markers" if few else "lines",
                line={
                    "width": 2,
                    "color": colors.get(name, pal.muted),
                    "dash": (dashes or {}).get(name, "solid"),
                },
                marker={"size": 8, "line": {"width": 2, "color": pal.surface}},
                hovertemplate=(
                    f"{name} %{{y:.0%}}<extra></extra>"
                    if share
                    else f"{name} £%{{y:,.1f}}<extra></extra>"
                ),
            )
        )
    fig.update_layout(hovermode="x unified")
    fig = style(fig, dark, height=360)
    unit = "distance from 80%" if share else "£/MWh"
    fig.update_yaxes(title=f"{metric} ({unit}, lower is better)", rangemode="tozero")
    if share:
        fig.update_yaxes(tickformat=".0%")
    else:
        fig.update_yaxes(tickprefix="£")
    fig.update_xaxes(tickformat="%d %b", dtick=86_400_000 if few else None)
    return fig


def _band(fig: go.Figure, x, low, high, fillcolor: str, group: str) -> None:
    """A shaded band between ``low`` and ``high``, with no outline and no hover."""
    common = {"hoverinfo": "skip", "showlegend": False, "legendgroup": group}
    fig.add_trace(go.Scatter(x=x, y=high, mode="lines", line={"width": 0}, **common))
    fig.add_trace(
        go.Scatter(
            x=x,
            y=low,
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor=fillcolor,
            **common,
        )
    )


def fig_daily_prices(
    summary: pd.DataFrame, model: str, actual_name: str, colors: dict[str, str], dark: bool
) -> go.Figure:
    """Each day's real price range against one model's forecast range.

    Shaded bands run from each day's cheapest to dearest half-hour; lines are the daily
    averages. A spike shows as the real band's top edge jumping above the model's.

    Args:
        summary: Output of :func:`~gb_price_sandbox.track_record.daily_price_summary`.
        model: The model compared with the real prices.
        actual_name: The ``source`` label of the real prices.
        colors: Fixed colour per model and for ``actual_name``.
        dark: Dark mode.
    """
    pal = palette(dark)
    fig = go.Figure()
    few = summary["delivery_day"].nunique() <= 14
    for name, alpha in ((actual_name, 0.16), (model, 0.22)):
        d = summary[summary["source"] == name].sort_values("delivery_day")
        color = colors.get(name, pal.muted)
        _band(fig, d["delivery_day"], d["low"], d["high"], _alpha(color, alpha), name)
        if name == actual_name:
            label = "Real price"
            hover = "Real: avg £%{y:,.0f}, range £%{customdata[0]:,.0f} to £%{customdata[1]:,.0f}"
            custom = d[["low", "high"]].to_numpy()
        else:
            label = f"{name} forecast (median)"
            hover = (
                f"{name}: avg £%{{y:,.0f}}, range £%{{customdata[0]:,.0f}} to "
                "£%{customdata[1]:,.0f} (10-90% band reached £%{customdata[2]:,.0f})"
            )
            custom = d[["low", "high", "band_high"]].to_numpy()
        fig.add_trace(
            go.Scatter(
                x=d["delivery_day"],
                y=d["mean"],
                name=label,
                mode="lines+markers" if few else "lines",
                line={"width": 2, "color": color},
                marker={"size": 8, "line": {"width": 2, "color": pal.surface}},
                legendgroup=name,
                customdata=custom,
                hovertemplate=hover + "<extra></extra>",
            )
        )
    fig.update_layout(hovermode="x unified")
    fig = style(fig, dark, height=400)
    fig.update_yaxes(title="£/MWh", tickprefix="£")
    fig.update_xaxes(tickformat="%d %b", dtick=86_400_000 if few else None)
    return fig


def fig_day_vs_actual(
    forecasts: pd.DataFrame,
    realised: pd.Series,
    model: str,
    actual_name: str,
    colors: dict[str, str],
    dark: bool,
    dashes: dict[str, str] | None = None,
) -> go.Figure:
    """One delivery day, half-hour by half-hour: the real price against every forecast.

    ``model``'s 10-90% band is shaded; the other models are thinner lines.

    Args:
        forecasts: That day's rows of
            :func:`~gb_price_sandbox.db.store.read_predictions_between`.
        realised: That day's real prices, indexed by period start (UTC).
        model: The model whose band is drawn.
        actual_name: Colour key of the real price.
        colors: Fixed colour per model and for ``actual_name``.
        dark: Dark mode.
        dashes: Optional line dash per model.
    """
    pal = palette(dark)
    fig = go.Figure()
    names = sorted(forecasts["model_name"].unique(), key=lambda n: n == model)  # model last
    for name in names:
        f = forecasts[forecasts["model_name"] == name].sort_values("period_start")
        x = f["period_start"].dt.tz_convert(LONDON)
        color = colors.get(name, pal.muted)
        lead = name == model
        if lead and (f["q90"] - f["q10"]).abs().max() > 0:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([x, x[::-1]]),
                    y=pd.concat([f["q90"], f["q10"][::-1]]),
                    fill="toself",
                    fillcolor=_alpha(color, 0.18),
                    line={"width": 0, "shape": "hv"},
                    hoverinfo="skip",
                    showlegend=False,
                    legendgroup=name,
                )
            )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=f["q50"],
                name=name,
                mode="lines",
                line={
                    "width": 2 if lead else 1.5,
                    "color": color,
                    "shape": "hv",
                    "dash": (dashes or {}).get(name, "solid"),
                },
                opacity=1.0 if lead else 0.7,
                legendgroup=name,
                customdata=f[["q10", "q90"]].to_numpy(),
                hovertemplate=(
                    f"{name} £%{{y:,.0f}}"
                    + (" (£%{customdata[0]:,.0f} to £%{customdata[1]:,.0f})" if lead else "")
                    + "<extra></extra>"
                ),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=realised.index.tz_convert(LONDON),
            y=realised,
            name="Real price",
            mode="lines",
            line={"width": 2.5, "color": colors.get(actual_name, pal.ink), "shape": "hv"},
            hovertemplate="Real £%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(hovermode="x unified")
    fig = style(fig, dark, height=420)
    fig.update_yaxes(title="£/MWh", tickprefix="£")
    fig.update_xaxes(tickformat="%H:%M")
    return fig
