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
