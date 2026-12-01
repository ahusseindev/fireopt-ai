"""Plotly figures built from solve() results."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

ORANGE, TEAL, RED, BLUE, GOLD, PURPLE = "#ff8c42", "#2ec4b6", "#e63946", "#4c9be8", "#ffd166", "#b388eb"
PALETTE = [BLUE, ORANGE, TEAL, GOLD, RED, PURPLE, "#8fa5c8"]
COST_LABELS = {"fixed_cost": "Station fixed cost", "response_time_cost": "Response-time cost",
               "shortage_penalty": "Shortage penalty", "delay_penalty": "Delay penalty (high-risk)"}


def _layout(fig: go.Figure, title: str, height: int = 380, **kw) -> go.Figure:
    fig.update_layout(title=dict(text=title, font=dict(size=15, color="#e8eef8")), template="plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(18,41,77,0.55)", height=height,
                      margin=dict(l=40, r=20, t=55, b=40), font=dict(color="#cfd9ea"),
                      legend=dict(orientation="h", y=-0.22), **kw)
    return fig


def fig_cost_donut(res: dict) -> go.Figure:
    cb = res["cost_breakdown"]
    items = [(COST_LABELS[k], v) for k, v in cb.items() if v > 1e-9]
    fig = go.Figure(go.Pie(labels=[i[0] for i in items], values=[i[1] for i in items], hole=0.55,
                           marker=dict(colors=PALETTE), textinfo="percent", sort=False,
                           hovertemplate="%{label}<br>%{value:,.1f} (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"Z<br><b>{res['Z']:,.0f}</b>", showarrow=False, font=dict(size=16))
    return _layout(fig, "Cost breakdown (cost_breakdown)", height=360)


def fig_cost_vs_base(res: dict, base: dict | None, label: str = "This scenario") -> go.Figure:
    keys = list(COST_LABELS)
    x = [COST_LABELS[k] for k in keys]
    fig = go.Figure()
    if base is not None:
        fig.add_bar(x=x, y=[max(base["cost_breakdown"][k], 0.01) for k in keys], name="Base case", marker_color="#5b6f94",
                    text=[f"{base['cost_breakdown'][k]:,.0f}" for k in keys], textposition="outside")
    fig.add_bar(x=x, y=[max(res["cost_breakdown"][k], 0.01) for k in keys], name=label, marker_color=ORANGE,
                text=[f"{res['cost_breakdown'][k]:,.0f}" for k in keys], textposition="outside")
    fig.update_layout(barmode="group")
    fig.update_yaxes(type="log", title="cost units (log scale)")
    return _layout(fig, "Cost terms: scenario vs base", height=360)


def fig_station_dispatch(res: dict) -> go.Figure:
    s = pd.DataFrame(res["stations_summary"])
    labels = [f"{r.station_id}" + ("" if r.is_open else " ✖") for r in s.itertuples()]
    fig = go.Figure()
    fig.add_bar(x=labels, y=s.trucks_dispatched, name="Trucks", marker_color=BLUE)
    fig.add_bar(x=labels, y=s.teams_dispatched, name="Rescue teams", marker_color=ORANGE)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="units dispatched")
    return _layout(fig, "Dispatched resources per station (✖ = closed)", height=360)


def fig_shortages(res: dict) -> go.Figure | None:
    sh = res.get("shortages", {})
    if not sh:
        return None
    df = pd.DataFrame(sh).T.reset_index().rename(columns={"index": "district_id"})
    df["label"] = df.district_id + " " + df["name"]
    df = df.sort_values("risk_score", ascending=False)
    fig = go.Figure()
    fig.add_bar(x=df.label, y=df.shortage_trucks, name="Trucks short", marker_color=RED)
    fig.add_bar(x=df.label, y=df.shortage_teams, name="Teams short", marker_color=GOLD)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="units not covered")
    fig.update_xaxes(tickangle=-35)
    return _layout(fig, "Shortages by district (sorted by risk, high → low)", height=360)


def fig_district_risk(res: dict) -> go.Figure:
    d = pd.DataFrame(res["districts_summary"]).sort_values("risk_score", ascending=False)
    colors = [RED if h else (ORANGE if r >= 0.3 else TEAL) for h, r in zip(d.is_high_risk, d.risk_score)]
    fig = go.Figure(go.Bar(x=d.district_id + " " + d["name"], y=d.risk_score, marker_color=colors,
                           customdata=d[["delay_minutes"]], hovertemplate="%{x}<br>risk %{y:.3f}"
                           "<br>delay over target: %{customdata[0]:.1f} min<extra></extra>"))
    fig.update_yaxes(title="risk score (0–1)", range=[0, 1])
    fig.update_xaxes(tickangle=-35)
    return _layout(fig, "District risk scores (red = high-risk set H)", height=360)


def fig_metric(df: pd.DataFrame, col: str, title: str, ytitle: str) -> go.Figure:
    d = df.dropna(subset=[col])
    fig = go.Figure(go.Bar(x=d.Scenario, y=d[col], marker_color=PALETTE[:len(d)],
                           text=d[col].round(1), textposition="outside"))
    fig.update_yaxes(title=ytitle)
    fig.update_xaxes(tickangle=-20)
    return _layout(fig, title, height=360)


def fig_shortage_compare(df: pd.DataFrame) -> go.Figure:
    d = df.dropna(subset=["Shortage_Trucks"])
    fig = go.Figure()
    fig.add_bar(x=d.Scenario, y=d.Shortage_Trucks, name="Trucks short", marker_color=BLUE)
    fig.add_bar(x=d.Scenario, y=d.Shortage_Teams, name="Teams short", marker_color=ORANGE)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="units not covered")
    fig.update_xaxes(tickangle=-20)
    return _layout(fig, "Total shortage by scenario", height=360)


def fig_outage_sensitivity(df: pd.DataFrame) -> go.Figure:
    d = df.dropna(subset=["delta_Z"]).sort_values("delta_Z", ascending=False)
    fig = go.Figure(go.Bar(x=d.station_id + " " + d["name"], y=d.delta_Z, marker_color=RED,
                           text=[f"+{v:,.0f}" for v in d.delta_Z], textposition="outside"))
    fig.update_yaxes(title="increase of Z vs base")
    fig.update_xaxes(tickangle=-20)
    return _layout(fig, "Outage of each open station: increase in total cost Z", height=360)
