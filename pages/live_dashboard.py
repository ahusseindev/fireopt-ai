"""Page 1 - Live dashboard: scenario selector -> solver.solve() -> KPIs, map, charts, tables."""
from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import core
from ui.charts import (fig_cost_donut, fig_cost_vs_base, fig_district_risk, fig_shortages, fig_station_dispatch)
from ui.maps import build_map
from ui.state import current_params, inputs, reset_params, solve_cached, sensitivity
from ui.theme import data_notice, delta_text, fmt, kpi_row, page_header, scenario_box


def _controls(inp) -> None:
    stations, districts, _, _ = inp
    sid_fmt = lambda s: f"{s} – {stations[s]['name']}"  # noqa: E731
    did_fmt = lambda d: f"{d} – {districts[d]['name']}"  # noqa: E731
    top = st.columns([3, 1])
    with top[0]:
        st.selectbox("Scenario  →  parameters of solve()", list(core.SCENARIOS), format_func=core.SCENARIOS.get,
                     key="sc_key")
    with top[1]:
        st.write("")
        st.button("↺ Reset parameters", on_click=reset_params)
    key = st.session_state["sc_key"]
    c = st.columns(3)
    if key == core.TRUCKS:
        with c[0]:
            st.slider("Truck increase (%)  → truck_mult", 0, 100, key="p_truck_pct", step=5)
    elif key == core.TEAMS:
        with c[0]:
            st.slider("Rescue-team increase (%)  → team_mult", 0, 100, key="p_team_pct", step=5)
    elif key == core.OUTAGE:
        with c[0]:
            st.selectbox("Station out of service  → disabled_stations", [core.AUTO] + list(stations), key="p_outage",
                         format_func=lambda s: "Auto – most sensitive station" if s == core.AUTO else sid_fmt(s))
    elif key == core.RISK:
        with c[0]:
            st.multiselect("Districts with higher risk  → risk_overrides", list(districts), key="p_risk_districts",
                           format_func=did_fmt)
        with c[1]:
            st.slider("New risk score (0–1)", 0.0, 1.0, key="p_risk_value", step=0.05)
    elif key == core.INCIDENTS:
        with c[0]:
            st.multiselect("Districts with simultaneous incidents  → demand_overrides", list(districts),
                           key="p_inc_districts", format_func=did_fmt)
        with c[1]:
            st.slider("Extra trucks demanded (per district)", 0, 10, key="p_inc_trucks")
        with c[2]:
            st.slider("Extra rescue teams demanded (per district)", 0, 10, key="p_inc_teams")
    elif key == core.CUSTOM:
        with c[0]:
            st.slider("truck_mult", 0.5, 2.0, key="c_truck_mult", step=0.05)
        with c[1]:
            st.slider("team_mult", 0.5, 2.0, key="c_team_mult", step=0.05)
        with c[2]:
            st.multiselect("disabled_stations", list(stations), key="c_disabled", format_func=sid_fmt)


def render() -> None:
    page_header("FireOpt AI · Control Center", "Greater Cairo · every number below comes from solver.solve() and updates live")
    data_notice()
    inp = inputs()
    stations, districts, _, params = inp
    _controls(inp)
    p = current_params()

    sens_id = None
    if p["sc_key"] == core.OUTAGE and p["p_outage"] == core.AUTO:
        with st.spinner("Finding the most sensitive station (closing each open station once)…"):
            sens_id, _ = sensitivity()
    kwargs, desc = core.build_kwargs(p["sc_key"], p, inp, sens_id)
    with st.spinner("Solving the MILP with CBC…"):
        res = solve_cached(kwargs)
    base = solve_cached({})

    scenario_box(f"<b>{core.SCENARIOS[p['sc_key']]}</b> — {desc}<br>"
                 f"<span style='color:#8fa5c8'>solve({', '.join(f'{k}={v!r}' for k, v in kwargs.items()) or ''})</span>")

    if not core.is_ok(res):
        st.error(f"⛔ {res.get('status')}: {res.get('error', 'No optimal solution found.')} "
                 "(for example, every station is out of service, so C1 cannot be satisfied).")
        return
    st.success(f"✅ {res['status']} — solved in {res.get('elapsed_s', 0):.2f} s · LP bound {res['lp_relaxation_Z']:,.1f} · "
               f"integrality gap {res['integrality_gap']:,.1f}")

    k, kb = core.kpis(res), core.kpis(base)
    kpi_row([
        ("Total cost Z", fmt(k["Z"], 0), delta_text(k["Z"], kb["Z"]), "info"),
        ("Open stations", f"{k['open_count']} / {len(stations)}", ", ".join(k["open_ids"]) or "none",
         "good" if k["open_count"] else "bad"),
        ("Total shortage", fmt(k["shortage_total"], 0, " units"),
         f"{k['shortage_trucks']:.0f} trucks · {k['shortage_teams']:.0f} teams · {k['districts_short']} districts",
         "good" if k["shortage_total"] == 0 else ("warn" if k["shortage_total"] <= kb["shortage_total"] else "bad")),
        ("Avg. travel time", fmt(k["avg_travel"], 1, " min"), f"base {fmt(kb['avg_travel'], 1)} min", "info"),
        ("High-risk delay", fmt(k["total_delay"], 1, " min"),
         f"over the {params['T_max']:.0f}-min target · {k['high_risk']} high-risk districts", "warn" if k["total_delay"] else "good"),
    ])
    st.write("")

    left, right = st.columns([3, 2])
    with left:
        o1, o2 = st.columns(2)
        with o1:
            show_lines = st.checkbox("Supply lines", value=True)
        with o2:
            show_backup = st.checkbox("Backup (zero-unit) links", value=True)
        m = build_map(res, stations, forced_closed=kwargs.get("disabled_stations", []), show_lines=show_lines,
                      show_backup=show_backup)
        try:
            st_folium(m, height=560, use_container_width=True, returned_objects=[])
        except TypeError:
            st_folium(m, height=560, returned_objects=[])
        st.caption("🔵 open station · ⚪ closed (not needed) · 🔴 out of service · circle colour/size = risk score · "
                   "red outline = shortage · line thickness = trucks sent · dashed = backup link")
    with right:
        st.plotly_chart(fig_cost_donut(res))
        st.plotly_chart(fig_cost_vs_base(res, None if p["sc_key"] == core.BASE else base,
                                         core.SCENARIOS[p["sc_key"]][:22]))

    c1, c2, c3 = st.columns(3)
    with c1:
        st.plotly_chart(fig_station_dispatch(res))
    with c2:
        fs = fig_shortages(res)
        if fs is None:
            st.success("✅ No shortage: all demand is covered.")
        else:
            st.plotly_chart(fs)
    with c3:
        st.plotly_chart(fig_district_risk(res))

    t1, t2, t3, t4, t5 = st.tabs(["Allocation table", "Shortage table", "Districts", "Stations", "Checks & solver"])
    with t1:
        a = pd.DataFrame(res["assignments"])[["station_id", "station_name", "district_id", "district_name", "risk_score",
                                              "trucks_sent", "teams_sent", "travel_time"]]
        st.dataframe(a.sort_values(["station_id", "district_id"]), hide_index=True)
    with t2:
        if res["shortages"]:
            sh = pd.DataFrame(res["shortages"]).T.reset_index().rename(columns={"index": "district_id"})
            st.warning("Shortages are the signal to request **outside support** (lowest-risk districts are left short first).")
            st.dataframe(sh[["district_id", "name", "risk_score", "shortage_trucks", "shortage_teams"]]
                         .sort_values("risk_score", ascending=False), hide_index=True)
        else:
            st.success("None – all demand is covered.")
    with t3:
        st.dataframe(pd.DataFrame(res["districts_summary"]).assign(served_by=lambda d: d.served_by.map(", ".join))
                     [["district_id", "name", "risk_score", "is_high_risk", "served_by", "shortage_trucks",
                       "shortage_teams", "delay_minutes"]], hide_index=True)
    with t4:
        st.dataframe(pd.DataFrame(res["stations_summary"])[["station_id", "name", "is_open", "trucks_dispatched",
                                                            "teams_dispatched", "lat", "lon"]], hide_index=True)
    with t5:
        st.markdown("**Consistency checks (C1–C7) on this result** – `solver.check_result`")
        for name, ok in core.model_checks(res, inp, kwargs):
            st.markdown(f"{'✅' if ok else '❌'} {name}")
        st.markdown(f"**Solver:** status {res['status']} · Z = {res['Z']:,.2f} · LP-relaxation Z = "
                    f"{res['lp_relaxation_Z']:,.2f} · integrality gap = {res['integrality_gap']:,.2f} · "
                    f"solve time {res.get('elapsed_s', 0):.2f} s (includes the LP solve)")
        st.json(params, expanded=False)
