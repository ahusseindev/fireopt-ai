"""Page 2 - Scenario comparison: re-solves the base case and the five scenarios with solver.solve()."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import core
from ui.charts import fig_metric, fig_outage_sensitivity, fig_shortage_compare
from ui.state import current_params, inputs, reset_params, sensitivity, solve_cached
from ui.theme import data_notice, page_header


def _outcomes(inp, p, sens_id):
    out = []
    for key in [core.BASE] + core.FIVE:
        kw, desc = core.build_kwargs(key, p, inp, sens_id)
        out.append((key, kw, desc, solve_cached(kw)))
    return out


def render() -> None:
    page_header("Scenario Comparison", "Base case + the five scenarios, each solved with solver.solve() "
                                       "using the parameters set on the Control Center")
    data_notice()
    inp = inputs()
    p = current_params()
    st.caption("Scenario parameters are shared with the Control Center (change them there; reset below).")
    st.button("↺ Reset scenario parameters to defaults", on_click=reset_params)

    with st.spinner("Solving the base case and the five scenarios…"):
        sens_id, sens_df = sensitivity()
        outs = _outcomes(inp, p, sens_id if p["p_outage"] == core.AUTO else None)

    rows, desc_rows = [], []
    for key, kw, desc, res in outs:
        rows.append(core.extract_metrics(core.SCENARIOS[key], res))
        desc_rows.append({"Scenario": core.SCENARIOS[key], "solve() arguments": ", ".join(f"{a}={b!r}" for a, b in kw.items()) or "(none)",
                          "Meaning": desc})
    for key, kw, desc, res in outs:
        if not core.is_ok(res):
            st.error(f"{core.SCENARIOS[key]}: {res.get('status')} — {res.get('error', '')}")
    df = core.add_deltas(pd.DataFrame(rows))
    ok = df[df.Status == "Optimal"].reset_index(drop=True)
    if len(ok) < 2:
        st.error("Not enough solved scenarios to compare.")
        return

    st.subheader("How each scenario maps to solve()")
    st.dataframe(pd.DataFrame(desc_rows), hide_index=True)

    st.subheader("Comparison table")
    show = ok.drop(columns=["Status"])
    st.dataframe(show.round(2), hide_index=True)
    st.download_button("⬇ Download comparison (CSV)", show.to_csv(index=False).encode("utf-8"),
                       file_name="scenarios_comparison.csv", mime="text/csv")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(fig_metric(ok, "Total_Z", "Total cost Z", "Z"))
        st.plotly_chart(fig_metric(ok, "Avg_Travel_Time_Min", "Average travel time", "minutes"))
    with c2:
        st.plotly_chart(fig_shortage_compare(ok))
        st.plotly_chart(fig_metric(ok, "Total_HighRisk_Delay_Min", "Delay over target in high-risk districts", "minutes"))

    st.subheader("Scenario 3 · sensitivity of every open station")
    if sens_df is not None and not sens_df.empty:
        c3, c4 = st.columns([3, 2])
        with c3:
            st.plotly_chart(fig_outage_sensitivity(sens_df))
        with c4:
            st.dataframe(sens_df.sort_values("delta_Z", ascending=False), hide_index=True)

    # ---- observations computed from the numbers above (nothing hardcoded)
    st.subheader("Key observations (computed from the results)")
    base = ok.iloc[0]
    sc = ok.iloc[1:].copy()
    notes = []
    best = sc.sort_values("Total_Z").iloc[0]
    worst = sc.sort_values("Total_Z", ascending=False).iloc[0]
    notes.append(f"**Biggest improvement:** {best.Scenario} lowers Z by {abs(best['Total_Z_Δ%']):.1f} % "
                 f"(shortage {best.Shortage_Trucks:.0f} trucks / {best.Shortage_Teams:.0f} teams vs "
                 f"{base.Shortage_Trucks:.0f} / {base.Shortage_Teams:.0f} in the base case)."
                 if best["Total_Z"] < base["Total_Z"] else "No scenario lowers the total cost.")
    notes.append(f"**Most damaging:** {worst.Scenario} raises Z by {worst['Total_Z_Δ%']:.1f} %.")
    tr, tm = ok[ok.Scenario == core.SCENARIOS[core.TRUCKS]], ok[ok.Scenario == core.SCENARIOS[core.TEAMS]]
    if len(tr) and len(tm):
        notes.append(f"**Which resource is the bottleneck?** +trucks changes Z by {tr.iloc[0]['Total_Z_Δ%']:+.1f} % and "
                     f"+teams by {tm.iloc[0]['Total_Z_Δ%']:+.1f} % — the larger reduction points to the scarcer resource; "
                     "the remaining shortage shows the other resource is still limiting.")
    if sens_df is not None and not sens_df.empty:
        top = sens_df.sort_values("delta_Z", ascending=False).iloc[0]
        notes.append(f"**Most critical station:** closing {top.station_id} ({top['name']}) raises Z by {top.delta_pct:.2f} % — "
                     "the system is least resilient to losing this station.")
    notes.append(f"**Base case:** {int(base.Open_Stations_Count)} of {len(inp[0])} stations open ({base.Open_Stations}); "
                 f"{base.Shortage_Trucks:.0f} trucks and {base.Shortage_Teams:.0f} rescue teams are not covered and "
                 "would have to be requested from outside support.")
    for n in notes:
        st.markdown(f"* {n}")
