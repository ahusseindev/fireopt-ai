"""Page 3 - Data & AI risk model: inputs used by the solver and where they come from."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import core
from ui.state import inputs
from ui.theme import data_notice, page_header


def render() -> None:
    page_header("Data & AI Risk Model", "Inputs of solve(): stations, districts, travel times, parameters, and their provenance")
    data_notice()
    stations, districts, tt, params = inputs()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Model parameters (params.json)")
        st.dataframe(pd.DataFrame({"parameter": list(params), "value": list(params.values())}), hide_index=True)
        st.caption("N = fleet, α = response-time weight, L = max stations per district, θ = high-risk threshold, "
                   "T_max = target time (min), Q = delay penalty, P = shortage penalty (≥ 10 × max fixed cost).")
    with c2:
        st.subheader("Candidate stations")
        st.dataframe(pd.DataFrame(stations).T.reset_index().rename(columns={"index": "station_id"}), hide_index=True)

    st.subheader("Districts: AI risk score, features and demand")
    feats = core.DATA_DIR / "district_features.csv"
    if feats.exists():
        f = pd.read_csv(feats)
        st.dataframe(f.sort_values("risk_score", ascending=False), hide_index=True)
    else:
        st.dataframe(pd.DataFrame(districts).T.reset_index().rename(columns={"index": "district_id"}), hide_index=True)

    i1, i2 = st.columns(2)
    for col, name, cap in ((i1, "feature_importance.png", "Feature importance of the risk model"),
                           (i2, "fireopt_map.png", "Candidate stations and district risk")):
        p = core.DATA_DIR / name
        if p.exists():
            with col:
                st.image(str(p), caption=cap)

    src = core.DATA_DIR / "data_sources.csv"
    if src.exists():
        st.subheader("Data provenance")
        d = pd.read_csv(src)
        st.dataframe(d, hide_index=True)
        weak = d[~d.status.str.contains("VERIFIED", na=False)]
        st.warning(f"{len(weak)} of {len(d)} items are simulated, estimated or assumed (not verified official data). "
                   "Results illustrate the method and should not be read as real operational needs.")
