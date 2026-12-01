"""FireOpt AI - live dashboard on top of solver.solve().

Run with:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="FireOpt AI", page_icon="🔥", layout="wide", initial_sidebar_state="expanded")

from pages import data_ai, live_dashboard, scenario_comparison  # noqa: E402
from ui.state import init_state  # noqa: E402
from ui.theme import apply_theme  # noqa: E402

apply_theme()
init_state()

with st.sidebar:
    st.markdown("## 🔥 FireOpt AI")
    st.caption("MILP · PuLP · CBC · Greater Cairo")

nav = st.navigation(
    [
        st.Page(live_dashboard.render, title="Control Center", icon="📡", url_path="live", default=True),
        st.Page(scenario_comparison.render, title="Scenario Comparison", icon="🔀", url_path="scenarios"),
        st.Page(data_ai.render, title="Data & AI Risk", icon="🧠", url_path="data"),
    ],
    position="sidebar",
)
with st.sidebar:
    st.divider()
    st.caption("⚠️ Planning tool on partly simulated data — not a real-time dispatch system.")
nav.run()
