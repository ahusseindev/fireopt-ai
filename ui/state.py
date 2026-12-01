"""Streamlit glue: cached access to solver.solve() and session-state defaults."""
from __future__ import annotations

import copy
import json

import streamlit as st

import core


@st.cache_resource(show_spinner=False)
def _load(version: float):
    return core.get_inputs()


def inputs():
    """(stations, districts, travel_time, params) loaded with solver.load_inputs (cached)."""
    return _load(core.data_version())


@st.cache_data(show_spinner=False, max_entries=512)
def _solve_cached(kwargs_json: str, version: float) -> dict:
    return core.run_solve(_load(version), json.loads(kwargs_json))


def solve_cached(kwargs: dict | None = None) -> dict:
    """solver.solve() with memoisation: identical parameters return instantly, new ones are solved live."""
    return _solve_cached(json.dumps(kwargs or {}, sort_keys=True), core.data_version())


@st.cache_data(show_spinner=False)
def _sensitivity(version: float):
    inp = _load(version)
    base = _solve_cached("{}", version)
    return core.most_sensitive_station(inp, base, lambda kw: _solve_cached(json.dumps(kw, sort_keys=True), version))


def sensitivity():
    """(most sensitive station id, table of single-station outages) - scenario 3."""
    return _sensitivity(core.data_version())


def init_state() -> None:
    try:
        inp = inputs()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load the data files in ./data:\n\n{exc}")
        st.stop()
    for k, v in core.default_params(inp).items():
        st.session_state.setdefault(k, copy.deepcopy(v))
        # Streamlit drops the state of widgets that are not rendered on the current page; re-assigning the
        # value makes it a plain session variable so scenario settings survive page changes.
        st.session_state[k] = st.session_state[k]


def current_params() -> dict:
    return {k: st.session_state.get(k, v) for k, v in core.default_params(inputs()).items()}


def reset_params() -> None:
    for k, v in core.default_params(inputs()).items():
        st.session_state[k] = copy.deepcopy(v)
