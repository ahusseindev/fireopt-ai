"""Visual theme helpers: CSS, KPI cards and banners."""
from __future__ import annotations

import html

import streamlit as st

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1500px;}
.fo-header {background: linear-gradient(135deg,#12294d 0%,#0b1f3a 60%,#1b3a6b 100%);
  border: 1px solid #23406f; border-left: 6px solid #ff8c42; border-radius: 12px;
  padding: 18px 24px; margin-bottom: 14px;}
.fo-header h1 {margin: 0; font-size: 1.7rem; color: #fff;}
.fo-header p {margin: 4px 0 0 0; color: #a9bad6; font-size: .95rem;}
.fo-kpi {background: #12294d; border: 1px solid #23406f; border-radius: 12px; padding: 14px 16px; height: 100%;}
.fo-kpi .lab {font-size: .72rem; text-transform: uppercase; letter-spacing: 1px; color: #8fa5c8;}
.fo-kpi .val {font-size: 1.75rem; font-weight: 700; color: #ffffff; line-height: 1.25;}
.fo-kpi .sub {font-size: .78rem; color: #8fa5c8;}
.fo-kpi.good {border-top: 3px solid #2ec4b6;} .fo-kpi.warn {border-top: 3px solid #ff8c42;}
.fo-kpi.bad {border-top: 3px solid #e63946;} .fo-kpi.info {border-top: 3px solid #4c9be8;}
.fo-note {background: rgba(255,140,66,.10); border: 1px dashed #ff8c42; color: #ffd9bf;
  border-radius: 8px; padding: 8px 14px; font-size: .85rem; margin-bottom: 12px;}
.fo-scn {background: #12294d; border: 1px solid #23406f; border-radius: 10px; padding: 10px 16px; margin: 6px 0 12px 0;
  color: #cfd9ea;}
</style>
"""

DATA_NOTICE = ("<b>Data notice.</b> Greater Cairo case study. District populations come from CAPMAS figures; the AI risk "
               "model is trained on <b>simulated</b> fire records calibrated to CAPMAS totals; coordinates are approximate, "
               "travel times are estimates and fleet / cost / capacity values are team assumptions "
               "(see <i>Data &amp; AI Risk</i> page). Planning tool — not a real-time dispatch system.")


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    sub = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    st.markdown(f'<div class="fo-header"><h1>{html.escape(title)}</h1>{sub}</div>', unsafe_allow_html=True)


def data_notice() -> None:
    st.markdown(f'<div class="fo-note">{DATA_NOTICE}</div>', unsafe_allow_html=True)


def scenario_box(text: str) -> None:
    st.markdown(f'<div class="fo-scn">{text}</div>', unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "", tone: str = "info") -> None:
    st.markdown(f'<div class="fo-kpi {tone}"><div class="lab">{html.escape(label)}</div>'
                f'<div class="val">{html.escape(str(value))}</div>'
                f'<div class="sub">{html.escape(sub)}</div></div>', unsafe_allow_html=True)


def kpi_row(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            kpi_card(*item)


def fmt(x, nd: int = 1, suffix: str = "") -> str:
    try:
        if x is None or x != x:
            return "–"
        return f"{x:,.{nd}f}{suffix}"
    except (TypeError, ValueError):
        return "–"


def delta_text(cur, base, unit: str = "") -> str:
    """'+8.2 % vs base' style helper."""
    if cur is None or base in (None, 0):
        return "no base to compare"
    d = (cur - base) / base * 100
    if abs(d) < 0.05:
        return "same as base"
    return f"{d:+.1f} % vs base ({base:,.0f}{unit})"
