"""Folium map drawn directly from solve() output (stations_summary, districts_summary, assignments)."""
from __future__ import annotations

import folium

LINE_COLORS = ["#1f6feb", "#b45309", "#7c3aed", "#0f766e", "#c2410c", "#be185d", "#475569", "#4d7c0f"]
HIGH, MID, LOW = "#e63946", "#ff8c42", "#2ec4b6"


def risk_color(risk: float, is_high: bool) -> str:
    return HIGH if is_high else (MID if risk >= 0.3 else LOW)


def build_map(res: dict, stations: dict, forced_closed=(), show_lines: bool = True,
              show_backup: bool = True) -> folium.Map:
    """Open stations (blue), closed stations (grey), stations closed by the scenario (red),
    districts coloured by risk (red outline = shortage), supply lines from `assignments`."""
    ss, ds, asg = res["stations_summary"], res["districts_summary"], res["assignments"]
    lats = [s["lat"] for s in ss] + [d["lat"] for d in ds]
    lons = [s["lon"] for s in ss] + [d["lon"] for d in ds]
    m = folium.Map(location=[sum(lats) / len(lats), sum(lons) / len(lons)], zoom_start=11,
                   tiles="OpenStreetMap", control_scale=True)
    m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]], padding=(30, 30))
    color_of = {s["station_id"]: LINE_COLORS[k % len(LINE_COLORS)] for k, s in enumerate(ss)}

    if show_lines:
        fl = folium.FeatureGroup(name="Supply lines (assignments)")
        for a in asg:
            sent = a["trucks_sent"] + a["teams_sent"]
            if sent == 0 and not show_backup:
                continue
            folium.PolyLine(
                [[a["station_lat"], a["station_lon"]], [a["district_lat"], a["district_lon"]]],
                color=color_of[a["station_id"]], weight=2 + 1.2 * a["trucks_sent"] if sent else 1.5,
                opacity=0.85 if sent else 0.7, dash_array=None if sent else "6 6",
                tooltip=f"{a['station_id']} → {a['district_id']} {a['district_name']}: {a['trucks_sent']} trucks, "
                        f"{a['teams_sent']} teams, {a['travel_time']:.1f} min" + ("" if sent else " (backup, nothing sent)"),
            ).add_to(fl)
        fl.add_to(m)

    dl = folium.FeatureGroup(name="Districts (risk score)")
    for d in ds:
        short = d["shortage_trucks"] > 0 or d["shortage_teams"] > 0
        txt = (f"<b>{d['district_id']} – {d['name']}</b><br>Risk score: {d['risk_score']:.3f}"
               f"{' (HIGH-risk set)' if d['is_high_risk'] else ''}<br>Served by: {', '.join(d['served_by']) or '–'}"
               f"<br>Shortage: {d['shortage_trucks']:.0f} trucks, {d['shortage_teams']:.0f} teams"
               f"<br>Delay over target: {d['delay_minutes']:.1f} min")
        folium.CircleMarker(
            [d["lat"], d["lon"]], radius=6 + d["risk_score"] * 14, color=HIGH if short else "#0b1f3a",
            weight=4 if short else 1, fill=True, fill_color=risk_color(d["risk_score"], d["is_high_risk"]),
            fill_opacity=0.8, tooltip=f"{d['district_id']} {d['name']} · risk {d['risk_score']:.2f}"
            + (" · SHORTAGE" if short else ""), popup=folium.Popup(txt, max_width=300)).add_to(dl)
    dl.add_to(m)

    sl = folium.FeatureGroup(name="Fire stations")
    for s in ss:
        forced = s["station_id"] in set(forced_closed)
        if s["is_open"]:
            icon = folium.Icon(color="blue", icon="fire-extinguisher", prefix="fa")
            state = "OPEN"
        elif forced:
            icon = folium.Icon(color="red", icon="ban", prefix="fa")
            state = "OUT OF SERVICE (scenario)"
        else:
            icon = folium.Icon(color="gray", icon="power-off", prefix="fa")
            state = "CLOSED (not needed)"
        st = stations[s["station_id"]]
        popup = (f"<b>{s['station_id']} – {s['name']}</b><br>{state}<br>Fixed cost: {st['fixed_cost']:,.0f}"
                 f"<br>Capacity: {st['cap_trucks']} trucks / {st['cap_teams']} teams"
                 f"<br>Dispatched: {s['trucks_dispatched']} trucks, {s['teams_dispatched']} teams")
        folium.Marker([s["lat"], s["lon"]], icon=icon, tooltip=f"{s['station_id']} · {state}",
                      popup=folium.Popup(popup, max_width=300)).add_to(sl)
    sl.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m
