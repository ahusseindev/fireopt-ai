"""Dashboard back-end glue (no Streamlit here).

Everything the dashboard shows comes from `solver.solve(...)`. This module only
  * loads the inputs once (`solver.load_inputs`),
  * turns a scenario choice + widget values into the keyword arguments of `solve()`,
  * extracts KPIs / comparison tables from the dictionaries returned by `solve()`.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from solver import check_result, load_inputs, solve  # the team's solver, used unchanged

DATA_DIR = Path(__file__).resolve().parent / "data"

# ----------------------------------------------------------------------------- scenarios
BASE = "base"
TRUCKS = "trucks"
TEAMS = "teams"
OUTAGE = "outage"
RISK = "risk"
INCIDENTS = "incidents"
CUSTOM = "custom"

SCENARIOS = {
    BASE: "0 · Base case (current data)",
    TRUCKS: "1 · Trucks +20 %",
    TEAMS: "2 · Rescue teams +20 %",
    OUTAGE: "3 · A station goes out of service",
    RISK: "4 · Higher risk in selected districts",
    INCIDENTS: "5 · Simultaneous incidents",
    CUSTOM: "★ Custom (combine freely)",
}
FIVE = [TRUCKS, TEAMS, OUTAGE, RISK, INCIDENTS]
AUTO = "auto"   # "most sensitive station" option of scenario 3


def data_version() -> float:
    """Changes whenever a data file changes (used as cache key by the UI)."""
    return sum(p.stat().st_mtime for p in DATA_DIR.glob("*") if p.suffix in (".csv", ".json"))


def get_inputs(data_dir: Path | str = DATA_DIR):
    """(stations, districts, travel_time, params) exactly as solve() expects them."""
    d = Path(data_dir)
    return load_inputs(d / "stations.csv", d / "districts.csv", d / "travel_time.csv", d / "params.json")


def default_params(inputs) -> dict:
    """Default widget values. They match the values used for the written scenario analysis."""
    stations, districts, _, _ = inputs
    by_density = sorted(districts, key=lambda j: -districts[j]["population_density"])
    by_risk = sorted(districts, key=lambda j: -districts[j]["risk_score"])
    return dict(
        sc_key=BASE,
        p_truck_pct=20, p_team_pct=20,
        p_outage=AUTO,
        p_risk_districts=by_density[:3], p_risk_value=0.90,
        p_inc_districts=by_risk[:3], p_inc_trucks=3, p_inc_teams=2,
        c_truck_mult=1.0, c_team_mult=1.0, c_disabled=[],
    )


def build_kwargs(key: str, p: dict, inputs, sensitive_station: str | None = None) -> tuple[dict, str]:
    """Map a scenario + parameters to the keyword arguments of solve(). Returns (kwargs, description)."""
    stations, districts, _, _ = inputs
    if key == BASE:
        return {}, "Current data, no change."
    if key == TRUCKS:
        m = 1 + p["p_truck_pct"] / 100
        return dict(truck_mult=m), f"Truck capacity and truck fleet × {m:.2f}."
    if key == TEAMS:
        m = 1 + p["p_team_pct"] / 100
        return dict(team_mult=m), f"Rescue-team capacity and fleet × {m:.2f}."
    if key == OUTAGE:
        sid = sensitive_station if p["p_outage"] == AUTO else p["p_outage"]
        if sid is None:
            sid = next(iter(stations))
        return dict(disabled_stations=[sid]), f"Station {sid} ({stations[sid]['name']}) is out of service (y = 0)."
    if key == RISK:
        ds = list(p["p_risk_districts"])
        return (dict(risk_overrides={j: float(p["p_risk_value"]) for j in ds}),
                f"Risk score of {', '.join(ds) or 'no district'} set to {p['p_risk_value']:.2f}; "
                "demand is recomputed from the risk score.")
    if key == INCIDENTS:
        ds = list(p["p_inc_districts"])
        ov = {j: {"demand_trucks": int(districts[j]["demand_trucks"] + p["p_inc_trucks"]),
                  "demand_teams": int(districts[j]["demand_teams"] + p["p_inc_teams"])} for j in ds}
        return (dict(demand_overrides=ov),
                f"Simultaneous incidents in {', '.join(ds) or 'no district'}: "
                f"+{p['p_inc_trucks']} trucks and +{p['p_inc_teams']} teams demanded in each.")
    if key == CUSTOM:
        kw: dict = {}
        if abs(p["c_truck_mult"] - 1) > 1e-9:
            kw["truck_mult"] = float(p["c_truck_mult"])
        if abs(p["c_team_mult"] - 1) > 1e-9:
            kw["team_mult"] = float(p["c_team_mult"])
        if p["c_disabled"]:
            kw["disabled_stations"] = list(p["c_disabled"])
        return kw, (f"Custom: truck × {p['c_truck_mult']:.2f}, teams × {p['c_team_mult']:.2f}, "
                    f"closed stations: {', '.join(p['c_disabled']) or 'none'}.")
    raise ValueError(f"unknown scenario '{key}'")


# ----------------------------------------------------------------------------- running solve()
def run_solve(inputs, kwargs: dict | None = None) -> dict:
    """Call solve() and attach the wall-clock time (seconds). Never raises: errors come back as a dict."""
    t0 = time.perf_counter()
    try:
        res = solve(*inputs, **(kwargs or {}))
    except Exception as exc:  # noqa: BLE001
        res = {"status": "Error", "error": f"{type(exc).__name__}: {exc}"}
    res["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return res


def is_ok(res: dict) -> bool:
    return res.get("status") == "Optimal"


def most_sensitive_station(inputs, base_res: dict, solve_fn=None) -> tuple[str | None, pd.DataFrame]:
    """Close each open station in turn (scenario 3) and return the one whose outage raises Z the most,
    together with the full sensitivity table."""
    solve_fn = solve_fn or (lambda kw: run_solve(inputs, kw))
    rows = []
    for sid in base_res.get("open_stations", []):
        r = solve_fn(dict(disabled_stations=[sid]))
        if is_ok(r):
            rows.append(dict(station_id=sid, name=inputs[0][sid]["name"], Z=r["Z"],
                             delta_Z=round(r["Z"] - base_res["Z"], 2),
                             delta_pct=round(100 * (r["Z"] - base_res["Z"]) / base_res["Z"], 2),
                             shortage_trucks=shortage_totals(r)[0], shortage_teams=shortage_totals(r)[1],
                             open_stations=len(r["open_stations"])))
        else:
            rows.append(dict(station_id=sid, name=inputs[0][sid]["name"], Z=None, delta_Z=None, delta_pct=None,
                             shortage_trucks=None, shortage_teams=None, open_stations=None))
    df = pd.DataFrame(rows)
    ok = df.dropna(subset=["Z"])
    return (None if ok.empty else str(ok.sort_values("Z", ascending=False).iloc[0].station_id)), df


# ----------------------------------------------------------------------------- KPIs / tables
def shortage_totals(res: dict) -> tuple[float, float]:
    sh = res.get("shortages", {})
    return (round(sum(v["shortage_trucks"] for v in sh.values()), 2),
            round(sum(v["shortage_teams"] for v in sh.values()), 2))


def kpis(res: dict) -> dict:
    """Headline numbers shown on the cards."""
    if not is_ok(res):
        return {}
    a = res["assignments"]
    st, tm = shortage_totals(res)
    return dict(
        Z=res["Z"], lp_bound=res["lp_relaxation_Z"], gap=res["integrality_gap"],
        open_count=len(res["open_stations"]), open_ids=list(res["open_stations"]),
        shortage_trucks=st, shortage_teams=tm, shortage_total=round(st + tm, 2),
        districts_short=len(res["shortages"]),
        avg_travel=round(sum(x["travel_time"] for x in a) / len(a), 2) if a else 0.0,
        total_delay=round(sum(d["delay_minutes"] for d in res["districts_summary"]), 2),
        high_risk=sum(1 for d in res["districts_summary"] if d["is_high_risk"]),
        trucks_sent=sum(x["trucks_sent"] for x in a), teams_sent=sum(x["teams_sent"] for x in a),
        elapsed=res.get("elapsed_s"),
    )


def extract_metrics(name: str, res: dict) -> dict:
    """One row of the scenario comparison table (same columns as scenarios_template.extract_metrics)."""
    if not is_ok(res):
        return {"Scenario": name, "Status": res.get("status", "Error")}
    k, cb = kpis(res), res["cost_breakdown"]
    return {
        "Scenario": name, "Status": res["status"], "Total_Z": res["Z"],
        "Open_Stations_Count": k["open_count"], "Open_Stations": ", ".join(k["open_ids"]),
        "Fixed_Cost": cb["fixed_cost"], "Response_Time_Cost": cb["response_time_cost"],
        "Shortage_Penalty": cb["shortage_penalty"], "Delay_Penalty": cb["delay_penalty"],
        "Avg_Travel_Time_Min": k["avg_travel"], "Total_HighRisk_Delay_Min": k["total_delay"],
        "Shortage_Trucks": k["shortage_trucks"], "Shortage_Teams": k["shortage_teams"],
        "Integrality_Gap": res["integrality_gap"],
    }


def add_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Add Delta-% columns versus the first row (the base case)."""
    df = df.copy()
    base = df.iloc[0]
    for col in ("Total_Z", "Avg_Travel_Time_Min", "Shortage_Trucks", "Shortage_Teams", "Total_HighRisk_Delay_Min"):
        if col in df and pd.notna(base.get(col)) and base[col] not in (0, None):
            df[f"{col}_Δ%"] = ((df[col] - base[col]) / base[col] * 100).round(1)
        elif col in df:
            df[f"{col}_Δ%"] = None
    return df


def model_checks(res: dict, inputs, kwargs: dict | None = None) -> list[tuple[str, bool]]:
    """Run the team's C1–C7 consistency checks on a result (uses solver.check_result)."""
    kw = kwargs or {}
    stations, districts, _, params = inputs
    return check_result(res, stations, districts, params, truck_mult=kw.get("truck_mult", 1.0),
                        team_mult=kw.get("team_mult", 1.0), demand=_effective_demand(kw, districts))


def _effective_demand(kw: dict, districts: dict):
    """Demand per district that solve() actually used (needed by check C7 for scenarios 4/5)."""
    ov = kw.get("demand_overrides") or {}
    risk_ov = kw.get("risk_overrides") or {}
    if not ov and not risk_ov:
        return None
    from solver import compute_demand_from_risk
    out = {}
    for j, d in districts.items():
        if j in ov:
            out[j] = {"trucks": ov[j].get("demand_trucks", d["demand_trucks"]),
                      "teams": ov[j].get("demand_teams", d["demand_teams"])}
        elif j in risk_ov:
            calc = compute_demand_from_risk(risk_ov[j], d["population_density"])
            if calc is not None:
                out[j] = {"trucks": calc[0], "teams": calc[1]}
    return out
