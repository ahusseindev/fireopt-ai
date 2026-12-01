import json
import math
from pathlib import Path

import pandas as pd
import pulp


def load_inputs(stations_path="stations.csv", districts_path="districts.csv",
                travel_time_path="travel_time.csv", params_path="params.json"):
    st = pd.read_csv(stations_path)
    ds = pd.read_csv(districts_path)
    tt = pd.read_csv(travel_time_path)
    with open(params_path, encoding="utf-8") as f:
        params = json.load(f)

    stations = {
        r.station_id: {"name": r.name, "lat": float(r.lat), "lon": float(r.lon),
                       "fixed_cost": float(r.fixed_cost),
                       "cap_trucks": int(r.cap_trucks), "cap_teams": int(r.cap_teams)}
        for r in st.itertuples(index=False)
    }
    districts = {
        r.district_id: {"name": r.name, "lat": float(r.lat), "lon": float(r.lon),
                        "population_density": float(r.population_density),
                        "risk_score": float(r.risk_score),
                        "demand_trucks": int(r.demand_trucks), "demand_teams": int(r.demand_teams)}
        for r in ds.itertuples(index=False)
    }
    travel_time = {(r.station_id, r.district_id): float(r.minutes)
                   for r in tt.itertuples(index=False)}
    validate_inputs(stations, districts, travel_time, params)
    return stations, districts, travel_time, params


def validate_inputs(stations, districts, travel_time, params):
    errors = []
    for i in stations:
        for j in districts:
            if (i, j) not in travel_time:
                errors.append(f"missing travel time for ({i}, {j})")
    for j, d in districts.items():
        if not 0 <= d["risk_score"] <= 1:
            errors.append(f"risk_score of {j} outside 0..1: {d['risk_score']}")
        if d["demand_trucks"] < 0 or d["demand_teams"] < 0:
            errors.append(f"negative demand in {j}")
    for i, s_ in stations.items():
        if s_["cap_trucks"] < 0 or s_["cap_teams"] < 0 or s_["fixed_cost"] < 0:
            errors.append(f"negative capacity/cost in {i}")
    for key in ("N_trucks", "N_teams", "alpha", "L", "theta", "T_max", "Q", "P_trucks", "P_teams"):
        if key not in params:
            errors.append(f"params.json missing key: {key}")
    if not errors:  # rule 5.2: P_k >= 10 * max fixed cost
        need = 10 * max(v["fixed_cost"] for v in stations.values())
        for k in ("P_trucks", "P_teams"):
            if params[k] < need:
                errors.append(f"{k}={params[k]} is below 10 x max fixed cost = {need}")
    if errors:
        raise ValueError("Input validation failed:\n - " + "\n - ".join(errors))

def compute_demand_from_risk(risk_score, pop_density, ref_density=30000):
    trucks = max(1, math.ceil(4 * risk_score * pop_density / ref_density))
    teams = max(1, math.ceil(3 * risk_score * pop_density / ref_density))
    return trucks, teams

def _build_and_solve(
    stations,
    districts,
    travel_time,
    params,
    disabled_stations=None,
    truck_mult=1.0,
    team_mult=1.0,
    risk_overrides=None,
    demand_overrides=None,
    relax_integrality=False,
):
    disabled_stations = set(disabled_stations or [])
    risk_overrides = risk_overrides or {}
    demand_overrides = demand_overrides or {}

    unknown = disabled_stations - set(stations)
    if unknown:
        raise ValueError(f"disabled_stations contains unknown station ids: {sorted(unknown)}")

    I = list(stations.keys())
    J = list(districts.keys())
    K = ["trucks", "teams"]

    cap = {
        i: {
            "trucks": int(round(stations[i]["cap_trucks"] * truck_mult)),
            "teams": int(round(stations[i]["cap_teams"] * team_mult)),
        }
        for i in I
    }
    fleet = {
        "trucks": int(round(params["N_trucks"] * truck_mult)),
        "teams": int(round(params["N_teams"] * team_mult)),
    }

    r = {}
    demand = {j: {} for j in J}
    for j in J:
        r[j] = float(risk_overrides.get(j, districts[j]["risk_score"]))
        d_ov = demand_overrides.get(j, {})

        calc = None
        if j in risk_overrides and not d_ov:
            calc = compute_demand_from_risk(r[j], districts[j].get("population_density", 0.0))
        if calc is not None:
            demand[j]["trucks"], demand[j]["teams"] = calc
        else:
            demand[j]["trucks"] = int(d_ov.get("demand_trucks", districts[j]["demand_trucks"]))
            demand[j]["teams"] = int(d_ov.get("demand_teams", districts[j]["demand_teams"]))

    theta = float(params.get("theta", 0.7))
    H = [j for j in J if r[j] >= theta]

    alpha = float(params.get("alpha", 1.0))
    L = int(params.get("L", 2))
    T_max = float(params.get("T_max", 10.0))
    Q = float(params.get("Q", 0.0))
    P = {
        "trucks": float(params["P_trucks"]),
        "teams": float(params["P_teams"]),
    }

    prob = pulp.LpProblem("FireOpt_AI_MILP", pulp.LpMinimize)

    bin_cat = "Continuous" if relax_integrality else "Binary"
    int_cat = "Continuous" if relax_integrality else "Integer"

    y = pulp.LpVariable.dicts("y", I, lowBound=0, upBound=1, cat=bin_cat)
    x = pulp.LpVariable.dicts("x", [(i, j) for i in I for j in J], lowBound=0, upBound=1, cat=bin_cat)
    w = pulp.LpVariable.dicts("w", [(i, j, k) for i in I for j in J for k in K], lowBound=0, cat=int_cat)
    u = pulp.LpVariable.dicts("u", [(j, k) for j in J for k in K], lowBound=0, cat="Continuous")
    v = pulp.LpVariable.dicts("v", H, lowBound=0, cat="Continuous")

    term_fixed = pulp.lpSum(stations[i]["fixed_cost"] * y[i] for i in I)
    term_time = alpha * pulp.lpSum(r[j] * travel_time[(i, j)] * x[(i, j)] for i in I for j in J)
    term_shortage = pulp.lpSum(P[k] * r[j] * u[(j, k)] for k in K for j in J)
    term_delay = Q * pulp.lpSum(r[j] * v[j] for j in H)

    prob += term_fixed + term_time + term_shortage + term_delay, "Total_Cost"

    for j in J:
        prob += pulp.lpSum(x[(i, j)] for i in I) >= 1, f"C1_MinStations_{j}"
        prob += pulp.lpSum(x[(i, j)] for i in I) <= L, f"C2_MaxStations_{j}"

    for i in I:
        if i in disabled_stations:
            prob += y[i] == 0, f"Outage_{i}"
        for j in J:
            prob += x[(i, j)] <= y[i], f"C3_Link_{i}_{j}"

    for i in I:
        for k in K:
            prob += pulp.lpSum(w[(i, j, k)] for j in J) <= cap[i][k] * y[i], f"C4_StationCap_{i}_{k}"

    for k in K:
        prob += pulp.lpSum(w[(i, j, k)] for i in I for j in J) <= fleet[k], f"C5_FleetLimit_{k}"

    for i in I:
        for j in J:
            for k in K:
                prob += w[(i, j, k)] <= demand[j][k] * x[(i, j)], f"C6_SendOnlyIfServed_{i}_{j}_{k}"

    for j in J:
        for k in K:
            prob += pulp.lpSum(w[(i, j, k)] for i in I) + u[(j, k)] == demand[j][k], f"C7_DemandBalance_{j}_{k}"

    for j in H:
        for i in I:
            prob += v[j] >= (travel_time[(i, j)] - T_max) * x[(i, j)], f"C8_TargetTime_{i}_{j}"

    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    return prob, (y, x, w, u, v), (term_fixed, term_time, term_shortage, term_delay), r, H


def solve(
    stations,
    districts,
    travel_time,
    params,
    disabled_stations=None,
    truck_mult=1.0,
    team_mult=1.0,
    risk_overrides=None,
    demand_overrides=None,
):
    """
    الدالة الرئيسية الموحدة لفرق السيناريوهات والداشبورد شاملة الإحداثيات ودرجات الخطورة

    السيناريوهات:
      1) عربيات +20%        -> truck_mult=1.2
      2) فرق +20%           -> team_mult=1.2
      3) خروج محطة          -> disabled_stations=["S3"]
      4) زيادة الخطورة       -> risk_overrides={"D01": 0.9}  (الطلب بيتحسب تلقائياً)
      5) حوادث متزامنة       -> demand_overrides={"D01": {"demand_trucks": 8, "demand_teams": 6}, ...}
    """
    prob, (y, x, w, u, v), terms, eff_risk, high_risk_set = _build_and_solve(
        stations, districts, travel_time, params,
        disabled_stations, truck_mult, team_mult, risk_overrides, demand_overrides,
        relax_integrality=False
    )

    status = pulp.LpStatus[prob.status]
    if status != "Optimal":
        return {"status": status, "error": "No optimal solution found."}

    lp_prob, _, _, _, _ = _build_and_solve(
        stations, districts, travel_time, params,
        disabled_stations, truck_mult, team_mult, risk_overrides, demand_overrides,
        relax_integrality=True
    )
    z_milp = round(pulp.value(prob.objective), 2)
    z_lp = round(pulp.value(lp_prob.objective), 2)

    I = list(stations.keys())
    J = list(districts.keys())

    open_stations = [i for i in I if pulp.value(y[i]) > 0.5]

    stations_summary = []
    for i in I:
        is_open = pulp.value(y[i]) > 0.5
        trucks_out = sum(int(round(pulp.value(w[(i, j, "trucks")]))) for j in J) if is_open else 0
        teams_out = sum(int(round(pulp.value(w[(i, j, "teams")]))) for j in J) if is_open else 0
        stations_summary.append({
            "station_id": i,
            "name": stations[i].get("name", i),
            "lat": stations[i].get("lat", 0.0),
            "lon": stations[i].get("lon", 0.0),
            "is_open": is_open,
            "trucks_dispatched": trucks_out,
            "teams_dispatched": teams_out,
        })

    assignments = []
    for i in I:
        for j in J:
            if pulp.value(x[(i, j)]) > 0.5:
                assignments.append({
                    "station_id": i,
                    "station_name": stations[i].get("name", i),
                    "station_lat": stations[i].get("lat", 0.0),
                    "station_lon": stations[i].get("lon", 0.0),
                    "district_id": j,
                    "district_name": districts[j].get("name", j),
                    "district_lat": districts[j].get("lat", 0.0),
                    "district_lon": districts[j].get("lon", 0.0),
                    "risk_score": eff_risk[j],
                    "trucks_sent": int(round(pulp.value(w[(i, j, "trucks")]))),
                    "teams_sent": int(round(pulp.value(w[(i, j, "teams")]))),
                    "travel_time": travel_time[(i, j)],
                })

    shortages = {}
    districts_summary = []
    for j in J:
        s_trucks = round(pulp.value(u[(j, "trucks")]), 2)
        s_teams = round(pulp.value(u[(j, "teams")]), 2)
        delay_val = round(pulp.value(v[j]), 2) if j in high_risk_set else 0.0
        serving_stations = [i for i in I if pulp.value(x[(i, j)]) > 0.5]

        if s_trucks > 0 or s_teams > 0:
            shortages[j] = {
                "name": districts[j].get("name", j),
                "lat": districts[j].get("lat", 0.0),
                "lon": districts[j].get("lon", 0.0),
                "risk_score": eff_risk[j],
                "shortage_trucks": s_trucks,
                "shortage_teams": s_teams,
            }

        districts_summary.append({
            "district_id": j,
            "name": districts[j].get("name", j),
            "lat": districts[j].get("lat", 0.0),
            "lon": districts[j].get("lon", 0.0),
            "risk_score": eff_risk[j],
            "is_high_risk": j in high_risk_set,
            "served_by": serving_stations,
            "shortage_trucks": s_trucks,
            "shortage_teams": s_teams,
            "delay_minutes": delay_val,
        })

    return {
        "status": status,
        "Z": z_milp,
        "lp_relaxation_Z": z_lp,
        "integrality_gap": round(z_milp - z_lp, 2),
        "cost_breakdown": {
            "fixed_cost": round(pulp.value(terms[0]), 2),
            "response_time_cost": round(pulp.value(terms[1]), 2),
            "shortage_penalty": round(pulp.value(terms[2]), 2),
            "delay_penalty": round(pulp.value(terms[3]), 2),
        },
        "open_stations": open_stations,
        "stations_summary": stations_summary,
        "districts_summary": districts_summary,
        "assignments": assignments,
        "shortages": shortages,
    }


def run_self_test():
    test_stations = {
        "A": {"name": "Station A", "lat": 30.0444, "lon": 31.2357, "fixed_cost": 10, "cap_trucks": 4, "cap_teams": 0},
        "B": {"name": "Station B", "lat": 30.0626, "lon": 31.2497, "fixed_cost": 12, "cap_trucks": 3, "cap_teams": 0},
    }
    test_districts = {
        "1": {"name": "District 1", "lat": 30.0500, "lon": 31.2400, "risk_score": 0.9, "demand_trucks": 3, "demand_teams": 0},
        "2": {"name": "District 2", "lat": 30.0700, "lon": 31.2550, "risk_score": 0.5, "demand_trucks": 2, "demand_teams": 0},
        "3": {"name": "District 3", "lat": 30.0800, "lon": 31.2600, "risk_score": 0.2, "demand_trucks": 1, "demand_teams": 0},
    }
    test_times = {
        ("A", "1"): 5, ("A", "2"): 8, ("A", "3"): 10,
        ("B", "1"): 9, ("B", "2"): 4, ("B", "3"): 6,
    }
    test_params = {
        "N_trucks": 6, "N_teams": 0, "alpha": 1.0, "L": 2,
        "theta": 0.8, "T_max": 10, "Q": 0.0, "P_trucks": 120.0, "P_teams": 120.0,
    }

    res_base = solve(test_stations, test_districts, test_times, test_params)
    print("Worked Example (Expected Z = 29.7) -> Z =", res_base["Z"], "| Open:", res_base["open_stations"])
    assert abs(res_base["Z"] - 29.7) < 1e-6, "Worked example failed (both stations open)"

    res_closed_B = solve(test_stations, test_districts, test_times, test_params, disabled_stations=["B"])
    print("Station B Closed (Expected Z = 104.5) -> Z =", res_closed_B["Z"], "| Shortages:", res_closed_B["shortages"])
    assert abs(res_closed_B["Z"] - 104.5) < 1e-6, "Worked example failed (station B closed)"
    print("Self-test passed.\n")


def print_result(title, res):
    print("=" * 70)
    print(title)
    print("=" * 70)
    if res["status"] != "Optimal":
        print("Status:", res["status"], res.get("error", ""))
        return
    print(f"Status: {res['status']} | Z = {res['Z']} | LP bound = {res['lp_relaxation_Z']} "
          f"| gap = {res['integrality_gap']}")
    print("Cost breakdown:", res["cost_breakdown"])
    print("Open stations:", res["open_stations"])
    print("\nStations:")
    print(pd.DataFrame(res["stations_summary"])[
        ["station_id", "name", "is_open", "trucks_dispatched", "teams_dispatched"]].to_string(index=False))
    print("\nAssignments (station -> district):")
    print(pd.DataFrame(res["assignments"])[
        ["station_id", "district_id", "district_name", "risk_score",
         "trucks_sent", "teams_sent", "travel_time"]].to_string(index=False))
    print("\nShortages (request outside support):")
    if res["shortages"]:
        sh = pd.DataFrame(res["shortages"]).T.sort_values("risk_score", ascending=False)
        print(sh[["name", "risk_score", "shortage_trucks", "shortage_teams"]].to_string())
    else:
        print("None - all demand is covered.")


def check_result(res, stations, districts, params, truck_mult=1.0, team_mult=1.0, demand=None):
    """Consistency checks C1-C7 on a solve() result. Returns list of (name, ok)."""
    L = params["L"]
    checks = []
    open_ids = set(res["open_stations"])
    asg = res["assignments"]
    served = {j: [a["station_id"] for a in asg if a["district_id"] == j] for j in districts}
    checks.append(("C1/C2: every district served by 1..L stations",
                   all(1 <= len(v) <= L for v in served.values())))
    checks.append(("C3/C4: closed stations send nothing",
                   all(a["station_id"] in open_ids or (a["trucks_sent"] == 0 and a["teams_sent"] == 0) for a in asg)))
    for key, k, cap_key, N_key, mult in (("trucks_sent", "trucks", "cap_trucks", "N_trucks", truck_mult),
                                         ("teams_sent", "teams", "cap_teams", "N_teams", team_mult)):
        sent = sum(a[key] for a in asg)
        checks.append((f"C5: total {k} sent <= fleet ({sent} <= {round(params[N_key] * mult)})",
                       sent <= round(params[N_key] * mult)))
        ok_cap = all(sum(a[key] for a in asg if a["station_id"] == i) <= round(stations[i][cap_key] * mult)
                     for i in stations)
        checks.append((f"C4: station capacity of {k} respected", ok_cap))
    ok7 = True
    for d in res["districts_summary"]:
        j = d["district_id"]
        for k, sk in (("trucks", "shortage_trucks"), ("teams", "shortage_teams")):
            sent = sum(a[f"{k}_sent"] for a in asg if a["district_id"] == j)
            dem = (demand or {}).get(j, {}).get(k, districts[j][f"demand_{k}"])
            if abs(sent + d[sk] - dem) > 1e-6:
                ok7 = False
    checks.append(("C7: sent + shortage = demand for every district/resource", ok7))
    return checks


def run_base_case(data_dir="."):
    d = Path(data_dir)
    stations, districts, travel_time, params = load_inputs(
        d / "stations.csv", d / "districts.csv", d / "travel_time.csv", d / "params.json")
    result = solve(stations, districts, travel_time, params)
    print_result("BASE CASE - project data (6 stations, 15 districts)", result)
    print("\nConsistency checks:")
    for name, ok in check_result(result, stations, districts, params):
        print("  ", "PASS" if ok else "FAIL", "-", name)
    return stations, districts, travel_time, params, result

if __name__ == "__main__":
    run_self_test()
    run_base_case()