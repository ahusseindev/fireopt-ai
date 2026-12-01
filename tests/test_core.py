"""Tests for the dashboard back-end glue (core.py) on top of the team's solver.py."""
import pytest

import core
import solver

TOL = 1e-6


@pytest.fixture(scope="module")
def inp():
    return core.get_inputs()


@pytest.fixture(scope="module")
def base(inp):
    return core.run_solve(inp)


def test_solver_worked_example_from_the_model_document():
    solver.run_self_test()          # asserts Z = 29.7 and Z = 104.5 (station B closed)


def test_inputs_have_expected_size(inp):
    stations, districts, tt, params = inp
    assert len(stations) == 6 and len(districts) == 15 and len(tt) == 6 * 15
    assert set(params) >= {"N_trucks", "N_teams", "alpha", "L", "theta", "T_max", "Q", "P_trucks", "P_teams"}
    assert all(0 <= d["risk_score"] <= 1 for d in districts.values())


def test_base_case_is_optimal_and_consistent(inp, base):
    assert core.is_ok(base) and base["Z"] > 0
    assert all(ok for _, ok in core.model_checks(base, inp))
    assert base["lp_relaxation_Z"] <= base["Z"] + TOL            # LP bound is a lower bound
    assert sum(base["cost_breakdown"].values()) == pytest.approx(base["Z"], abs=0.1)


def test_penalty_rule_p_at_least_10x_max_fixed_cost(inp):
    stations, _, _, params = inp
    need = 10 * max(s["fixed_cost"] for s in stations.values())
    assert params["P_trucks"] >= need and params["P_teams"] >= need


def test_build_kwargs_maps_to_solve_parameters(inp):
    p = core.default_params(inp)
    assert core.build_kwargs(core.BASE, p, inp)[0] == {}
    assert core.build_kwargs(core.TRUCKS, p, inp)[0] == {"truck_mult": pytest.approx(1.2)}
    assert core.build_kwargs(core.TEAMS, p, inp)[0] == {"team_mult": pytest.approx(1.2)}
    assert core.build_kwargs(core.OUTAGE, p, inp, "S3")[0] == {"disabled_stations": ["S3"]}
    assert core.build_kwargs(core.OUTAGE, {**p, "p_outage": "S5"}, inp, "S3")[0] == {"disabled_stations": ["S5"]}
    kw = core.build_kwargs(core.RISK, p, inp)[0]
    assert set(kw["risk_overrides"]) == set(p["p_risk_districts"]) and all(v == 0.9 for v in kw["risk_overrides"].values())
    kw = core.build_kwargs(core.INCIDENTS, p, inp)[0]["demand_overrides"]
    d = inp[1]
    for j in p["p_inc_districts"]:
        assert kw[j] == {"demand_trucks": d[j]["demand_trucks"] + 3, "demand_teams": d[j]["demand_teams"] + 2}
    assert core.build_kwargs(core.CUSTOM, {**p, "c_truck_mult": 1.5, "c_disabled": ["S2"]}, inp)[0] == \
        {"truck_mult": 1.5, "disabled_stations": ["S2"]}


def test_every_scenario_solves_and_passes_checks(inp):
    p = core.default_params(inp)
    for key in core.FIVE:
        kw, _ = core.build_kwargs(key, p, inp, "S3")
        res = core.run_solve(inp, kw)
        assert core.is_ok(res), key
        assert all(ok for _, ok in core.model_checks(res, inp, kw)), key


def test_more_resources_never_increase_cost(inp, base):
    for kw in (dict(truck_mult=1.2), dict(team_mult=1.2)):
        assert core.run_solve(inp, kw)["Z"] <= base["Z"] + TOL


def test_closing_a_station_never_lowers_cost(inp, base):
    for sid in base["open_stations"]:
        r = core.run_solve(inp, dict(disabled_stations=[sid]))
        assert r["Z"] >= base["Z"] - TOL
        row = next(s for s in r["stations_summary"] if s["station_id"] == sid)
        assert not row["is_open"] and row["trucks_dispatched"] == 0


def test_large_capacity_and_fleet_remove_all_shortage(inp):
    r = core.run_solve(inp, dict(truck_mult=10, team_mult=10))
    assert core.shortage_totals(r) == (0, 0)


def test_higher_risk_and_incidents_raise_cost(inp, base):
    p = core.default_params(inp)
    for key in (core.RISK, core.INCIDENTS):
        kw, _ = core.build_kwargs(key, p, inp)
        assert core.run_solve(inp, kw)["Z"] > base["Z"]


def test_most_sensitive_station_is_the_argmax(inp, base):
    sid, df = core.most_sensitive_station(inp, base)
    assert sid in base["open_stations"]
    assert df.sort_values("Z", ascending=False).iloc[0].station_id == sid
    assert (df.delta_Z >= -TOL).all()


def test_metrics_and_deltas(inp, base):
    rows = [core.extract_metrics("base", base), core.extract_metrics("t", core.run_solve(inp, dict(truck_mult=1.2)))]
    import pandas as pd
    df = core.add_deltas(pd.DataFrame(rows))
    assert df.iloc[0]["Total_Z_Δ%"] == 0 and df.iloc[1]["Total_Z_Δ%"] < 0
    k = core.kpis(base)
    assert k["open_count"] == len(base["open_stations"]) and k["shortage_total"] == pytest.approx(sum(core.shortage_totals(base)))


def test_error_paths_do_not_raise(inp):
    r = core.run_solve(inp, dict(disabled_stations=list(inp[0])))      # nothing can serve C1
    assert not core.is_ok(r) and "status" in r
    r = core.run_solve(inp, dict(disabled_stations=["S99"]))           # unknown station
    assert r["status"] == "Error" and "S99" in r["error"]
    assert core.kpis(r) == {} and core.extract_metrics("x", r)["Scenario"] == "x"
