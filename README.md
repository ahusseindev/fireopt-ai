# 🔥 FireOpt AI — Control Center (Greater Cairo)

A Streamlit dashboard built on top of the team's `solver.py`. The dashboard does **no optimization itself**:
every number, map layer and chart comes from `solver.solve(...)` and updates live when you change a scenario.

> ⚠️ **Data notice.** District populations come from CAPMAS figures, but the AI risk model is trained on **simulated**
> fire records, coordinates are approximate, travel times are estimates and fleet/cost/capacity values are team
> assumptions (see `data/data_sources.csv` and the *Data & AI Risk* page). This is a planning tool, not a real-time
> dispatch system.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
pytest                      # back-end tests
```

## How it uses the solver

```python
from solver import load_inputs, solve          # solver.py is the team's file, used unchanged
inputs = load_inputs("data/stations.csv", "data/districts.csv", "data/travel_time.csv", "data/params.json")
result = solve(*inputs, truck_mult=1.2)         # one call per dropdown/slider change
```

| Dashboard control | `solve()` argument |
|---|---|
| 1 · Trucks +20 % (slider) | `truck_mult=1.2` |
| 2 · Rescue teams +20 % (slider) | `team_mult=1.2` |
| 3 · Station out of service (dropdown, or *Auto – most sensitive*) | `disabled_stations=["S3"]` |
| 4 · Higher risk (districts + new risk score) | `risk_overrides={"D01": 0.9, ...}` (demand recomputed by the solver) |
| 5 · Simultaneous incidents (districts + extra trucks/teams) | `demand_overrides={"D09": {"demand_trucks": 6, "demand_teams": 5}, ...}` |
| ★ Custom | any combination of the above |

Returned keys used: `Z`, `open_stations`, `shortages`, `cost_breakdown`, `stations_summary`, `districts_summary`,
`assignments`, `lp_relaxation_Z`, `integrality_gap`.

## Pages

* **Control Center** — scenario dropdown + parameter widgets; KPI cards (total cost Z, open stations, total shortage,
  avg. travel time, high-risk delay) with change vs. base; Folium map (open / closed / out-of-service stations,
  districts coloured by risk, red outline = shortage, supply lines from `assignments`); cost-breakdown charts,
  dispatch per station, shortages, risk; tables (allocation, shortage, districts, stations); C1–C7 consistency checks.
* **Scenario Comparison** — base + the five scenarios solved together, comparison table with Δ %, CSV download,
  charts, outage sensitivity of every open station, and key observations computed from the numbers.
* **Data & AI Risk** — parameters, stations, district features/risk scores, feature-importance chart, data provenance.

Scenario parameters are shared between pages (set them on the Control Center). Defaults: +20 % trucks/teams; outage of the
most sensitive station; risk 0.90 in the 3 densest districts (D01, D05, D04); incidents in the 3 highest-risk districts
(D09, D04, D05) demanding +3 trucks and +2 teams each. Results are cached per parameter set, so revisiting a scenario is instant.

## Results with the default scenario settings (solved with HiGHS, see "Verification")

| Scenario | Z | Δ vs base | Open stations | Shortage (trucks / teams) |
|---|---|---|---|---|
| Base case | 60,543.7 | – | 5 (S2–S6; S1 closed) | 9 / 8 |
| Trucks +20 % | 36,995.6 | −38.9 % | 5 | 4 / 8 |
| Teams +20 % | 37,117.1 | −38.7 % | 5 | 9 / 3 |
| S3 out of service (most sensitive) | 61,003.7 | +0.8 % | 5 | 9 / 8 |
| Risk 0.90 in D01, D05, D04 | 132,370.1 | +118.6 % | 5 | 16 / 13 |
| Incidents in D09, D04, D05 | 154,121.1 | +154.6 % | 5 | 18 / 14 |

Reading: the fleet (75 % of demand) is the binding limit for **both** trucks and rescue teams; a station outage is
cheap in Z because the model reroutes, but raises high-risk delay; risk surges and simultaneous incidents are by far
the most damaging because the shortage penalty (P × risk) dominates Z.

## Structure

```
app.py                  entry point (st.navigation, 3 pages)
solver.py               the team's solver (unchanged): load_inputs, solve, check_result
core.py                 scenario -> solve() arguments, KPIs, comparison table, sensitivity (no Streamlit)
pages/                  live_dashboard.py · scenario_comparison.py · data_ai.py
ui/                     theme.py · state.py (cache + session state) · charts.py (Plotly) · maps.py (Folium)
data/                   stations.csv · districts.csv · travel_time.csv · params.json (+ features, sources, images)
tests/test_core.py      13 tests (worked example, scenario mapping, monotonicity, checks, error paths)
```

## Using different data

Replace the four files in `data/` (same columns as `docs` in the model document: `stations.csv`, `districts.csv`,
`travel_time.csv`, `params.json`). `solver.load_inputs` validates them (missing travel times, risk outside 0–1,
negative values, penalty rule P ≥ 10 × max fixed cost). The dashboard adapts to any number of stations/districts.

## Verification — what was and was not executed

The delivery environment had no network, so `pulp` (CBC), `streamlit`, `plotly`, `folium` and `pytest` were not installable.

* ✅ `solver.py` ran unchanged against a small PuLP-compatible stand-in backed by HiGHS: its self-test returns
  Z = 29.7 and 104.5 (the worked example of the model document), and all results above were produced this way.
  Solve time with HiGHS: about 0.2–0.5 s per scenario (MILP + LP bound), up to ≈1.2 s for the incidents scenario.
  **CBC timing was not measured** — please check the "< 1 s" requirement on your machine (cached repeats are instant).
* ✅ 13 tests pass under a minimal pytest-compatible runner (not real pytest).
* ✅ Every page's `render()` ran for all scenarios (and the all-stations-closed error path) against stubbed
  Streamlit/Plotly/Folium modules.
* ❌ Not executed: real CBC, `streamlit run app.py`, and real Plotly/Folium rendering. Run the app once before the demo.
