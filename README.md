# FireOpt AI

**AI-Driven Emergency Resource Allocation & MILP Optimization System**

Building an end-to-end decision-support system — combining machine learning risk prediction with mixed-integer linear programming to optimize fire station activation and emergency fleet dispatching.

🎓 BAS212 – Operations Research · Faculty of Computers and Artificial Intelligence, Sphinx University

---

## Overview

Emergency response planning requires balancing fixed station operating costs, rapid response times for high-risk neighborhoods, and strict vehicle and crew capacities. **FireOpt AI** models this problem across **6 candidate fire stations**, **15 city districts**, and **2 resource types** (fire trucks and rescue teams).

The system bridges predictive analytics and mathematical optimization: a machine learning pipeline predicts normalized district risk scores from urban and demographic features, feeding directly into a Mixed-Integer Linear Programming (MILP) solver and a multi-page interactive decision dashboard.

---

## Core Architecture

**Optimization & Operations Research**
Mixed-Integer Linear Programming (MILP) · PuLP · CBC Branch-and-Bound · LP Relaxation & Integrality Gap Analysis · Sensitivity & Outage Stress-Testing

**AI & Data Pipeline**
Risk Score Prediction · Feature Importance Analysis · Population-Weighted Demand Modeling · Pandas · NumPy

**Application & Visualization**
Streamlit Multi-Page Dashboard · Interactive Geospatial Maps · Plotly / Matplotlib · Pytest Unit Testing

---

## Mathematical Formulation

The model minimizes total risk-weighted system cost across candidate stations $I$, districts $J$, and resource types $K$:

$$\min Z = \sum_{i \in I} f_i y_i + \alpha \sum_{i \in I} \sum_{j \in J} r_j t_{ij} x_{ij} + \sum_{k \in K} \sum_{j \in J} P_k r_j u_{jk} + Q \sum_{j \in H} r_j v_j$$

**Decision Variables**
- $y_i \in \{0, 1\}$ — Station activation decision ($1$ if station $i$ is opened, $0$ otherwise)
- $x_{ij} \in \{0, 1\}$ — Assignment link ($1$ if station $i$ serves district $j$, $0$ otherwise)
- $w_{ijk} \in \mathbb{Z}_{\ge 0}$ — Integer units of resource $k$ dispatched from station $i$ to district $j$
- $u_{jk} \ge 0$ — Uncovered demand (shortage) of resource $k$ in district $j$
- $v_j \ge 0$ — Response-time delay beyond target $T_{\max}$ for high-risk districts ($j \in H$, where $r_j \ge \theta$)

**Key Modeling Choices**
- **Multi-Station Coverage ($1 \le \sum_i x_{ij} \le L$, $L = 2$):** Prevents artificial shortages when a single nearby station lacks sufficient capacity to serve a high-demand district alone
- **Risk-Prioritized Shortage Allocation ($P_k \ge 10 \max_i f_i$):** Ensures shortages occur only as a last resort and fall on the lowest-risk districts first, explicitly flagging gaps for external mutual aid
- **Soft High-Risk Response Target ($T_{\max}$):** Guarantees problem feasibility under extreme stress while penalizing delays in critical zones ($r_j \ge \theta$)

---

## Engineering Highlights

### 🚒 FireOpt AI — Decision-Support & Optimization Platform
`Fall 2026` · *Associated with Sphinx University (FCAI)*

- Designed a decoupled optimization engine (`solver.py`) exposing a unified `solve()` interface that dynamically handles station outages, fleet multipliers, risk overrides, and demand surges without altering core MILP equations
- Built an AI risk-scoring pipeline (`ai_model/`) that predicts district risk scores $r_j \in [0, 1]$ and translates risk and population density into discrete truck and rescue-team demands
- Implemented an automated scenario and sensitivity engine (`analysis/scenarios.py`) that ranks station criticality, identifies fleet bottlenecks, and exports comparative KPI tables and high-resolution charts
- Developed a multi-page Streamlit dashboard (`app.py`) featuring live dispatch maps, cost-breakdown analytics, and side-by-side scenario comparisons
- Validated solver correctness against analytical worked examples, LP relaxation lower bounds, and automated `pytest` verification suites

**Stack:** Python · PuLP · CBC Solver · Streamlit · Pandas · Matplotlib · Pytest

---

## Scenario & Stress-Testing Suite

- **Base Case:** Baseline urban demand, station capacities, and fleet limits
- **Fleet Expansion (+20% Trucks / +20% Rescue Teams):** Isolates the primary bottleneck resource reducing total system cost
- **Station Outage Analysis:** Iteratively disables each active station to rank infrastructure criticality and evaluate backup rerouting
- **High-Risk Surge:** Dynamically recalculates resource demand when risk scores spike in densely populated districts
- **Simultaneous Incidents & Worst-Case Stress:** Simulates concurrent multi-district emergencies combined with critical station downtime
- **Resource Sensitivity Sweep (+10% to +30%):** Determines the minimum fleet expansion required to eliminate uncovered demand

---

## Project Structure

```text
fireopt-ai/
├── ai_model/          # Risk prediction model, notebook, and training history
├── analysis/          # Scenario stress-testing, sensitivity analysis, and charts
├── data/              # Stations, districts, travel times, and model parameters
├── docs/              # Mathematical formulation specification (DOCX / PDF)
├── pages/             # Streamlit pages (Live Dashboard, Scenarios, Data & AI)
├── tests/             # Pytest unit and verification tests
├── ui/                # Reusable map, chart, state, and theme components
├── app.py             # Streamlit application entry point
├── core.py            # Core data-to-solver orchestration layer
├── solver.py          # MILP formulation, CBC solver, and analytical self-tests
└── requirements.txt   # Python dependencies
```

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/ahusseindev/fireopt-ai.git
cd fireopt-ai

# Install dependencies
pip install -r requirements.txt

# Run the interactive dashboard
streamlit run app.py

# Run solver self-tests & unit tests
python solver.py
pytest

```

---

## Academic Context

- **Course:** BAS212 – Operations Research
- **Supervisor:** Dr. Amira Allam
- **Institution:** Faculty of Computers and Artificial Intelligence, Sphinx University