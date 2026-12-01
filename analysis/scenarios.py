import matplotlib
matplotlib.use("Agg")  # لضمان حفظ الرسوم البيانية بدون أخطاء في أي بيئة تشغيل
import matplotlib.pyplot as plt
import pandas as pd

from solver import load_inputs, solve, print_result


def extract_metrics(scenario_name, res, base_metrics=None):
    """
    استخراج مؤشرات الأداء وحساب نسب التغير (Delta %) مقارنة بالحالة الأساسية
    """
    if res["status"] != "Optimal":
        return {"Scenario": scenario_name, "Status": res["status"]}

    cb = res["cost_breakdown"]
    assignments = res["assignments"]
    avg_time = round(sum(a["travel_time"] for a in assignments) / len(assignments), 2) if assignments else 0.0
    total_delay = round(sum(d["delay_minutes"] for d in res["districts_summary"]), 2)
    short_trucks = round(sum(v["shortage_trucks"] for v in res["shortages"].values()), 2)
    short_teams = round(sum(v["shortage_teams"] for v in res["shortages"].values()), 2)

    row = {
        "Scenario": scenario_name,
        "Total_Z": res["Z"],
        "Delta_Z_%": 0.0,
        "Open_Stations_Count": len(res["open_stations"]),
        "Open_Stations": ", ".join(res["open_stations"]),
        "Fixed_Cost": cb["fixed_cost"],
        "Response_Time_Cost": cb["response_time_cost"],
        "Shortage_Penalty": cb["shortage_penalty"],
        "Delay_Penalty": cb["delay_penalty"],
        "Avg_Travel_Time_Min": avg_time,
        "Delta_Time_%": 0.0,
        "Total_HighRisk_Delay_Min": total_delay,
        "Shortage_Trucks": short_trucks,
        "Shortage_Teams": short_teams,
        "Integrality_Gap": res["integrality_gap"],
    }

    if base_metrics:
        base_z = base_metrics["Total_Z"]
        base_t = base_metrics["Avg_Travel_Time_Min"]
        row["Delta_Z_%"] = round(((res["Z"] - base_z) / base_z) * 100, 2) if base_z else 0.0
        row["Delta_Time_%"] = round(((avg_time - base_t) / base_t) * 100, 2) if base_t else 0.0

    return row


def run_station_outage_analysis(stations, districts, travel_time, params, base_res):
    """
    تجربة إغلاق كل محطة مفتوحة بالتبادل لتحديد المحطة الأكثر حساسية (Critical Station)
    """
    outage_rows = []
    outage_results = {}

    for st_id in base_res["open_stations"]:
        res = solve(stations, districts, travel_time, params, disabled_stations=[st_id])
        outage_results[st_id] = res
        if res["status"] == "Optimal":
            outage_rows.append({
                "Disabled_Station": st_id,
                "Station_Name": stations[st_id]["name"],
                "New_Total_Z": res["Z"],
                "Z_Increase": round(res["Z"] - base_res["Z"], 2),
                "Backup_Stations_Opened": ", ".join(res["open_stations"]),
                "Shortage_Trucks": sum(v["shortage_trucks"] for v in res["shortages"].values()),
                "Shortage_Teams": sum(v["shortage_teams"] for v in res["shortages"].values()),
            })

    outage_df = pd.DataFrame(outage_rows).sort_values("New_Total_Z", ascending=False)
    critical_station = outage_df.iloc[0]["Disabled_Station"]
    return critical_station, outage_results[critical_station], outage_df


def run_sensitivity_analysis(stations, districts, travel_time, params):
    """
    تحليل حساسية الموارد (10% و 20% و 30%) لتحديد عنق الزجاجة والحد الأدنى لتصفير العجز
    """
    sens_rows = []
    for mult in [1.0, 1.1, 1.2, 1.3]:
        pct = int(round((mult - 1.0) * 100))
        res_t = solve(stations, districts, travel_time, params, truck_mult=mult)
        res_m = solve(stations, districts, travel_time, params, team_mult=mult)

        sens_rows.append({
            "Increase_%": f"+{pct}%",
            "Trucks_Only_Z": res_t["Z"],
            "Trucks_Only_Shortage": sum(v["shortage_trucks"] + v["shortage_teams"] for v in res_t["shortages"].values()),
            "Teams_Only_Z": res_m["Z"],
            "Teams_Only_Shortage": sum(v["shortage_trucks"] + v["shortage_teams"] for v in res_m["shortages"].values()),
        })

    return pd.DataFrame(sens_rows)


def generate_charts(comparison_df):
    """
    توليد 3 رسوم بيانية احترافية جاهزة للتقرير والسلايدز
    """
    labels = comparison_df["Scenario"].tolist()
    x = range(len(labels))

    # 1. رسم مكونات التكلفة (Stacked Bar Chart)
    plt.figure(figsize=(11, 5.5))
    p1 = plt.bar(x, comparison_df["Fixed_Cost"], label="Fixed Station Cost", color="#2b5c8f")
    p2 = plt.bar(x, comparison_df["Response_Time_Cost"], bottom=comparison_df["Fixed_Cost"],
                 label="Response Time Cost", color="#4ea8de")
    bottom_3 = comparison_df["Fixed_Cost"] + comparison_df["Response_Time_Cost"]
    p3 = plt.bar(x, comparison_df["Shortage_Penalty"], bottom=bottom_3,
                 label="Shortage Penalty", color="#e63946")
    bottom_4 = bottom_3 + comparison_df["Shortage_Penalty"]
    p4 = plt.bar(x, comparison_df["Delay_Penalty"], bottom=bottom_4,
                 label="High-Risk Delay Penalty", color="#f4a261")

    plt.xticks(x, labels, rotation=20, ha="right")
    plt.ylabel("Objective Cost (Z)")
    plt.title("FireOpt AI: Total Cost Breakdown Across Scenarios")
    plt.legend()
    plt.tight_layout()
    plt.savefig("chart1_cost_breakdown.png", dpi=300)
    plt.close()

    # 2. رسم مقارنة العجز في الموارد (Grouped Bar Chart)
    plt.figure(figsize=(10, 5))
    width = 0.35
    plt.bar([i - width / 2 for i in x], comparison_df["Shortage_Trucks"], width=width,
            label="Uncovered Trucks", color="#d62828")
    plt.bar([i + width / 2 for i in x], comparison_df["Shortage_Teams"], width=width,
            label="Uncovered Rescue Teams", color="#f77f00")

    plt.xticks(x, labels, rotation=20, ha="right")
    plt.ylabel("Shortage Units")
    plt.title("FireOpt AI: Resource Shortages Requiring External Support")
    plt.legend()
    plt.tight_layout()
    plt.savefig("chart2_shortages.png", dpi=300)
    plt.close()

    # 3. رسم متوسط زمن الاستجابة (Bar Chart)
    plt.figure(figsize=(10, 5))
    bars = plt.bar(x, comparison_df["Avg_Travel_Time_Min"], color="#2a9d8f", width=0.5)
    plt.xticks(x, labels, rotation=20, ha="right")
    plt.ylabel("Minutes")
    plt.title("FireOpt AI: Average Travel Time Across Scenarios")
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.15, f"{yval}m", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig("chart3_response_time.png", dpi=300)
    plt.close()


def print_executive_summary(comparison_df, outage_df, sens_df):
    """
    طباعة التوصيات الإدارية النهائية لفريق التقرير والبرزنتيشن
    """
    base = comparison_df.iloc[0]
    trucks_scen = comparison_df.iloc[1]
    teams_scen = comparison_df.iloc[2]
    crit_st = outage_df.iloc[0]

    print("\n" + "=" * 70)
    print("EXECUTIVE RECOMMENDATIONS FOR REPORT & PRESENTATION")
    print("=" * 70)

    # 1. تحديد عنق الزجاجة
    if trucks_scen["Total_Z"] < teams_scen["Total_Z"]:
        bottleneck = "Fire Trucks (عربات الإطفاء)"
        saving = round(base["Total_Z"] - trucks_scen["Total_Z"], 2)
    elif teams_scen["Total_Z"] < trucks_scen["Total_Z"]:
        bottleneck = "Rescue Teams (فرق الإنقاذ)"
        saving = round(base["Total_Z"] - teams_scen["Total_Z"], 2)
    else:
        bottleneck = "Balanced / No Shortage in Base Case"
        saving = 0.0

    print(f"1. Primary Bottleneck Resource : {bottleneck} (Reduces Z by {saving} units at +20%)")
    print(f"2. Most Critical Station       : {crit_st['Disabled_Station']} ({crit_st['Station_Name']}) "
          f"-> Outage increases Z by +{crit_st['Z_Increase']}")
    print(f"3. Base Case Integrality Gap   : {base['Integrality_Gap']} (Proves MILP solution quality)")
    print("4. Generated Files             : scenarios_comparison.csv, station_outage_analysis.csv, "
          "sensitivity_analysis.csv, and 3 PNG charts.")


if __name__ == "__main__":
    # 1. تحميل البيانات
    stations, districts, travel_time, params = load_inputs(
        "stations.csv", "districts.csv", "travel_time.csv", "params.json"
    )

    # 2. تشغيل الحالة الأساسية
    base_res = solve(stations, districts, travel_time, params)
    base_metrics = extract_metrics("0. Base Case", base_res)

    # 3. تحليل تعطل المحطات لاختيار المحطة الأكثر حساسية تلقائياً
    critical_st_id, critical_outage_res, outage_df = run_station_outage_analysis(
        stations, districts, travel_time, params, base_res
    )

    # 4. اختيار المناطق تلقائياً للسيناريوهات 4 و 5 والسيناريو المركب
    # أعلى 3 مناطق كثافة سكانية لسيناريو ارتفاع الخطورة
    top_dense_districts = sorted(
        districts.keys(), key=lambda d: districts[d].get("population_density", 0), reverse=True
    )[:3]
    custom_risks = {
        d: round(min(1.0, max(0.85, districts[d]["risk_score"] + 0.25)), 2)
        for d in top_dense_districts
    }

    # أعلى 3 مناطق خطورة لسيناريو الحوادث المتزامنة
    top_risk_districts = sorted(
        districts.keys(), key=lambda d: districts[d]["risk_score"], reverse=True
    )[:3]
    custom_demands = {
        d: {
            "demand_trucks": districts[d]["demand_trucks"] + 3,
            "demand_teams": districts[d]["demand_teams"] + 2,
        }
        for d in top_risk_districts
    }

    # 5. تشغيل جميع السيناريوهات
    all_scenarios = {
        "0. Base Case": base_res,
        "1. Trucks +20%": solve(stations, districts, travel_time, params, truck_mult=1.2),
        "2. Rescue Teams +20%": solve(stations, districts, travel_time, params, team_mult=1.2),
        f"3. Outage ({critical_st_id})": critical_outage_res,
        "4. High Risk Surge": solve(stations, districts, travel_time, params, risk_overrides=custom_risks),
        "5. Simultaneous Incidents": solve(stations, districts, travel_time, params, demand_overrides=custom_demands),
        f"6. Worst-Case ({critical_st_id} + Surge)": solve(
            stations, districts, travel_time, params,
            disabled_stations=[critical_st_id],
            demand_overrides=custom_demands,
        ),
    }

    # 6. طباعة التفاصيل وتجميع الجداول
    summary_rows = []
    for name, res in all_scenarios.items():
        print_result(name, res)
        summary_rows.append(extract_metrics(name, res, base_metrics=base_metrics))

    comparison_df = pd.DataFrame(summary_rows)
    sensitivity_df = run_sensitivity_analysis(stations, districts, travel_time, params)

    print("\n" + "=" * 70)
    print("FINAL SCENARIO COMPARISON TABLE")
    print("=" * 70)
    print(comparison_df.to_string(index=False))

    print("\n" + "=" * 70)
    print("STATION CRITICALITY RANKING (OUTAGE ANALYSIS)")
    print("=" * 70)
    print(outage_df.to_string(index=False))

    print("\n" + "=" * 70)
    print("RESOURCE SENSITIVITY ANALYSIS (+10% to +30%)")
    print("=" * 70)
    print(sensitivity_df.to_string(index=False))

    # 7. حفظ جميع الملفات والرسوم البيانية
    comparison_df.to_csv("scenarios_comparison.csv", index=False)
    outage_df.to_csv("station_outage_analysis.csv", index=False)
    sensitivity_df.to_csv("sensitivity_analysis.csv", index=False)
    generate_charts(comparison_df)

    # 8. طباعة التوصيات الإدارية النهائية
    print_executive_summary(comparison_df, outage_df, sensitivity_df)