import time
from pathlib import Path

import numpy as np
import pandas as pd
import folium

from ortools.linear_solver import pywraplp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures/optimization"
FIGURES.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
RADIUS = 6371.0088

plt.style.use("dark_background")
plt.rcParams.update({
    "figure.facecolor": "#0B1120",
    "axes.facecolor": "#111827",
    "font.size": 11
})


def distance(lat1, lon1, lat2, lon2):

    lat1, lon1, lat2, lon2 = np.radians(
        [lat1, lon1, lat2, lon2]
    )

    a = (
        np.sin((lat2-lat1)/2)**2 +
        np.cos(lat1)*np.cos(lat2) *
        np.sin((lon2-lon1)/2)**2
    )

    return float(
        2 * RADIUS * np.arcsin(
            np.sqrt(np.clip(a, 0, 1))
        )
    )


def save(name):

    plt.tight_layout()
    plt.savefig(
        FIGURES / name,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Generated: {name}")


# ==========================================================
# STEP 1: SYNTHETIC DISASTER SCENARIO
# ==========================================================

print("=" * 65)
print("AEGIS AI - EMERGENCY RESPONSE OPTIMIZATION")
print("=" * 65)

hubs = pd.DataFrame([
    ("Hub A", 17.3850, 78.4867, 1200),
    ("Hub B", 16.5062, 80.6480, 900),
    ("Hub C", 18.6725, 78.0941, 800),
    ("Hub D", 17.9689, 79.5941, 1000),
    ("Hub E", 16.7488, 78.0035, 600)
], columns=[
    "hub", "latitude", "longitude", "capacity"
])

zones = pd.DataFrame([
    ("Zone A", 17.4400, 78.3900, 850, 5),
    ("Zone B", 17.5000, 78.5500, 700, 4),
    ("Zone C", 17.2500, 78.6500, 500, 3),
    ("Zone D", 17.9500, 79.6000, 950, 5),
    ("Zone E", 18.1000, 79.3000, 450, 2),
    ("Zone F", 16.5500, 80.6000, 600, 4),
    ("Zone G", 16.7500, 79.2500, 400, 3),
    ("Zone H", 18.6500, 78.1000, 650, 5),
    ("Zone I", 17.1000, 78.1000, 350, 2),
    ("Zone J", 16.8500, 78.5000, 550, 4)
], columns=[
    "zone", "latitude", "longitude",
    "demand", "priority"
])

hubs.to_csv(
    REPORTS / "response_supply_centers.csv",
    index=False
)

zones.to_csv(
    REPORTS / "response_affected_zones.csv",
    index=False
)

print("\nSYNTHETIC SCENARIO")
print(f"Supply centers: {len(hubs)}")
print(f"Affected zones: {len(zones)}")
print(f"Available supplies: {hubs['capacity'].sum():,}")
print(f"Total demand: {zones['demand'].sum():,}")


# ==========================================================
# STEP 2: TRANSPORTATION DISTANCE MATRIX
# ==========================================================

distances = np.zeros(
    (len(hubs), len(zones))
)

for i, hub in hubs.iterrows():

    for j, zone in zones.iterrows():

        distances[i, j] = distance(
            hub.latitude,
            hub.longitude,
            zone.latitude,
            zone.longitude
        )

pd.DataFrame(
    distances,
    index=hubs["hub"],
    columns=zones["zone"]
).to_csv(
    REPORTS / "response_distance_matrix.csv"
)


# ==========================================================
# STEP 3: GREEDY BASELINE
# ==========================================================

def greedy_allocation(capacities, demands):

    remaining_supply = capacities.copy()
    remaining_demand = demands.copy()

    allocation = np.zeros(
        distances.shape,
        dtype=int
    )

    pairs = sorted(
        [
            (distances[i, j], i, j)
            for i in range(len(hubs))
            for j in range(len(zones))
        ]
    )

    for _, i, j in pairs:

        units = min(
            remaining_supply[i],
            remaining_demand[j]
        )

        allocation[i, j] = units
        remaining_supply[i] -= units
        remaining_demand[j] -= units

    return allocation


# ==========================================================
# STEP 4: OR-TOOLS OPTIMIZATION
# ==========================================================

def optimize(capacities, demands, priorities):

    solver = pywraplp.Solver.CreateSolver("SCIP")

    if solver is None:
        solver = pywraplp.Solver.CreateSolver("CBC")

    if solver is None:
        raise RuntimeError("No integer solver available")

    solver.SetTimeLimit(30000)

    shipments = {}

    for i in range(len(hubs)):

        for j in range(len(zones)):

            shipments[i, j] = solver.IntVar(
                0,
                int(min(capacities[i], demands[j])),
                f"shipment_{i}_{j}"
            )

    unmet = {
        j: solver.IntVar(
            0,
            int(demands[j]),
            f"unmet_{j}"
        )
        for j in range(len(zones))
    }

    for i in range(len(hubs)):

        solver.Add(
            sum(
                shipments[i, j]
                for j in range(len(zones))
            ) <= int(capacities[i])
        )

    for j in range(len(zones)):

        solver.Add(
            sum(
                shipments[i, j]
                for i in range(len(hubs))
            ) + unmet[j] == int(demands[j])
        )

    weighted_shortage = sum(
        int(priorities[j]) * unmet[j]
        for j in range(len(zones))
    )

    # First minimize priority-weighted unmet demand.

    solver.Minimize(weighted_shortage)

    status = solver.Solve()

    if status != pywraplp.Solver.OPTIMAL:
        raise RuntimeError(
            f"Shortage optimization failed: {status}"
        )

    minimum_shortage = round(
        solver.Objective().Value()
    )

    solver.Add(
        weighted_shortage == minimum_shortage
    )

    # Then minimize transportation cost without
    # worsening the optimal weighted shortage.

    transportation = sum(
        float(distances[i, j]) * shipments[i, j]
        for i in range(len(hubs))
        for j in range(len(zones))
    )

    solver.Minimize(transportation)

    status = solver.Solve()

    if status != pywraplp.Solver.OPTIMAL:
        raise RuntimeError(
            f"Transportation optimization failed: {status}"
        )

    allocation = np.zeros(
        distances.shape,
        dtype=int
    )

    for i in range(len(hubs)):

        for j in range(len(zones)):

            allocation[i, j] = round(
                shipments[i, j].solution_value()
            )

    return allocation


# ==========================================================
# STEP 5: BASELINE COMPARISON
# ==========================================================

capacities = hubs["capacity"].to_numpy(dtype=int)
demands = zones["demand"].to_numpy(dtype=int)
priorities = zones["priority"].to_numpy(dtype=int)

baseline = greedy_allocation(
    capacities,
    demands
)

optimized = optimize(
    capacities,
    demands,
    priorities
)


def metrics(name, allocation, demands):

    delivered = allocation.sum(axis=0)
    shortage = demands - delivered

    return {
        "method": name,
        "allocated_units": int(allocation.sum()),
        "unmet_demand": int(shortage.sum()),
        "coverage_pct": float(
            allocation.sum()/demands.sum()*100
        ),
        "weighted_unmet_demand": int(
            np.dot(shortage, priorities)
        ),
        "transport_unit_km": float(
            (allocation * distances).sum()
        ),
        "priority_5_coverage_pct": float(
            delivered[priorities == 5].sum() /
            demands[priorities == 5].sum()*100
        )
    }


comparison = pd.DataFrame([
    metrics("Greedy baseline", baseline, demands),
    metrics("OR-Tools optimized", optimized, demands)
])

comparison.to_csv(
    REPORTS / "optimization_comparison.csv",
    index=False
)

print("\nOPTIMIZATION COMPARISON")
print(comparison.round(2).to_string(index=False))

baseline_shortage = comparison.iloc[0][
    "weighted_unmet_demand"
]

optimized_shortage = comparison.iloc[1][
    "weighted_unmet_demand"
]

improvement = (
    (baseline_shortage - optimized_shortage) /
    baseline_shortage * 100
    if baseline_shortage else 0
)

print(
    f"\nWeighted shortage reduction: "
    f"{improvement:.2f}%"
)


# ==========================================================
# STEP 6: RESOURCE ALLOCATION REPORTS
# ==========================================================

allocations = []

for i, hub in hubs.iterrows():

    for j, zone in zones.iterrows():

        units = int(optimized[i, j])

        if units > 0:

            allocations.append({
                "supply_center": hub["hub"],
                "affected_zone": zone["zone"],
                "allocated_units": units,
                "distance_km": round(
                    distances[i, j], 2
                ),
                "priority": int(zone["priority"]),
                "transport_unit_km": round(
                    units * distances[i, j], 2
                )
            })

allocation_df = pd.DataFrame(allocations)

allocation_df.to_csv(
    REPORTS / "optimized_resource_allocation.csv",
    index=False
)

zone_report = zones.copy()

zone_report["baseline_allocated"] = (
    baseline.sum(axis=0)
)

zone_report["optimized_allocated"] = (
    optimized.sum(axis=0)
)

zone_report["unmet_demand"] = (
    demands - optimized.sum(axis=0)
)

zone_report["coverage_pct"] = (
    zone_report["optimized_allocated"] /
    zone_report["demand"] * 100
)

zone_report.to_csv(
    REPORTS / "zone_response_statistics.csv",
    index=False
)

hub_report = hubs.copy()

hub_report["allocated_units"] = (
    optimized.sum(axis=1)
)

hub_report["remaining_capacity"] = (
    capacities - optimized.sum(axis=1)
)

hub_report["utilization_pct"] = (
    hub_report["allocated_units"] /
    hub_report["capacity"] * 100
)

hub_report.to_csv(
    REPORTS / "supply_center_utilization.csv",
    index=False
)


# ==========================================================
# STEP 7: SCENARIO SENSITIVITY ANALYSIS
# ==========================================================

scenario_results = []

for factor in [0.50, 0.75, 1.00, 1.25, 1.50]:

    adjusted_capacity = np.floor(
        capacities * factor
    ).astype(int)

    solution = optimize(
        adjusted_capacity,
        demands,
        priorities
    )

    result = metrics(
        f"Supply {factor:.0%}",
        solution,
        demands
    )

    result["supply_multiplier"] = factor
    result["available_supply"] = int(
        adjusted_capacity.sum()
    )

    scenario_results.append(result)

scenarios = pd.DataFrame(scenario_results)

scenarios.to_csv(
    REPORTS / "optimization_sensitivity_analysis.csv",
    index=False
)

print("\nSUPPLY SENSITIVITY ANALYSIS")

print(
    scenarios[
        [
            "method", "available_supply",
            "coverage_pct", "weighted_unmet_demand"
        ]
    ].round(2).to_string(index=False)
)


# ==========================================================
# STEP 8: OPTIMIZATION VISUALIZATIONS
# ==========================================================

x = np.arange(len(zones))

plt.figure(figsize=(14, 7))

plt.bar(
    x-0.25,
    demands,
    width=0.25,
    color="#64748B",
    label="Demand"
)

plt.bar(
    x,
    baseline.sum(axis=0),
    width=0.25,
    color="#F97316",
    label="Greedy"
)

plt.bar(
    x+0.25,
    optimized.sum(axis=0),
    width=0.25,
    color="#38BDF8",
    label="Optimized"
)

plt.xticks(x, zones["zone"])
plt.ylabel("Supply units")
plt.title("AEGIS AI | Emergency Resource Allocation")
plt.legend()

save("01_resource_allocation.png")


plt.figure(figsize=(11, 7))

plt.bar(
    comparison["method"],
    comparison["weighted_unmet_demand"],
    color=["#F97316", "#2DD4BF"]
)

plt.ylabel("Priority-weighted unmet demand")
plt.title("AEGIS AI | Optimization Performance")

save("02_optimization_comparison.png")


plt.figure(figsize=(11, 7))

plt.bar(
    hubs["hub"],
    hub_report["utilization_pct"],
    color="#38BDF8"
)

plt.ylim(0, 105)
plt.ylabel("Capacity utilization (%)")
plt.title("AEGIS AI | Supply Center Utilization")

save("03_supply_utilization.png")


plt.figure(figsize=(11, 7))

plt.plot(
    scenarios["available_supply"],
    scenarios["coverage_pct"],
    marker="o",
    linewidth=2.5,
    color="#2DD4BF"
)

plt.xlabel("Available supply units")
plt.ylabel("Demand coverage (%)")
plt.title("AEGIS AI | Supply Sensitivity Analysis")
plt.ylim(0, 105)

save("04_scenario_sensitivity.png")


plt.figure(figsize=(13, 7))

plt.imshow(
    optimized,
    cmap="Blues",
    aspect="auto"
)

plt.colorbar(label="Allocated supply units")

plt.xticks(
    range(len(zones)),
    zones["zone"]
)

plt.yticks(
    range(len(hubs)),
    hubs["hub"]
)

for i in range(len(hubs)):

    for j in range(len(zones)):

        if optimized[i, j] > 0:

            plt.text(
                j, i,
                optimized[i, j],
                ha="center",
                va="center",
                color="#F97316",
                fontweight="bold"
            )

plt.title("AEGIS AI | Optimized Allocation Matrix")

save("05_allocation_matrix.png")


# ==========================================================
# STEP 9: INTERACTIVE ALLOCATION MAP
# ==========================================================

response_map = folium.Map(
    location=[17.5, 79],
    zoom_start=7,
    tiles="OpenStreetMap"
)

for row in hub_report.itertuples():

    folium.Marker(
        location=[row.latitude, row.longitude],
        tooltip=f"Simulated {row.hub}",
        popup=(
            f"Capacity: {row.capacity}<br>"
            f"Allocated: {row.allocated_units}<br>"
            f"Utilization: {row.utilization_pct:.1f}%"
        ),
        icon=folium.Icon(
            color="blue",
            icon="home"
        )
    ).add_to(response_map)

for row in zone_report.itertuples():

    folium.CircleMarker(
        location=[row.latitude, row.longitude],
        radius=6 + row.priority,
        color=(
            "green" if row.unmet_demand == 0
            else "red"
        ),
        fill=True,
        fill_opacity=0.8,
        tooltip=f"Simulated {row.zone}",
        popup=(
            f"Demand: {row.demand}<br>"
            f"Allocated: {row.optimized_allocated}<br>"
            f"Unmet: {row.unmet_demand}<br>"
            f"Priority: {row.priority}"
        )
    ).add_to(response_map)

for i, hub in hubs.iterrows():

    for j, zone in zones.iterrows():

        if optimized[i, j] > 0:

            folium.PolyLine(
                [
                    [hub.latitude, hub.longitude],
                    [zone.latitude, zone.longitude]
                ],
                color="#2563EB",
                weight=1 + optimized[i, j]/200,
                opacity=0.65,
                tooltip=(
                    f"Simulated shipment: "
                    f"{optimized[i, j]} units"
                )
            ).add_to(response_map)

response_map.save(
    str(FIGURES / "emergency_response_map.html")
)

print("Generated: emergency_response_map.html")


# ==========================================================
# STEP 10: AUTOMATED VALIDATION
# ==========================================================

checks = {
    "Nonnegative allocations":
        (optimized >= 0).all(),

    "Integer allocations":
        np.equal(optimized, np.floor(optimized)).all(),

    "Supply capacity respected":
        (optimized.sum(axis=1) <= capacities).all(),

    "Demand limits respected":
        (optimized.sum(axis=0) <= demands).all(),

    "Supply conservation":
        optimized.sum() +
        hub_report["remaining_capacity"].sum()
        == capacities.sum(),

    "Demand conservation":
        optimized.sum() +
        zone_report["unmet_demand"].sum()
        == demands.sum(),

    "Weighted shortage no worse than baseline":
        optimized_shortage <= baseline_shortage,

    "Maximum possible total coverage":
        optimized.sum() ==
        min(capacities.sum(), demands.sum()),

    "Sensitivity coverage monotonic":
        scenarios["coverage_pct"].is_monotonic_increasing,

    "Sensitivity shortage monotonic":
        scenarios["weighted_unmet_demand"].is_monotonic_decreasing,

    "Distance matrix finite":
        np.isfinite(distances).all(),

    "Allocation report conservation":
        allocation_df["allocated_units"].sum()
        == optimized.sum()
}

validation = pd.DataFrame([
    {"check": name, "passed": bool(value)}
    for name, value in checks.items()
])

validation.to_csv(
    REPORTS / "optimization_validation.csv",
    index=False
)

print("\nVALIDATION RESULTS")

for name, value in checks.items():

    print(
        f"{'PASS' if value else 'FAIL'}: {name}"
    )

assert validation["passed"].all()


# ==========================================================
# STEP 11: AUTOMATED RESEARCH REPORT
# ==========================================================

report = f"""# AEGIS AI - Emergency Response Optimization

## Objective

Simulate resource allocation under limited emergency supply.

## Synthetic Scenario

- Supply centers: {len(hubs)}
- Affected zones: {len(zones)}
- Available supply: {capacities.sum():,} units
- Total demand: {demands.sum():,} units

## Optimization Method

Google OR-Tools mixed-integer optimization.

The first objective minimizes priority-weighted unmet demand.
The second minimizes transportation unit-kilometres while
preserving the optimal first-stage objective.

## Results

- Allocated supplies: {optimized.sum():,}
- Demand coverage: {optimized.sum()/demands.sum()*100:.2f}%
- Unmet demand: {demands.sum()-optimized.sum():,}
- Weighted shortage reduction versus greedy: {improvement:.2f}%
- Validation: {validation["passed"].sum()}/{len(validation)}

## Limitations

- All supply capacities, affected zones, demand values and
  priorities are synthetic.
- Locations are illustrative, not verified emergency facilities.
- Distances are straight-line spherical distances.
- Map lines are allocation connections, not navigable routes.
- Road closures, traffic, travel times and infrastructure
  damage are not represented.
- Priority weights are illustrative assumptions.
- Machine learning scores are not used as estimates of casualties
  or actual emergency resource demand.
- The engine is not validated for real-world emergency deployment.

## Interactive Map

[Emergency response simulation](figures/optimization/emergency_response_map.html)

## Visualizations

"""

for path in sorted(FIGURES.glob("*.png")):

    report += (
        f"![{path.stem}]"
        f"(figures/optimization/{path.name})\n\n"
    )

(REPORTS / "OPTIMIZATION_REPORT.md").write_text(
    report,
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("PHASE 7 - FINAL SUMMARY")
print("=" * 65)

print(f"Supply centers: {len(hubs)}")
print(f"Affected zones: {len(zones)}")
print(f"Total supply: {capacities.sum():,}")
print(f"Total demand: {demands.sum():,}")
print(f"Optimized allocation: {optimized.sum():,}")
print(f"Unmet demand: {demands.sum()-optimized.sum():,}")
print(f"Demand coverage: {optimized.sum()/demands.sum()*100:.2f}%")
print(f"Weighted shortage reduction: {improvement:.2f}%")
print(f"Scenarios evaluated: {len(scenarios)}")
print(f"Validation checks: {validation['passed'].sum()}/{len(validation)}")
print(f"Execution time: {time.perf_counter()-START:.2f} seconds")
print("PHASE 7 COMPLETE")
print("=" * 65)
