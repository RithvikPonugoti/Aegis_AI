import sys
import statistics
from pathlib import Path

import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from database import engine

RUNS = 10

spatial_query = """
SELECT COUNT(*)
FROM aegis.earthquakes
WHERE ST_DWithin(
    geom::geography,
    ST_SetSRID(
        ST_MakePoint(78.4867, 17.3850), 4326
    )::geography,
    500000
)
"""

magnitude_query = """
SELECT COUNT(*)
FROM aegis.earthquakes
WHERE magnitude >= 7
"""

raw_grid_query = """
SELECT
    FLOOR(latitude / 5)::integer * 5 AS latitude_grid,
    FLOOR(longitude / 5)::integer * 5 AS longitude_grid,
    COUNT(*) AS earthquake_count,
    ROUND(AVG(magnitude)::numeric, 3) AS average_magnitude,
    MAX(magnitude) AS maximum_magnitude,
    ROUND(AVG(depth_km)::numeric, 2) AS average_depth,
    COUNT(*) FILTER (
        WHERE magnitude >= 6
    ) AS strong_earthquakes
FROM aegis.earthquakes
GROUP BY 1, 2
ORDER BY earthquake_count DESC
LIMIT 10
"""

materialized_query = """
SELECT *
FROM aegis.mv_seismic_grid
ORDER BY earthquake_count DESC
LIMIT 10
"""

def benchmark(conn, name, query, indexes=True):

    setting = "on" if indexes else "off"

    conn.execute(text(
        f"SET LOCAL enable_indexscan = {setting}"
    ))

    conn.execute(text(
        f"SET LOCAL enable_bitmapscan = {setting}"
    ))

    conn.execute(text(
        f"SET LOCAL enable_indexonlyscan = {setting}"
    ))

    statement = text(
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + query
    )

    conn.execute(statement).scalar()

    times = []
    plan = None

    for _ in range(RUNS):
        result = conn.execute(statement).scalar()[0]
        times.append(result["Execution Time"])
        plan = result

    print(f"\n{name}")
    print(f"Average: {statistics.mean(times):.3f} ms")
    print(f"Median:  {statistics.median(times):.3f} ms")
    print(f"Minimum: {min(times):.3f} ms")
    print(f"Maximum: {max(times):.3f} ms")

    return {
        "benchmark": name,
        "runs": RUNS,
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times)
    }, plan


results = []
plans = {}

cases = [
    ("Spatial - Without Index Scans", spatial_query, False),
    ("Spatial - With Index Scans", spatial_query, True),
    ("Magnitude - Without Index Scans", magnitude_query, False),
    ("Magnitude - With Index Scans", magnitude_query, True),
    ("Raw Grid Aggregation", raw_grid_query, True),
    ("Materialized Grid", materialized_query, True)
]

print("=" * 65)
print("AEGIS AI - DATABASE PERFORMANCE BENCHMARK")
print("=" * 65)

with engine.begin() as conn:

    conn.execute(text("SET LOCAL jit = off"))

    for name, query, indexes in cases:
        result, plan = benchmark(
            conn, name, query, indexes
        )
        results.append(result)
        plans[name] = plan

df = pd.DataFrame(results)

comparisons = [
    ("Spatial Query", 0, 1),
    ("Magnitude Query", 2, 3),
    ("Materialized View", 4, 5)
]

speedups = []

print("\n" + "=" * 65)
print("PERFORMANCE IMPROVEMENTS")
print("=" * 65)

for name, before, after in comparisons:

    baseline = results[before]["median_ms"]
    optimized = results[after]["median_ms"]

    speedup = baseline / optimized
    reduction = (1 - optimized / baseline) * 100

    speedups.append({
        "comparison": name,
        "baseline_ms": baseline,
        "optimized_ms": optimized,
        "speedup": speedup,
        "time_reduction_pct": reduction
    })

    print(f"\n{name}")
    print(f"Baseline:  {baseline:.3f} ms")
    print(f"Optimized: {optimized:.3f} ms")
    print(f"Speedup:   {speedup:.2f}x")
    print(f"Reduction: {reduction:.2f}%")

import json

reports = ROOT / "reports"
reports.mkdir(exist_ok=True)

df.to_csv(
    reports / "database_benchmarks.csv",
    index=False
)

pd.DataFrame(speedups).to_csv(
    reports / "database_speedups.csv",
    index=False
)

with open(reports / "database_query_plans.json", "w") as f:
    json.dump(plans, f, indent=2)

print("\nReports saved successfully.")

print("=" * 65)
print("DATABASE BENCHMARK COMPLETE")
print("=" * 65)
