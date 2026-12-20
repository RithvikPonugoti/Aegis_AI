from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "reports/figures/eda"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    ROOT / "data/processed/earthquakes_features.csv",
    low_memory=False
)

df["time"] = pd.to_datetime(df["time"], utc=True)
df = df.sort_values("time")

plt.style.use("dark_background")

plt.rcParams.update({
    "figure.facecolor": "#0B1120",
    "axes.facecolor": "#111827",
    "axes.grid": True,
    "grid.alpha": 0.15,
    "font.size": 11
})


def save(name):
    plt.tight_layout()
    plt.savefig(
        OUTPUT / name,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Generated: {name}")


print("=" * 65)
print("AEGIS AI - TEMPORAL ANALYSIS")
print("=" * 65)


# 1. Annual earthquake activity

annual = df.groupby("year").agg(
    earthquake_count=("event_id", "count"),
    average_magnitude=("magnitude", "mean"),
    maximum_magnitude=("magnitude", "max"),
    average_depth=("depth_km", "mean")
)

annual["rolling_average_3y"] = (
    annual["earthquake_count"].rolling(3).mean()
)

annual["yoy_growth_pct"] = (
    annual["earthquake_count"].pct_change() * 100
)

plt.figure(figsize=(14, 7))

plt.plot(
    annual.index,
    annual["earthquake_count"],
    color="#38BDF8",
    marker="o",
    linewidth=2,
    label="Annual earthquake count"
)

plt.plot(
    annual.index,
    annual["rolling_average_3y"],
    color="#F97316",
    linewidth=2.5,
    linestyle="--",
    label="3-year rolling average"
)

plt.title("AEGIS AI | Annual Earthquake Activity",
          fontsize=16, fontweight="bold")
plt.xlabel("Year")
plt.ylabel("Earthquake count")
plt.legend()

save("07_annual_activity.png")


# 2. Monthly time series

monthly = df.set_index("time").resample("MS").agg(
    earthquake_count=("event_id", "count"),
    average_magnitude=("magnitude", "mean"),
    maximum_magnitude=("magnitude", "max")
)

monthly["rolling_average_12m"] = (
    monthly["earthquake_count"].rolling(12).mean()
)

plt.figure(figsize=(16, 7))

plt.plot(
    monthly.index,
    monthly["earthquake_count"],
    color="#38BDF8",
    alpha=0.5,
    linewidth=1,
    label="Monthly count"
)

plt.plot(
    monthly.index,
    monthly["rolling_average_12m"],
    color="#FACC15",
    linewidth=2.5,
    label="12-month rolling average"
)

plt.title("AEGIS AI | Monthly Earthquake Activity",
          fontsize=16, fontweight="bold")
plt.xlabel("Year")
plt.ylabel("Earthquake count")
plt.legend()

save("08_monthly_activity.png")


# 3. Year-month heatmap

heatmap = pd.crosstab(
    df["year"],
    df["month"]
).reindex(columns=range(1, 13), fill_value=0)

plt.figure(figsize=(14, 12))

sns.heatmap(
    heatmap,
    cmap="magma",
    linewidths=0.3,
    linecolor="#111827",
    cbar_kws={"label": "Earthquake count"}
)

plt.xticks(
    np.arange(12) + 0.5,
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
)

plt.title("AEGIS AI | Year-Month Seismic Activity",
          fontsize=16, fontweight="bold")
plt.xlabel("Month")
plt.ylabel("Year")

save("09_temporal_heatmap.png")


# 4. Monthly seasonal patterns

daily = df.set_index("time").resample("D").size()
seasonal = daily.groupby(daily.index.month).agg(
    ["sum", "mean", "count"]
)

seasonal.columns = [
    "total_events",
    "average_daily_events",
    "observed_days"
]

month_names = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]

plt.figure(figsize=(13, 7))

plt.bar(
    month_names,
    seasonal["average_daily_events"],
    color="#2DD4BF"
)

plt.axhline(
    daily.mean(),
    color="#F97316",
    linestyle="--",
    label="Overall daily average"
)

plt.title("AEGIS AI | Monthly Seasonal Patterns",
          fontsize=16, fontweight="bold")
plt.xlabel("Month")
plt.ylabel("Average earthquakes per day")
plt.legend()

save("10_monthly_seasonality.png")


# 5. Strong and major earthquake trends

strong = df[df["magnitude"] >= 6]
major = df[df["magnitude"] >= 7]

strong_counts = (
    strong.groupby("year").size()
    .reindex(annual.index, fill_value=0)
)

major_counts = (
    major.groupby("year").size()
    .reindex(annual.index, fill_value=0)
)

annual["strong_earthquakes"] = strong_counts
annual["major_earthquakes"] = major_counts

plt.figure(figsize=(14, 7))

plt.plot(
    strong_counts.index,
    strong_counts.values,
    color="#FACC15",
    marker="o",
    label="Magnitude 6+"
)

plt.plot(
    major_counts.index,
    major_counts.values,
    color="#EF4444",
    marker="o",
    label="Magnitude 7+"
)

plt.title("AEGIS AI | Strong and Major Earthquake Trends",
          fontsize=16, fontweight="bold")
plt.xlabel("Year")
plt.ylabel("Earthquake count")
plt.legend()

save("11_major_earthquake_trends.png")


# 6. Year-over-year growth

growth = annual["yoy_growth_pct"].dropna()

plt.figure(figsize=(14, 7))

colors = [
    "#22C55E" if value >= 0 else "#EF4444"
    for value in growth
]

plt.bar(growth.index, growth.values, color=colors)
plt.axhline(0, color="white", linewidth=0.8)

plt.title("AEGIS AI | Year-over-Year Earthquake Count Change",
          fontsize=16, fontweight="bold")
plt.xlabel("Year")
plt.ylabel("Annual count change (%)")

save("12_yearly_growth.png")


annual.to_csv(ROOT / "reports/annual_temporal_statistics.csv")
monthly.to_csv(ROOT / "reports/monthly_temporal_statistics.csv")
seasonal.to_csv(ROOT / "reports/seasonal_statistics.csv")


print("\nTEMPORAL INSIGHTS")

print(f"Years analysed: {len(annual)}")
print(f"Months analysed: {len(monthly)}")

print(
    f"Most active year: "
    f"{annual['earthquake_count'].idxmax()}"
)

print(
    f"Least active year: "
    f"{annual['earthquake_count'].idxmin()}"
)

print(
    f"Average annual earthquakes: "
    f"{annual['earthquake_count'].mean():,.2f}"
)

print(
    f"Average monthly earthquakes: "
    f"{monthly['earthquake_count'].mean():,.2f}"
)

print(
    f"Average daily earthquakes: "
    f"{daily.mean():.2f}"
)

print(f"Strong earthquakes (6+): {len(strong):,}")
print(f"Major earthquakes (7+): {len(major):,}")

print("\nGenerated visualizations: 6")
print("Generated CSV reports: 3")

print("=" * 65)
print("TEMPORAL ANALYSIS COMPLETE")
print("=" * 65)
