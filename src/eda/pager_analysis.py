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

labelled = df[df["alert"].isin(
    ["green", "yellow", "orange", "red"]
)].copy()

labelled["target"] = (
    labelled["alert"] != "green"
).astype(int)

plt.style.use("dark_background")

plt.rcParams.update({
    "figure.facecolor": "#0B1120",
    "axes.facecolor": "#111827",
    "axes.grid": True,
    "grid.alpha": 0.15,
    "font.size": 11
})

colors = ["#22C55E", "#EAB308", "#F97316", "#EF4444"]
order = ["green", "yellow", "orange", "red"]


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
print("AEGIS AI - PAGER ALERT ANALYSIS")
print("=" * 65)


# 1. PAGER alert distribution

counts = labelled["alert"].value_counts().reindex(
    order, fill_value=0
)

plt.figure(figsize=(12, 7))

bars = plt.bar(
    counts.index.str.title(),
    counts.values,
    color=colors
)

plt.yscale("log")

for bar, count in zip(bars, counts.values):
    if count > 0:
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            count * 1.12,
            f"{count:,}",
            ha="center"
        )

plt.title("AEGIS AI | PAGER Alert Distribution",
          fontsize=16, fontweight="bold")
plt.ylabel("Earthquake count (log scale)")

save("19_pager_alert_distribution.png")


# 2. Label availability

availability = [
    len(labelled),
    len(df) - len(labelled)
]

plt.figure(figsize=(10, 7))

plt.pie(
    availability,
    labels=["Labelled", "Unlabelled"],
    autopct="%1.2f%%",
    colors=["#38BDF8", "#475569"],
    wedgeprops={"width": 0.4},
    textprops={"color": "white"}
)

plt.text(
    0, 0,
    f"{len(df):,}\nRecords",
    ha="center",
    va="center",
    fontsize=16
)

plt.title("AEGIS AI | PAGER Label Availability",
          fontsize=16, fontweight="bold")

save("20_pager_label_availability.png")


# 3. Magnitude across alert categories

plt.figure(figsize=(12, 7))

sns.boxplot(
    data=labelled,
    x="alert",
    y="magnitude",
    order=order,
    hue="alert",
    palette=dict(zip(order, colors)),
    legend=False
)

plt.title("AEGIS AI | Magnitude Across PAGER Alerts",
          fontsize=16, fontweight="bold")
plt.xlabel("PAGER alert")
plt.ylabel("Magnitude")

save("21_magnitude_by_alert.png")


# 4. Depth across alert categories

plt.figure(figsize=(12, 7))

sns.boxplot(
    data=labelled,
    x="alert",
    y="depth_km",
    order=order,
    hue="alert",
    palette=dict(zip(order, colors)),
    legend=False
)

plt.title("AEGIS AI | Depth Across PAGER Alerts",
          fontsize=16, fontweight="bold")
plt.xlabel("PAGER alert")
plt.ylabel("Depth (km)")

save("22_depth_by_alert.png")


# 5. Elevated alert rate by magnitude

risk = labelled.groupby(
    "magnitude_category"
).agg(
    labelled_events=("target", "size"),
    elevated_events=("target", "sum"),
    elevated_rate=("target", "mean")
)

risk = risk.reindex([
    "Moderate",
    "Moderate-strong",
    "Strong",
    "Major",
    "Great"
]).dropna(subset=["labelled_events"])

risk["elevated_rate_pct"] = (
    risk["elevated_rate"] * 100
)

plt.figure(figsize=(12, 7))

bars = plt.bar(
    risk.index,
    risk["elevated_rate_pct"],
    color="#F97316"
)

for bar, (_, row) in zip(bars, risk.iterrows()):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"n={int(row['labelled_events']):,}",
        ha="center",
        fontsize=9
    )

plt.ylim(0, 110)

plt.title("AEGIS AI | Observed Elevated Alert Rate",
          fontsize=16, fontweight="bold")
plt.xlabel("Magnitude category")
plt.ylabel("Elevated alerts among labelled events (%)")

save("23_elevated_alert_by_magnitude.png")


# 6. Annual label coverage

annual = df.groupby("year").size().rename(
    "total_events"
).to_frame()

annual["labelled_events"] = (
    labelled.groupby("year").size()
    .reindex(annual.index, fill_value=0)
)

annual["coverage_pct"] = (
    annual["labelled_events"] /
    annual["total_events"] * 100
)

plt.figure(figsize=(14, 7))

plt.plot(
    annual.index,
    annual["coverage_pct"],
    color="#38BDF8",
    marker="o",
    linewidth=2
)

plt.title("AEGIS AI | Annual PAGER Label Coverage",
          fontsize=16, fontweight="bold")
plt.xlabel("Year")
plt.ylabel("Labelled earthquakes (%)")

save("24_annual_label_coverage.png")


# Statistical reports

summary = labelled.groupby("alert").agg(
    earthquake_count=("event_id", "count"),
    average_magnitude=("magnitude", "mean"),
    median_magnitude=("magnitude", "median"),
    average_depth=("depth_km", "mean"),
    median_depth=("depth_km", "median")
).reindex(order)

summary["percentage"] = (
    summary["earthquake_count"] /
    len(labelled) * 100
)

summary.to_csv(ROOT / "reports/pager_alert_statistics.csv")
risk.to_csv(ROOT / "reports/elevated_alert_analysis.csv")
annual.to_csv(ROOT / "reports/pager_label_coverage.csv")

df["label_available"] = df["alert"].isin(order)

selection = df.groupby("label_available").agg(
    earthquake_count=("event_id", "count"),
    average_magnitude=("magnitude", "mean"),
    median_magnitude=("magnitude", "median"),
    average_depth=("depth_km", "mean"),
    median_depth=("depth_km", "median")
)

selection.to_csv(
    ROOT / "reports/pager_selection_bias.csv"
)

negative = (labelled["target"] == 0).sum()
positive = (labelled["target"] == 1).sum()

print("\nPAGER ALERT STATISTICS")
print(summary.round(3).to_string())

print("\nLABEL SELECTION COMPARISON")
print(selection.round(3).to_string())

print("\nMACHINE LEARNING TARGET ANALYSIS")
print(f"Total records: {len(df):,}")
print(f"Labelled records: {len(labelled):,}")
print(f"Unlabelled records: {len(df)-len(labelled):,}")
print(f"Green alerts: {negative:,}")
print(f"Elevated alerts: {positive:,}")
print(f"Class imbalance ratio: {negative/positive:.2f}:1")
print(f"Majority baseline accuracy: {negative/len(labelled)*100:.2f}%")
print(f"Label coverage: {len(labelled)/len(df)*100:.2f}%")

print("\nGenerated visualizations: 6")
print("Generated CSV reports: 4")

print("=" * 65)
print("PAGER ALERT ANALYSIS COMPLETE")
print("=" * 65)
