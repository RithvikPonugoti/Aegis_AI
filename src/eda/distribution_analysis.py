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

plt.style.use("dark_background")
sns.set_theme(style="darkgrid", rc={
    "axes.facecolor": "#111827",
    "figure.facecolor": "#0B1120",
    "text.color": "white",
    "axes.labelcolor": "white",
    "axes.edgecolor": "#475569",
    "xtick.color": "#CBD5E1",
    "ytick.color": "#CBD5E1",
    "grid.color": "#334155"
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
print("AEGIS AI - DISTRIBUTION ANALYSIS")
print("=" * 65)


# 1. Magnitude distribution

plt.figure(figsize=(12, 7))

sns.histplot(
    data=df,
    x="magnitude",
    bins=50,
    color="#38BDF8",
    log_scale=(False, True)
)

plt.axvline(
    df["magnitude"].mean(),
    color="#F97316",
    linestyle="--",
    label=f"Mean: {df['magnitude'].mean():.3f}"
)

plt.title("AEGIS AI | Global Earthquake Magnitude Distribution",
          fontsize=16, fontweight="bold")
plt.xlabel("Magnitude")
plt.ylabel("Earthquake count (log scale)")
plt.legend(facecolor="#111827", labelcolor="white")

save("01_magnitude_distribution.png")


# 2. Depth distribution

plt.figure(figsize=(12, 7))

sns.histplot(
    data=df,
    x="depth_km",
    bins=80,
    color="#2DD4BF",
    log_scale=(False, True)
)

plt.axvline(70, color="#FACC15", linestyle="--",
            label="70 km")
plt.axvline(300, color="#F97316", linestyle="--",
            label="300 km")

plt.title("AEGIS AI | Earthquake Depth Distribution",
          fontsize=16, fontweight="bold")
plt.xlabel("Depth (km)")
plt.ylabel("Earthquake count (log scale)")
plt.legend(facecolor="#111827", labelcolor="white")

save("02_depth_distribution.png")


# 3. Magnitude categories

order = [
    "Moderate",
    "Moderate-strong",
    "Strong",
    "Major",
    "Great"
]

counts = df["magnitude_category"].value_counts()
counts = counts.reindex(order, fill_value=0)

plt.figure(figsize=(12, 7))

bars = plt.bar(
    counts.index,
    counts.values,
    color=[
        "#22C55E",
        "#38BDF8",
        "#FACC15",
        "#F97316",
        "#EF4444"
    ]
)

plt.yscale("log")

for bar, count in zip(bars, counts.values):
    if count > 0:
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            count * 1.12,
            f"{count:,}",
            ha="center",
            color="white"
        )

plt.title("AEGIS AI | Earthquake Magnitude Categories",
          fontsize=16, fontweight="bold")
plt.ylabel("Earthquake count (log scale)")
plt.xlabel("Project-defined magnitude category")

save("03_magnitude_categories.png")


# 4. Depth categories

depth_counts = df["depth_category"].value_counts()
depth_counts = depth_counts.reindex(
    ["Shallow", "Intermediate", "Deep"],
    fill_value=0
)

plt.figure(figsize=(10, 7))

plt.pie(
    depth_counts.values,
    labels=depth_counts.index,
    autopct="%1.2f%%",
    startangle=90,
    colors=["#38BDF8", "#FACC15", "#EF4444"],
    wedgeprops={"width": 0.42},
    textprops={"color": "white", "fontsize": 12}
)

plt.text(
    0, 0,
    f"{len(df):,}\nEarthquakes",
    ha="center",
    va="center",
    fontsize=16,
    fontweight="bold"
)

plt.title("AEGIS AI | Earthquake Depth Categories",
          fontsize=16, fontweight="bold")

save("04_depth_categories.png")


# 5. Magnitude vs depth density

plt.figure(figsize=(12, 8))

hb = plt.hexbin(
    df["magnitude"],
    df["depth_km"],
    gridsize=65,
    bins="log",
    cmap="plasma",
    mincnt=1
)

plt.colorbar(hb, label="Earthquake count (log scale)")

plt.title("AEGIS AI | Magnitude vs Depth Density",
          fontsize=16, fontweight="bold")
plt.xlabel("Magnitude")
plt.ylabel("Depth (km)")

save("05_magnitude_depth_density.png")


# 6. Magnitude exceedance distribution

thresholds = np.arange(4.5, 9.2, 0.1)

exceedance = [
    (df["magnitude"] >= m).sum()
    for m in thresholds
]

valid = np.array(exceedance) > 0

plt.figure(figsize=(12, 7))

plt.semilogy(
    thresholds[valid],
    np.array(exceedance)[valid],
    color="#38BDF8",
    linewidth=2.5,
    marker="o",
    markersize=4
)

plt.title("AEGIS AI | Magnitude Exceedance Distribution",
          fontsize=16, fontweight="bold")
plt.xlabel("Magnitude threshold")
plt.ylabel("Events at or above threshold (log scale)")

save("06_magnitude_exceedance.png")


pd.DataFrame({
    "magnitude_threshold": thresholds.round(1),
    "earthquake_count": exceedance
}).to_csv(
    ROOT / "reports/magnitude_exceedance.csv",
    index=False
)

print("\nMAGNITUDE CATEGORY COUNTS")
print(counts.to_string())

print("\nDEPTH CATEGORY COUNTS")
print(depth_counts.to_string())

print("\nTotal visualizations: 6")
print("Resolution: 300 DPI")
print("=" * 65)
print("DISTRIBUTION ANALYSIS COMPLETE")
print("=" * 65)
