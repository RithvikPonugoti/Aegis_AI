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

plt.rcParams.update({
    "figure.facecolor": "#0B1120",
    "axes.facecolor": "#111827",
    "font.size": 11
})

columns = [
    "magnitude",
    "depth_km",
    "latitude",
    "longitude",
    "significance",
    "gap",
    "rms",
    "nst",
    "felt",
    "cdi",
    "mmi",
    "tsunami"
]

data = df[columns]

pearson = data.corr(method="pearson", min_periods=100)
spearman = data.corr(method="spearman", min_periods=100)

available = data.notna().astype("int64")
pairwise_counts = available.T @ available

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
print("AEGIS AI - CORRELATION ANALYSIS")
print("=" * 65)


# 1. Pearson correlation heatmap

plt.figure(figsize=(14, 11))

sns.heatmap(
    pearson,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.4,
    square=True
)

plt.title(
    "AEGIS AI | Pearson Correlation Matrix",
    fontsize=16,
    fontweight="bold"
)

save("13_pearson_correlation.png")


# 2. Spearman correlation heatmap

plt.figure(figsize=(14, 11))

sns.heatmap(
    spearman,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.4,
    square=True
)

plt.title(
    "AEGIS AI | Spearman Correlation Matrix",
    fontsize=16,
    fontweight="bold"
)

save("14_spearman_correlation.png")


# 3. Magnitude correlation ranking

ranking = spearman["magnitude"].drop(
    "magnitude"
).dropna().sort_values()

plt.figure(figsize=(12, 8))

colors = [
    "#38BDF8" if value >= 0 else "#EF4444"
    for value in ranking
]

plt.barh(ranking.index, ranking.values, color=colors)
plt.axvline(0, color="white", linewidth=0.8)
plt.xlim(-1, 1)

plt.title(
    "AEGIS AI | Feature Relationships with Magnitude",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Spearman correlation coefficient")

save("15_magnitude_feature_relationships.png")


# 4. Missing data analysis

missing = df.isna().mean().mul(100)
missing = missing[missing > 0].sort_values()

plt.figure(figsize=(12, 8))

plt.barh(
    missing.index,
    missing.values,
    color="#F97316"
)

plt.xlim(0, 105)
plt.xlabel("Missing values (%)")

plt.title(
    "AEGIS AI | Feature Missingness",
    fontsize=16,
    fontweight="bold"
)

save("16_missing_data_analysis.png")


# 5. Missingness relationships

missing_columns = missing.index.tolist()

missing_corr = (
    df[missing_columns]
    .isna()
    .astype(int)
    .corr()
)

plt.figure(figsize=(13, 10))

sns.heatmap(
    missing_corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    square=True
)

plt.title(
    "AEGIS AI | Missingness Correlation",
    fontsize=16,
    fontweight="bold"
)

save("17_missingness_correlation.png")


# 6. Magnitude distribution by depth category

plt.figure(figsize=(12, 8))

sns.boxplot(
    data=df,
    x="depth_category",
    y="magnitude",
    order=["Shallow", "Intermediate", "Deep"],
    hue="depth_category",
    palette=["#38BDF8", "#FACC15", "#EF4444"],
    legend=False,
    showfliers=True,
    fliersize=1
)

plt.title(
    "AEGIS AI | Magnitude Across Depth Categories",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Depth category")
plt.ylabel("Magnitude")

save("18_magnitude_by_depth.png")


# Identify strongly correlated feature pairs

pairs = []

for i, first in enumerate(columns):
    for second in columns[i + 1:]:

        p = pearson.loc[first, second]
        s = spearman.loc[first, second]

        pairs.append({
            "feature_1": first,
            "feature_2": second,
            "pearson": p,
            "spearman": s,
            "absolute_spearman": abs(s),
            "paired_observations": pairwise_counts.loc[first, second]
        })

relationships = pd.DataFrame(pairs).sort_values(
    "absolute_spearman",
    ascending=False
)

strong = relationships[
    relationships["absolute_spearman"] >= 0.7
]

pearson.to_csv(
    ROOT / "reports/pearson_correlation.csv"
)

spearman.to_csv(
    ROOT / "reports/spearman_correlation.csv"
)

relationships.to_csv(
    ROOT / "reports/feature_relationships.csv",
    index=False
)

missing_corr.to_csv(
    ROOT / "reports/missingness_correlation.csv"
)

pairwise_counts.to_csv(
    ROOT / "reports/correlation_sample_sizes.csv"
)

print("\nTOP 10 FEATURE RELATIONSHIPS")
print(relationships.head(10).to_string(index=False))

print("\nSTRONGLY CORRELATED FEATURE PAIRS")
print(strong.to_string(index=False))

print("\nFEATURES WITH MISSING VALUES")
print(missing.round(2).to_string())

print("\nGenerated visualizations: 6")
print("Generated CSV reports: 5")

print("=" * 65)
print("CORRELATION ANALYSIS COMPLETE")
print("=" * 65)
