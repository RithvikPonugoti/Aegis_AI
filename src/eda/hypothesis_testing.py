from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "reports/figures/eda"
OUTPUT.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05

df = pd.read_csv(
    ROOT / "data/processed/earthquakes_features.csv",
    low_memory=False
)

order = ["green", "yellow", "orange", "red"]

labelled = df[df["alert"].isin(order)].copy()

green = labelled[labelled["alert"] == "green"]
elevated = labelled[labelled["alert"] != "green"]

results = []


def mann_whitney(name, first, second):

    first = first.dropna()
    second = second.dropna()

    statistic, p_value = stats.mannwhitneyu(
        first,
        second,
        alternative="two-sided",
        method="asymptotic"
    )

    effect = (
        2 * statistic / (len(first) * len(second))
    ) - 1

    results.append({
        "hypothesis": name,
        "test": "Mann-Whitney U",
        "statistic": statistic,
        "p_value": p_value,
        "effect_size": effect,
        "effect_type": "Rank-biserial correlation",
        "sample_size": len(first) + len(second),
        "assumption_warning": ""
    })


def kruskal(name, groups):

    groups = [group.dropna() for group in groups]

    statistic, p_value = stats.kruskal(*groups)

    n = sum(len(group) for group in groups)
    k = len(groups)

    effect = max(0, (statistic - k + 1) / (n - k))

    results.append({
        "hypothesis": name,
        "test": "Kruskal-Wallis",
        "statistic": statistic,
        "p_value": p_value,
        "effect_size": effect,
        "effect_type": "Eta-squared H",
        "sample_size": n,
        "assumption_warning": ""
    })


def chi_square(name, table):

    statistic, p_value, dof, expected = (
        stats.chi2_contingency(
            table,
            correction=False
        )
    )

    n = table.to_numpy().sum()
    rows, cols = table.shape

    effect = np.sqrt(
        statistic / (n * min(rows - 1, cols - 1))
    )

    warning = ""

    if (expected < 1).any() or (expected < 5).mean() > 0.2:
        warning = "Sparse expected cell counts"

    results.append({
        "hypothesis": name,
        "test": "Chi-square",
        "statistic": statistic,
        "p_value": p_value,
        "effect_size": effect,
        "effect_type": "Cramer's V",
        "sample_size": n,
        "assumption_warning": warning
    })


print("=" * 65)
print("AEGIS AI - STATISTICAL HYPOTHESIS TESTING")
print("=" * 65)


# Hypothesis 1

mann_whitney(
    "H1: Magnitude vs elevated alert",
    elevated["magnitude"],
    green["magnitude"]
)


# Hypothesis 2

mann_whitney(
    "H2: Depth vs elevated alert",
    elevated["depth_km"],
    green["depth_km"]
)


# Hypothesis 3

kruskal(
    "H3: Magnitude across alert categories",
    [
        labelled.loc[
            labelled["alert"] == alert,
            "magnitude"
        ]
        for alert in order
    ]
)


# Hypothesis 4

kruskal(
    "H4: Depth across alert categories",
    [
        labelled.loc[
            labelled["alert"] == alert,
            "depth_km"
        ]
        for alert in order
    ]
)


# Hypothesis 5

labelled["elevated"] = (
    labelled["alert"] != "green"
).astype(int)

table = pd.crosstab(
    labelled["depth_category"],
    labelled["elevated"]
)

chi_square(
    "H5: Depth category vs elevated alert",
    table
)


# Hypothesis 6

unlabelled = df[~df["alert"].isin(order)]

mann_whitney(
    "H6: Magnitude vs label availability",
    labelled["magnitude"],
    unlabelled["magnitude"]
)


# Holm-Bonferroni correction

report = pd.DataFrame(results)

p_values = report["p_value"].to_numpy()
indices = np.argsort(p_values)
m = len(p_values)

adjusted_sorted = np.maximum.accumulate(
    p_values[indices] * (m - np.arange(m))
)

adjusted = np.empty(m)
adjusted[indices] = np.minimum(adjusted_sorted, 1)

report["adjusted_p_value"] = adjusted

report["significant"] = (
    report["adjusted_p_value"] < ALPHA
)

report["decision"] = np.where(
    report["assumption_warning"] != "",
    "Interpret cautiously",
    np.where(
        report["significant"],
        "Reject null hypothesis",
        "Fail to reject null hypothesis"
    )
)

report.to_csv(
    ROOT / "reports/hypothesis_test_results.csv",
    index=False
)

table.to_csv(
    ROOT / "reports/depth_alert_contingency.csv"
)


# Visualization configuration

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


# 1. Statistical significance

scores = -np.log10(
    np.clip(
        report["adjusted_p_value"],
        1e-300,
        1
    )
)

plt.figure(figsize=(14, 8))

plt.barh(
    report["hypothesis"],
    scores,
    color=[
        "#38BDF8" if value else "#64748B"
        for value in report["significant"]
    ]
)

plt.axvline(
    -np.log10(ALPHA),
    color="#F97316",
    linestyle="--",
    label="Significance threshold"
)

plt.title(
    "AEGIS AI | Statistical Hypothesis Testing",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("-log10 adjusted p-value")
plt.legend()

save("25_statistical_significance.png")


# 2. Effect sizes by metric

metrics = report["effect_type"].unique()

fig, axes = plt.subplots(
    len(metrics),
    1,
    figsize=(14, 11)
)

for ax, metric in zip(axes, metrics):

    subset = report[report["effect_type"] == metric]

    ax.barh(
        subset["hypothesis"],
        subset["effect_size"],
        color="#2DD4BF"
    )

    ax.set_title(metric)
    ax.axvline(0, color="white", linewidth=0.8)

    if metric == "Rank-biserial correlation":
        ax.set_xlim(-1, 1)
    else:
        ax.set_xlim(0, 1)

fig.suptitle(
    "AEGIS AI | Statistical Effect Sizes",
    fontsize=16,
    fontweight="bold"
)

save("26_statistical_effect_sizes.png")


print("\nHYPOTHESIS TEST RESULTS")

for _, row in report.iterrows():

    print("\n" + row["hypothesis"])
    print(f"Test: {row['test']}")
    print(f"Sample size: {row['sample_size']:,}")
    print(f"Statistic: {row['statistic']:.4f}")
    print(f"P-value: {row['p_value']:.6e}")
    print(f"Adjusted p-value: {row['adjusted_p_value']:.6e}")
    print(f"Effect size: {row['effect_size']:.4f}")
    print(f"Decision: {row['decision']}")

    if row["assumption_warning"]:
        print(f"Warning: {row['assumption_warning']}")


print("\nSUMMARY")
print(f"Hypotheses tested: {len(report)}")
print(f"Statistically significant: {report['significant'].sum()}")
print("Correction method: Holm-Bonferroni")
print(f"Significance level: {ALPHA}")
print("Generated visualizations: 2")
print("Generated CSV reports: 2")

print("=" * 65)
print("STATISTICAL HYPOTHESIS TESTING COMPLETE")
print("=" * 65)
