from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"

df = pd.read_csv(
    ROOT / "data/processed/earthquakes_features.csv",
    low_memory=False
)

df["time"] = pd.to_datetime(df["time"], utc=True)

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
    "mmi"
]

print("=" * 65)
print("AEGIS AI - DESCRIPTIVE STATISTICAL ANALYSIS")
print("=" * 65)

print("\nDATASET OVERVIEW")
print(f"Records: {len(df):,}")
print(f"Features: {df.shape[1]}")
print(f"Start: {df['time'].min()}")
print(f"End: {df['time'].max()}")

stats = df[columns].describe(
    percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
).T

stats["variance"] = df[columns].var()
stats["skewness"] = df[columns].skew()
stats["kurtosis"] = df[columns].kurt()
stats["missing"] = df[columns].isna().sum()
stats["missing_pct"] = df[columns].isna().mean() * 100
stats["iqr"] = stats["75%"] - stats["25%"]

stats = stats.round(4)

print("\nDESCRIPTIVE STATISTICS")
print(stats.to_string())

stats.to_csv(REPORTS / "descriptive_statistics.csv")

categories = [
    "magnitude_category",
    "depth_category",
    "alert",
    "magnitude_type",
    "hemisphere",
    "status"
]

category_results = []

for column in categories:

    counts = df[column].fillna("Unknown").value_counts()

    print(f"\n{column.upper()}")
    print(counts.to_string())

    for category, count in counts.items():
        category_results.append({
            "feature": column,
            "category": category,
            "count": count,
            "percentage": count / len(df) * 100
        })

pd.DataFrame(category_results).to_csv(
    REPORTS / "categorical_statistics.csv",
    index=False
)

print("\nIQR OUTLIER ANALYSIS")

outliers = []

for column in ["magnitude", "depth_km"]:

    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    count = (
        (df[column] < lower) |
        (df[column] > upper)
    ).sum()

    outliers.append({
        "feature": column,
        "lower_bound": lower,
        "upper_bound": upper,
        "outlier_count": count,
        "outlier_percentage": count / len(df) * 100
    })

    print(f"\n{column}")
    print(f"Lower bound: {lower:.4f}")
    print(f"Upper bound: {upper:.4f}")
    print(f"Outliers: {count:,}")
    print(f"Percentage: {count / len(df) * 100:.2f}%")

pd.DataFrame(outliers).to_csv(
    REPORTS / "outlier_analysis.csv",
    index=False
)

print("\nReports saved successfully.")
print("=" * 65)
print("DESCRIPTIVE ANALYSIS COMPLETE")
print("=" * 65)
