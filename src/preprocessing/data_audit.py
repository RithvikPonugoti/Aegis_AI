import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

df = pd.read_csv(
    ROOT / "data/raw/earthquakes.csv",
    parse_dates=["time"],
    low_memory=False
)

reports = ROOT / "reports"
reports.mkdir(exist_ok=True)

print("=" * 65)
print("AEGIS AI - EARTHQUAKE DATA QUALITY AUDIT")
print("=" * 65)

print("\nDATASET OVERVIEW")
print(f"Total records: {len(df):,}")
print(f"Total columns: {df.shape[1]}")
print(f"Start date: {df['time'].min()}")
print(f"End date: {df['time'].max()}")
print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

audit = pd.DataFrame({
    "column": df.columns,
    "data_type": df.dtypes.astype(str).values,
    "missing_count": df.isna().sum().values,
    "missing_pct": (df.isna().mean() * 100).values,
    "unique_values": df.nunique().values
})

audit = audit.sort_values("missing_pct", ascending=False)

print("\nCOLUMN QUALITY REPORT")
print(audit.round(2).to_string(index=False))

checks = {
    "duplicate_rows": df.duplicated().sum(),
    "duplicate_event_ids": df["event_id"].duplicated().sum(),
    "invalid_latitude": (~df["latitude"].between(-90, 90)).sum(),
    "invalid_longitude": (~df["longitude"].between(-180, 180)).sum(),
    "magnitude_below_4_5": (df["magnitude"] < 4.5).sum(),
    "magnitude_above_10": (df["magnitude"] > 10).sum(),
    "negative_depth": (df["depth_km"] < 0).sum(),
    "depth_above_800_km": (df["depth_km"] > 800).sum(),
    "missing_event_id": df["event_id"].isna().sum(),
    "missing_timestamp": df["time"].isna().sum(),
    "missing_magnitude": df["magnitude"].isna().sum(),
    "missing_depth": df["depth_km"].isna().sum()
}

validation = pd.DataFrame(
    checks.items(),
    columns=["check", "count"]
)

print("\nVALIDATION CHECKS")
print(validation.to_string(index=False))

print("\nNUMERICAL STATISTICS")
print(df.select_dtypes(include="number").describe().round(2).to_string())

print("\nEARTHQUAKES PER YEAR")
yearly = df.groupby(df["time"].dt.year).size()
print(yearly.to_string())

print("\nPAGER ALERT DISTRIBUTION")
print(df["alert"].value_counts(dropna=False).to_string())

print("\nTSUNAMI FLAG DISTRIBUTION")
print(df["tsunami"].value_counts(dropna=False).to_string())

audit.to_csv(reports / "data_quality_report.csv", index=False)
validation.to_csv(reports / "validation_report.csv", index=False)
yearly.rename("earthquake_count").to_csv(
    reports / "yearly_earthquake_counts.csv"
)

print("\n" + "=" * 65)
print("DATA QUALITY AUDIT COMPLETE")
print("Reports saved successfully.")
print("=" * 65)
