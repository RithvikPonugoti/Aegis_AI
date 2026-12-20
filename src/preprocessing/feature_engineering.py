import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data/processed/earthquakes_cleaned.csv"
OUTPUT = ROOT / "data/processed/earthquakes_features.csv"

df = pd.read_csv(INPUT, low_memory=False)
df["time"] = pd.to_datetime(df["time"], utc=True)

original_columns = df.shape[1]

print("=" * 65)
print("AEGIS AI - FEATURE ENGINEERING")
print("=" * 65)

df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month
df["day"] = df["time"].dt.day
df["hour"] = df["time"].dt.hour
df["weekday"] = df["time"].dt.dayofweek
df["quarter"] = df["time"].dt.quarter

df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)

print("Temporal features: COMPLETE")

df["magnitude_category"] = pd.cut(
    df["magnitude"],
    bins=[4.5, 5, 6, 7, 8, np.inf],
    labels=["Moderate", "Moderate-strong", "Strong", "Major", "Great"],
    right=False
)

df["depth_category"] = pd.cut(
    df["depth_km"],
    bins=[-np.inf, 70, 300, np.inf],
    labels=["Shallow", "Intermediate", "Deep"],
    right=False
)

df["log10_energy_joules"] = 1.5 * df["magnitude"] + 4.8

df["estimated_energy_joules"] = (
    10 ** df["log10_energy_joules"]
)

print("Seismic features: COMPLETE")

df["latitude_sin"] = np.sin(np.radians(df["latitude"]))
df["latitude_cos"] = np.cos(np.radians(df["latitude"]))

df["longitude_sin"] = np.sin(np.radians(df["longitude"]))
df["longitude_cos"] = np.cos(np.radians(df["longitude"]))

df["hemisphere"] = np.where(
    df["latitude"] >= 0,
    "Northern",
    "Southern"
)

print("Geographic features: COMPLETE")

df["elevated_alert"] = df["alert"].map({
    "green": 0,
    "yellow": 1,
    "orange": 1,
    "red": 1
}).astype("Int64")

print("Impact target: COMPLETE")

assert df["event_id"].is_unique
assert df["magnitude_category"].notna().all()
assert df["depth_category"].notna().all()
assert np.isfinite(df["estimated_energy_joules"]).all()

df.to_csv(OUTPUT, index=False)

print("\nMAGNITUDE DISTRIBUTION")
print(df["magnitude_category"].value_counts().to_string())

print("\nDEPTH DISTRIBUTION")
print(df["depth_category"].value_counts().to_string())

print("\nHEMISPHERE DISTRIBUTION")
print(df["hemisphere"].value_counts().to_string())

print("\nELEVATED ALERT TARGET")
print(df["elevated_alert"].value_counts(dropna=False).to_string())

print("\n" + "=" * 65)
print(f"Total records: {len(df):,}")
print(f"Original features: {original_columns}")
print(f"Engineered features: {df.shape[1] - original_columns}")
print(f"Total features: {df.shape[1]}")
print(f"Output: {OUTPUT}")
print("FEATURE ENGINEERING COMPLETE")
print("=" * 65)
