import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data/raw/earthquakes.csv"
OUTPUT = ROOT / "data/processed/earthquakes_cleaned.csv"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT, low_memory=False)

original_count = len(df)

print("=" * 65)
print("AEGIS AI - DATA CLEANING PIPELINE")
print("=" * 65)

print(f"Original records: {original_count:,}")

df["time"] = pd.to_datetime(
    df["time"],
    utc=True,
    errors="coerce"
)

numeric_columns = [
    "latitude", "longitude", "depth_km",
    "magnitude", "tsunami", "felt",
    "cdi", "mmi", "significance",
    "gap", "rms", "nst"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["event_id"] = df["event_id"].astype("string").str.strip()

df = df.dropna(subset=[
    "event_id", "time", "latitude",
    "longitude", "magnitude", "depth_km"
])

df = df[df["event_id"] != ""]

df = df.drop_duplicates(subset="event_id")

df = df[
    df["latitude"].between(-90, 90) &
    df["longitude"].between(-180, 180)
]

df = df[
    df["magnitude"].between(4.5, 10) &
    np.isfinite(df["depth_km"]) &
    (df["depth_km"] <= 800)
]

df = df[
    (df["time"] >= "2000-01-01") &
    (df["time"] < "2026-01-01")
].copy()

for col in ["alert", "status", "magnitude_type"]:
    df[col] = df[col].astype("string").str.strip().str.lower()

df["place"] = df["place"].astype("string").str.strip()

df["negative_depth_flag"] = (
    df["depth_km"] < 0
).astype(int)

df["has_pager_alert"] = df["alert"].isin([
    "green", "yellow", "orange", "red"
]).astype(int)

df = df.sort_values("time").reset_index(drop=True)

assert df["event_id"].is_unique
assert df["latitude"].between(-90, 90).all()
assert df["longitude"].between(-180, 180).all()
assert df["magnitude"].between(4.5, 10).all()
assert df["tsunami"].isin([0, 1]).all()

df.to_csv(OUTPUT, index=False)

print(f"Cleaned records: {len(df):,}")
print(f"Removed records: {original_count - len(df):,}")
print(f"Total columns: {df.shape[1]}")
print(f"Negative depth flags: {df['negative_depth_flag'].sum():,}")
print(f"Available PAGER labels: {df['has_pager_alert'].sum():,}")
print(f"Data retention: {len(df) / original_count * 100:.4f}%")
print(f"Duplicate IDs: {df['event_id'].duplicated().sum()}")
print(f"Output: {OUTPUT}")

print("=" * 65)
print("DATA CLEANING COMPLETE")
print("=" * 65)
