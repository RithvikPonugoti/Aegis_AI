import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)

df = pd.read_csv(
    ROOT / "data/processed/earthquakes_features.csv",
    low_memory=False
)

descriptions = {
    "event_id": "Unique USGS earthquake identifier",
    "time": "Earthquake origin timestamp in UTC",
    "latitude": "Epicenter latitude in degrees",
    "longitude": "Epicenter longitude in degrees",
    "depth_km": "Hypocenter depth in kilometers",
    "magnitude": "Reported earthquake magnitude",
    "magnitude_type": "Magnitude measurement scale",
    "place": "USGS geographic location description",
    "tsunami": "USGS tsunami-related flag, not confirmed occurrence",
    "felt": "Number of submitted felt reports",
    "cdi": "Community decimal intensity",
    "mmi": "Estimated maximum Modified Mercalli Intensity",
    "alert": "USGS PAGER impact alert category",
    "significance": "USGS event significance score",
    "gap": "Azimuthal station coverage gap in degrees",
    "rms": "Travel-time residual RMS in seconds",
    "nst": "Number of seismic stations used",
    "status": "Event review status",
    "negative_depth_flag": "Indicator of negative reported depth",
    "has_pager_alert": "Indicator of available PAGER alert",
    "year": "Calendar year",
    "month": "Calendar month",
    "day": "Day of month",
    "hour": "UTC hour of occurrence",
    "weekday": "Day of week, Monday equals zero",
    "quarter": "Calendar quarter",
    "hour_sin": "Cyclical hour sine encoding",
    "hour_cos": "Cyclical hour cosine encoding",
    "month_sin": "Cyclical month sine encoding",
    "month_cos": "Cyclical month cosine encoding",
    "magnitude_category": "Project-defined magnitude grouping",
    "depth_category": "Shallow, intermediate or deep earthquake",
    "log10_energy_joules": "Approximate logarithmic seismic energy",
    "estimated_energy_joules": "Approximate seismic energy in joules",
    "latitude_sin": "Sine of latitude in radians",
    "latitude_cos": "Cosine of latitude in radians",
    "longitude_sin": "Sine of longitude in radians",
    "longitude_cos": "Cosine of longitude in radians",
    "hemisphere": "Northern or Southern hemisphere",
    "elevated_alert": "Binary PAGER target, unknown if unlabelled"
}

dictionary = pd.DataFrame({
    "feature": df.columns,
    "data_type": df.dtypes.astype(str).values,
    "description": [
        descriptions.get(c, "Not documented")
        for c in df.columns
    ],
    "missing_count": df.isna().sum().values,
    "missing_percentage": (
        df.isna().mean() * 100
    ).round(4).values,
    "unique_values": df.nunique().values
})

dictionary.to_csv(
    DOCS / "data_dictionary.csv",
    index=False
)

assert set(df.columns) == set(descriptions)

print("=" * 60)
print("AEGIS AI - DATA DOCUMENTATION")
print("=" * 60)
print(f"Total records: {len(df):,}")
print(f"Documented features: {len(dictionary)}")
print(f"Undocumented features: {(dictionary['description'] == 'Not documented').sum()}")
print("Data dictionary generated successfully")
print("=" * 60)
