import requests
import pandas as pd
import time
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
CHECKPOINTS = RAW / "earthquake_checkpoints"

CHECKPOINTS.mkdir(parents=True, exist_ok=True)

URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

session = requests.Session()

retry = Retry(
    total=5,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"]
)

session.mount("https://", HTTPAdapter(max_retries=retry))

print("=" * 60)
print("AEGIS AI - EARTHQUAKE DATA ENGINEERING")
print("=" * 60)

for year in range(2000, 2026):

    checkpoint = CHECKPOINTS / f"{year}.csv"

    if checkpoint.exists():
        print(f"{year}: Already downloaded")
        continue

    records = []

    for month in range(1, 13):

        start = pd.Timestamp(year=year, month=month, day=1)
        end = start + pd.DateOffset(months=1)

        params = {
            "format": "geojson",
            "starttime": start.isoformat(),
            "endtime": end.isoformat(),
            "minmagnitude": 4.5,
            "eventtype": "earthquake",
            "orderby": "time-asc",
            "limit": 20000
        }

        response = session.get(
            URL,
            params=params,
            timeout=120
        )

        response.raise_for_status()

        features = response.json()["features"]

        if len(features) >= 20000:
            raise RuntimeError(
                f"API limit reached: {year}-{month}"
            )

        for event in features:

            p = event["properties"]
            c = event["geometry"]["coordinates"]

            records.append({
                "event_id": event["id"],
                "time": p.get("time"),
                "latitude": c[1],
                "longitude": c[0],
                "depth_km": c[2],
                "magnitude": p.get("mag"),
                "magnitude_type": p.get("magType"),
                "place": p.get("place"),
                "tsunami": p.get("tsunami"),
                "felt": p.get("felt"),
                "cdi": p.get("cdi"),
                "mmi": p.get("mmi"),
                "alert": p.get("alert"),
                "significance": p.get("sig"),
                "gap": p.get("gap"),
                "rms": p.get("rms"),
                "nst": p.get("nst"),
                "status": p.get("status")
            })

        print(
            f"{year}-{month:02d}: "
            f"{len(features):,} earthquakes",
            flush=True
        )

        time.sleep(0.3)

    yearly = pd.DataFrame(records)

    yearly["time"] = pd.to_datetime(
        yearly["time"],
        unit="ms",
        utc=True
    )

    yearly = yearly.drop_duplicates("event_id")

    temp = checkpoint.with_suffix(".tmp")
    yearly.to_csv(temp, index=False)
    temp.replace(checkpoint)

    print(f"YEAR COMPLETE: {year} | {len(yearly):,} records")

files = sorted(CHECKPOINTS.glob("*.csv"))

df = pd.concat(
    [pd.read_csv(file) for file in files],
    ignore_index=True
)

df["time"] = pd.to_datetime(df["time"], utc=True)

df = df.drop_duplicates("event_id")

df = df[
    (df["time"] >= "2000-01-01") &
    (df["time"] < "2026-01-01")
]

df = df.sort_values("time").reset_index(drop=True)

output = RAW / "earthquakes.csv"

df.to_csv(output, index=False)

print("\n" + "=" * 60)
print("DATA COLLECTION COMPLETE")
print("=" * 60)
print(f"Total earthquakes: {len(df):,}")
print(f"Total features: {df.shape[1]}")
print(f"Start date: {df['time'].min()}")
print(f"End date: {df['time'].max()}")
print(f"Minimum magnitude: {df['magnitude'].min()}")
print(f"Maximum magnitude: {df['magnitude'].max()}")
print(f"Duplicate IDs: {df['event_id'].duplicated().sum()}")
print(f"Dataset saved: {output}")
print("=" * 60)
