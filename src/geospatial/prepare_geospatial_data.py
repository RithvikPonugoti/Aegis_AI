import sys
import time
from pathlib import Path

import pandas as pd
import geopandas as gpd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src"))

from database import engine

OUTPUT = ROOT / "data/processed/geospatial"
OUTPUT.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()

print("=" * 65)
print("AEGIS AI - GEOSPATIAL DATA PREPARATION")
print("=" * 65)

query = """
SELECT
    event_id,
    event_time,
    latitude,
    longitude,
    magnitude,
    magnitude_type,
    depth_km,
    place,
    alert,
    tsunami,
    geom
FROM aegis.earthquakes
ORDER BY event_time, event_id
"""

print("\nRetrieving spatial data from PostGIS...")

gdf = gpd.read_postgis(
    query,
    engine,
    geom_col="geom",
    crs="EPSG:4326"
)

gdf["event_time"] = pd.to_datetime(
    gdf["event_time"],
    utc=True
)

print(f"Records retrieved: {len(gdf):,}")
print(f"Coordinate reference system: {gdf.crs}")


# Geometry validation

missing = gdf.geometry.isna().sum()
empty = gdf.geometry.is_empty.sum()
invalid = (~gdf.geometry.is_valid).sum()
duplicates = gdf["event_id"].duplicated().sum()

print("\nGEOMETRY VALIDATION")
print(f"Missing geometries: {missing}")
print(f"Empty geometries: {empty}")
print(f"Invalid geometries: {invalid}")
print(f"Duplicate event IDs: {duplicates}")

assert len(gdf) == 181597
assert missing == 0
assert empty == 0
assert invalid == 0
assert duplicates == 0
assert gdf.crs.to_epsg() == 4326
assert gdf.geometry.geom_type.eq("Point").all()

assert np.allclose(
    gdf.geometry.x,
    gdf["longitude"],
    atol=1e-6
)

assert np.allclose(
    gdf.geometry.y,
    gdf["latitude"],
    atol=1e-6
)


# Geographic features

gdf["year"] = gdf["event_time"].dt.year
gdf["month"] = gdf["event_time"].dt.month

gdf["latitude_rad"] = np.radians(gdf["latitude"])
gdf["longitude_rad"] = np.radians(gdf["longitude"])

gdf["sphere_x"] = (
    np.cos(gdf["latitude_rad"]) *
    np.cos(gdf["longitude_rad"])
)

gdf["sphere_y"] = (
    np.cos(gdf["latitude_rad"]) *
    np.sin(gdf["longitude_rad"])
)

gdf["sphere_z"] = np.sin(gdf["latitude_rad"])

gdf["latitude_grid"] = (
    np.floor(gdf["latitude"] / 5) * 5
)

gdf["longitude_grid"] = (
    np.floor(gdf["longitude"] / 5) * 5
)

gdf["is_strong"] = gdf["magnitude"] >= 6
gdf["is_major"] = gdf["magnitude"] >= 7

gdf["has_pager_alert"] = gdf["alert"].isin(
    ["green", "yellow", "orange", "red"]
)


# Create geospatial subsets

strong = gdf[gdf["is_strong"]].copy()
major = gdf[gdf["is_major"]].copy()
labelled = gdf[gdf["has_pager_alert"]].copy()


# Export GeoPackage

package = OUTPUT / "earthquakes.gpkg"

if package.exists():
    package.unlink()

gdf.to_file(
    package,
    layer="all_earthquakes",
    driver="GPKG"
)

strong.to_file(
    package,
    layer="strong_earthquakes",
    driver="GPKG"
)

major.to_file(
    package,
    layer="major_earthquakes",
    driver="GPKG"
)

labelled.to_file(
    package,
    layer="pager_labelled",
    driver="GPKG"
)


# Export lightweight GeoJSON

major.to_file(
    OUTPUT / "major_earthquakes.geojson",
    driver="GeoJSON"
)


# Geographic grid aggregation

grid = gdf.groupby(
    ["latitude_grid", "longitude_grid"]
).agg(
    earthquake_count=("event_id", "count"),
    average_magnitude=("magnitude", "mean"),
    maximum_magnitude=("magnitude", "max"),
    average_depth=("depth_km", "mean"),
    strong_earthquakes=("is_strong", "sum"),
    major_earthquakes=("is_major", "sum")
).reset_index()

grid.to_csv(
    ROOT / "reports/geospatial_grid_statistics.csv",
    index=False
)

assert grid["earthquake_count"].sum() == len(gdf)


# Verify exported data

reloaded = gpd.read_file(
    package,
    layer="all_earthquakes"
)

assert len(reloaded) == len(gdf)
assert reloaded.crs.to_epsg() == 4326
assert reloaded.geometry.is_valid.all()


# Generate validation report

bounds = gdf.total_bounds

summary = pd.DataFrame({
    "metric": [
        "total_earthquakes",
        "strong_earthquakes",
        "major_earthquakes",
        "pager_labelled",
        "missing_geometries",
        "invalid_geometries",
        "duplicate_event_ids",
        "occupied_grid_cells",
        "minimum_longitude",
        "minimum_latitude",
        "maximum_longitude",
        "maximum_latitude",
        "crs"
    ],
    "value": [
        len(gdf),
        len(strong),
        len(major),
        len(labelled),
        missing,
        invalid,
        duplicates,
        len(grid),
        bounds[0],
        bounds[1],
        bounds[2],
        bounds[3],
        str(gdf.crs)
    ]
})

summary.to_csv(
    ROOT / "reports/geospatial_validation.csv",
    index=False
)

elapsed = time.perf_counter() - start

print("\nGEOSPATIAL DATA SUMMARY")
print(summary.to_string(index=False))

print("\nEXPORTED FILES")

for path in OUTPUT.iterdir():
    print(
        f"{path.name}: "
        f"{path.stat().st_size / 1024**2:.2f} MB"
    )

print(f"\nExecution time: {elapsed:.2f} seconds")
print("GeoPackage layers: 4")
print("Geometry validation: PASSED")
print("Export validation: PASSED")

print("=" * 65)
print("GEOSPATIAL DATA PREPARATION COMPLETE")
print("=" * 65)
