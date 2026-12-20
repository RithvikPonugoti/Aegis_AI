import sys
import time
import html
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import folium
from folium.plugins import HeatMap, MarkerCluster, Fullscreen, MiniMap
from sklearn.cluster import DBSCAN
from sklearn.neighbors import BallTree
from shapely.geometry import box
from sqlalchemy import text

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from database import engine

DATA = ROOT / "data/processed/geospatial"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures/geospatial"

DATA.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

EARTH_RADIUS = 6371.0088
START = time.perf_counter()

plt.style.use("dark_background")
plt.rcParams.update({
    "figure.facecolor": "#0B1120",
    "axes.facecolor": "#111827",
    "grid.alpha": 0.15,
    "font.size": 11
})


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def save_plot(name):
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated: {name}")


# ==========================================================
# STEP 1: GEOSPATIAL DATA PREPARATION
# ==========================================================

heading("STEP 1 - GEOSPATIAL DATA PREPARATION")

query = """
SELECT event_id, event_time, latitude, longitude,
       magnitude, magnitude_type, depth_km,
       place, alert, tsunami, geom
FROM aegis.earthquakes
ORDER BY event_time, event_id
"""

gdf = gpd.read_postgis(
    query,
    engine,
    geom_col="geom",
    crs="EPSG:4326"
)

gdf["event_time"] = pd.to_datetime(
    gdf["event_time"], utc=True
)

assert len(gdf) == 181597
assert gdf["event_id"].is_unique
assert gdf.geometry.notna().all()
assert gdf.geometry.is_valid.all()
assert not gdf.geometry.is_empty.any()
assert gdf.geometry.geom_type.eq("Point").all()
assert gdf.crs.to_epsg() == 4326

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

gdf["year"] = gdf["event_time"].dt.year
gdf["month"] = gdf["event_time"].dt.month

lat = np.radians(gdf["latitude"])
lon = np.radians(gdf["longitude"])

gdf["sphere_x"] = np.cos(lat) * np.cos(lon)
gdf["sphere_y"] = np.cos(lat) * np.sin(lon)
gdf["sphere_z"] = np.sin(lat)

gdf["latitude_grid"] = (
    np.floor(gdf["latitude"] / 5) * 5
).clip(-90, 85)

gdf["longitude_grid"] = (
    np.floor(gdf["longitude"] / 5) * 5
).clip(-180, 175)

gdf["is_strong"] = gdf["magnitude"] >= 6
gdf["is_major"] = gdf["magnitude"] >= 7

gdf["has_pager_alert"] = gdf["alert"].isin(
    ["green", "yellow", "orange", "red"]
)

strong = gdf[gdf["is_strong"]].copy()
major = gdf[gdf["is_major"]].copy()
labelled = gdf[gdf["has_pager_alert"]].copy()

package = DATA / "earthquakes.gpkg"

if package.exists():
    package.unlink()

layers = {
    "all_earthquakes": gdf,
    "strong_earthquakes": strong,
    "major_earthquakes": major,
    "pager_labelled": labelled
}

for name, layer in layers.items():
    layer.to_file(
        package,
        layer=name,
        driver="GPKG"
    )

major.to_file(
    DATA / "major_earthquakes.geojson",
    driver="GeoJSON"
)

print(f"Total earthquakes: {len(gdf):,}")
print(f"Strong earthquakes: {len(strong):,}")
print(f"Major earthquakes: {len(major):,}")
print(f"Labelled earthquakes: {len(labelled):,}")
print("Geometry validation: PASSED")


# ==========================================================
# STEP 2: INTERACTIVE GLOBAL EARTHQUAKE MAP
# ==========================================================

heading("STEP 2 - INTERACTIVE GLOBAL EARTHQUAKE MAP")

world_map = folium.Map(
    location=[15, 0],
    zoom_start=2,
    tiles="OpenStreetMap",
    control_scale=True
)

Fullscreen().add_to(world_map)
MiniMap(toggle_display=True).add_to(world_map)

heat_layer = folium.FeatureGroup(
    name="Earthquake density (sampled)"
)

sample = gdf.sample(
    min(30000, len(gdf)),
    random_state=42
)

HeatMap(
    sample[["latitude", "longitude"]].values.tolist(),
    radius=8,
    blur=12,
    min_opacity=0.2
).add_to(heat_layer)

heat_layer.add_to(world_map)

major_layer = folium.FeatureGroup(
    name="Major earthquakes (M7+)"
)

markers = MarkerCluster().add_to(major_layer)

for row in major.itertuples():

    color = (
        "#EF4444" if row.magnitude >= 8
        else "#F97316"
    )

    popup = f"""
    <b>AEGIS AI Earthquake Intelligence</b><br>
    Location: {html.escape(str(row.place))}<br>
    Magnitude: {row.magnitude}<br>
    Depth: {row.depth_km:.2f} km<br>
    Date: {row.event_time}<br>
    PAGER: {html.escape(str(row.alert or 'Unknown'))}
    """

    folium.CircleMarker(
        location=[row.latitude, row.longitude],
        radius=5 + (row.magnitude - 7) * 4,
        color=color,
        fill=True,
        fill_opacity=0.8,
        popup=folium.Popup(popup, max_width=300)
    ).add_to(markers)

major_layer.add_to(world_map)

alert_layer = folium.FeatureGroup(
    name="Elevated PAGER alerts",
    show=False
)

elevated = labelled[
    labelled["alert"] != "green"
]

alert_colors = {
    "yellow": "#EAB308",
    "orange": "#F97316",
    "red": "#EF4444"
}

for row in elevated.itertuples():

    folium.CircleMarker(
        location=[row.latitude, row.longitude],
        radius=5,
        color=alert_colors[row.alert],
        fill=True,
        fill_opacity=0.8,
        tooltip=f"{row.alert.upper()} | M{row.magnitude}"
    ).add_to(alert_layer)

alert_layer.add_to(world_map)

folium.LayerControl(collapsed=False).add_to(world_map)

world_map.save(
    str(FIGURES / "global_earthquake_map.html")
)

print("Generated: global_earthquake_map.html")


# ==========================================================
# STEP 3: HAVERSINE DBSCAN SPATIAL CLUSTERING
# ==========================================================

heading("STEP 3 - SPATIAL CLUSTERING")

coordinates = np.radians(
    strong[["latitude", "longitude"]].to_numpy()
)

clustering = DBSCAN(
    eps=200 / EARTH_RADIUS,
    min_samples=5,
    metric="haversine",
    algorithm="ball_tree",
    n_jobs=-1
)

strong["cluster_id"] = clustering.fit_predict(
    coordinates
)

clustered = strong[strong["cluster_id"] >= 0]

clusters = clustered.groupby("cluster_id").agg(
    earthquake_count=("event_id", "count"),
    average_magnitude=("magnitude", "mean"),
    maximum_magnitude=("magnitude", "max"),
    average_depth=("depth_km", "mean"),
    center_x=("sphere_x", "mean"),
    center_y=("sphere_y", "mean"),
    center_z=("sphere_z", "mean")
).reset_index()

clusters["center_longitude"] = np.degrees(
    np.arctan2(
        clusters["center_y"],
        clusters["center_x"]
    )
)

clusters["center_latitude"] = np.degrees(
    np.arctan2(
        clusters["center_z"],
        np.hypot(
            clusters["center_x"],
            clusters["center_y"]
        )
    )
)

clusters = clusters.sort_values(
    "earthquake_count",
    ascending=False
)

clusters.to_csv(
    REPORTS / "spatial_cluster_statistics.csv",
    index=False
)

strong.drop(columns="geom").to_csv(
    DATA / "clustered_earthquakes.csv",
    index=False
)

cluster_map = folium.Map(
    location=[10, 0],
    zoom_start=2,
    tiles="OpenStreetMap"
)

palette = [
    "#38BDF8", "#F97316", "#22C55E",
    "#EAB308", "#A855F7", "#EC4899",
    "#2DD4BF", "#EF4444"
]

for row in strong.itertuples():

    color = (
        "#64748B" if row.cluster_id == -1
        else palette[row.cluster_id % len(palette)]
    )

    folium.CircleMarker(
        location=[row.latitude, row.longitude],
        radius=2.5,
        color=color,
        fill=True,
        fill_opacity=0.7,
        weight=1,
        tooltip=f"Cluster {row.cluster_id} | M{row.magnitude}"
    ).add_to(cluster_map)

cluster_map.save(
    str(FIGURES / "spatial_cluster_map.html")
)

plt.figure(figsize=(16, 8))

noise = strong[strong["cluster_id"] == -1]

plt.scatter(
    noise["longitude"],
    noise["latitude"],
    c="#64748B",
    s=4,
    alpha=0.35,
    label="Noise"
)

plt.scatter(
    clustered["longitude"],
    clustered["latitude"],
    c=clustered["cluster_id"],
    cmap="turbo",
    s=7,
    alpha=0.8
)

plt.xlim(-180, 180)
plt.ylim(-90, 90)
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("AEGIS AI | Global Seismic DBSCAN Clusters")
plt.legend()

save_plot("01_spatial_clusters.png")

print(f"Strong events analysed: {len(strong):,}")
print(f"Clusters identified: {len(clusters):,}")
print(f"Noise points: {len(noise):,}")


# ==========================================================
# STEP 4: AREA-NORMALIZED SEISMIC DENSITY
# ==========================================================

heading("STEP 4 - SEISMIC DENSITY ANALYSIS")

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

lat1 = np.radians(grid["latitude_grid"])
lat2 = np.radians(grid["latitude_grid"] + 5)

grid["area_km2"] = (
    EARTH_RADIUS**2 *
    np.radians(5) *
    np.abs(np.sin(lat2) - np.sin(lat1))
)

grid["events_per_10000_km2"] = (
    grid["earthquake_count"] /
    grid["area_km2"] * 10000
)

grid["annual_density"] = (
    grid["events_per_10000_km2"] / 26
)

grid = grid.sort_values(
    "events_per_10000_km2",
    ascending=False
)

grid.to_csv(
    REPORTS / "seismic_density_statistics.csv",
    index=False
)

geometry = [
    box(
        row.longitude_grid,
        row.latitude_grid,
        row.longitude_grid + 5,
        row.latitude_grid + 5
    )
    for row in grid.itertuples()
]

grid_gdf = gpd.GeoDataFrame(
    grid,
    geometry=geometry,
    crs="EPSG:4326"
)

grid_gdf.to_file(
    DATA / "seismic_density_grid.geojson",
    driver="GeoJSON"
)

density_map = folium.Map(
    location=[10, 0],
    zoom_start=2,
    tiles="OpenStreetMap"
)

import branca.colormap as cm

maximum = float(
    np.log1p(grid["events_per_10000_km2"]).max()
)

scale = cm.LinearColormap(
    ["#172554", "#2563EB", "#22D3EE",
     "#FACC15", "#F97316", "#EF4444"],
    vmin=0,
    vmax=maximum
)

scale.caption = "Log(1 + historical events per 10,000 km²)"

folium.GeoJson(
    grid_gdf.to_json(),
    name="Historical seismic density",
    style_function=lambda feature: {
        "fillColor": scale(
            np.log1p(
                feature["properties"]["events_per_10000_km2"]
            )
        ),
        "color": "#475569",
        "weight": 0.3,
        "fillOpacity": 0.75
    },
    tooltip=folium.GeoJsonTooltip(
        fields=[
            "earthquake_count",
            "maximum_magnitude",
            "events_per_10000_km2"
        ],
        aliases=[
            "Earthquake count:",
            "Maximum magnitude:",
            "Events per 10,000 km²:"
        ]
    )
).add_to(density_map)

scale.add_to(density_map)

density_map.save(
    str(FIGURES / "seismic_density_map.html")
)

fig, ax = plt.subplots(figsize=(17, 9))

grid_gdf.assign(
    log_density=np.log1p(
        grid_gdf["events_per_10000_km2"]
    )
).plot(
    column="log_density",
    cmap="inferno",
    legend=True,
    ax=ax,
    legend_kwds={
        "label": "Log(1 + events per 10,000 km²)"
    }
)

ax.set_xlim(-180, 180)
ax.set_ylim(-90, 90)
ax.set_title("AEGIS AI | Area-Normalized Seismic Density")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")

save_plot("02_seismic_density.png")

print(f"Occupied grid cells: {len(grid):,}")
print("Area normalization: COMPLETED")


# ==========================================================
# STEP 5: GEOGRAPHIC PROXIMITY INTELLIGENCE
# ==========================================================

heading("STEP 5 - GEOGRAPHIC PROXIMITY INTELLIGENCE")

cities = [
    ("Hyderabad", "India", 17.3850, 78.4867),
    ("Delhi", "India", 28.6139, 77.2090),
    ("Mumbai", "India", 19.0760, 72.8777),
    ("Bengaluru", "India", 12.9716, 77.5946),
    ("Chennai", "India", 13.0827, 80.2707),
    ("Kolkata", "India", 22.5726, 88.3639),
    ("Tokyo", "Japan", 35.6762, 139.6503),
    ("Jakarta", "Indonesia", -6.2088, 106.8456),
    ("Istanbul", "Türkiye", 41.0082, 28.9784),
    ("Kathmandu", "Nepal", 27.7172, 85.3240),
    ("Manila", "Philippines", 14.5995, 120.9842),
    ("Los Angeles", "USA", 34.0522, -118.2437),
    ("San Francisco", "USA", 37.7749, -122.4194),
    ("Mexico City", "Mexico", 19.4326, -99.1332),
    ("Santiago", "Chile", -33.4489, -70.6693),
    ("Lima", "Peru", -12.0464, -77.0428),
    ("Wellington", "New Zealand", -41.2866, 174.7756),
    ("Taipei", "Taiwan", 25.0330, 121.5654),
    ("Athens", "Greece", 37.9838, 23.7275),
    ("Rome", "Italy", 41.9028, 12.4964)
]

city_results = []

sql = text("""
WITH nearby AS (
    SELECT magnitude,
           ST_Distance(
               geom::geography,
               ST_SetSRID(
                   ST_MakePoint(:lon, :lat), 4326
               )::geography
           ) / 1000 AS distance_km
    FROM aegis.earthquakes
    WHERE ST_DWithin(
        geom::geography,
        ST_SetSRID(
            ST_MakePoint(:lon, :lat), 4326
        )::geography,
        1000000
    )
)
SELECT
    COUNT(*) FILTER (
        WHERE distance_km <= 100
    ) AS events_100km,
    COUNT(*) FILTER (
        WHERE distance_km <= 250
    ) AS events_250km,
    COUNT(*) FILTER (
        WHERE distance_km <= 500
    ) AS events_500km,
    COUNT(*) AS events_1000km,
    COUNT(*) FILTER (
        WHERE magnitude >= 6
        AND distance_km <= 500
    ) AS strong_events_500km,
    COUNT(*) FILTER (
        WHERE magnitude >= 7
        AND distance_km <= 500
    ) AS major_events_500km,
    MAX(magnitude) FILTER (
        WHERE distance_km <= 500
    ) AS maximum_magnitude_500km,
    MIN(distance_km) AS nearest_event_within_1000km
FROM nearby
""")

with engine.connect() as connection:

    for city, country, latitude, longitude in cities:

        result = connection.execute(
            sql,
            {"lat": latitude, "lon": longitude}
        ).mappings().one()

        city_results.append({
            "city": city,
            "country": country,
            "latitude": latitude,
            "longitude": longitude,
            **dict(result)
        })

        print(
            f"{city}: "
            f"{result['events_500km']:,} events within 500 km"
        )

city_df = pd.DataFrame(city_results)

city_df.to_csv(
    REPORTS / "city_proximity_analysis.csv",
    index=False
)


# ==========================================================
# STEP 6: HISTORICAL SEISMIC ACTIVITY INDEX
# ==========================================================

heading("STEP 6 - HISTORICAL SEISMIC ACTIVITY INDEX")

def normalize_log(series):

    values = np.log1p(series.fillna(0))
    maximum = values.max()

    return values / maximum if maximum > 0 else values


city_df["activity_index"] = 100 * (
    0.40 * normalize_log(city_df["events_500km"]) +
    0.35 * normalize_log(city_df["strong_events_500km"]) +
    0.25 * normalize_log(city_df["major_events_500km"])
)

city_df["activity_index"] = (
    city_df["activity_index"].round(2)
)

city_df = city_df.sort_values(
    "activity_index",
    ascending=False
)

city_df["rank"] = range(1, len(city_df) + 1)

city_df.to_csv(
    REPORTS / "city_seismic_activity_index.csv",
    index=False
)

city_map = folium.Map(
    location=[15, 0],
    zoom_start=2,
    tiles="OpenStreetMap"
)

activity_scale = cm.LinearColormap(
    ["#22C55E", "#EAB308", "#F97316", "#EF4444"],
    vmin=0,
    vmax=100
)

activity_scale.caption = "Relative historical activity index"

for row in city_df.itertuples():

    folium.CircleMarker(
        location=[row.latitude, row.longitude],
        radius=5 + row.activity_index / 10,
        color=activity_scale(row.activity_index),
        fill=True,
        fill_opacity=0.8,
        popup=folium.Popup(
            f"<b>{row.city}, {row.country}</b><br>"
            f"Activity index: {row.activity_index:.2f}<br>"
            f"Events within 500 km: {row.events_500km:,}<br>"
            f"Strong events: {row.strong_events_500km:,}<br>"
            "Historical activity only; not a hazard forecast.",
            max_width=300
        )
    ).add_to(city_map)

activity_scale.add_to(city_map)

city_map.save(
    str(FIGURES / "city_activity_map.html")
)

ranking = city_df.sort_values("activity_index")

plt.figure(figsize=(13, 10))

plt.barh(
    ranking["city"],
    ranking["activity_index"],
    color="#38BDF8"
)

plt.xlim(0, 105)
plt.xlabel("Relative historical activity index (0-100)")
plt.title("AEGIS AI | Historical Seismic Activity by City")

save_plot("03_city_activity_index.png")

plt.figure(figsize=(13, 10))

plt.barh(
    ranking["city"],
    ranking["events_500km"],
    color="#2DD4BF"
)

plt.xlabel("Recorded earthquakes within 500 km")
plt.title("AEGIS AI | City Earthquake Proximity Analysis")

save_plot("04_city_proximity.png")

print(
    city_df[
        ["rank", "city", "events_500km", "activity_index"]
    ].to_string(index=False)
)


# ==========================================================
# STEP 7: VALIDATION AND DOCUMENTATION
# ==========================================================

heading("STEP 7 - GEOSPATIAL VALIDATION")

checks = []

def check(name, condition):

    checks.append({
        "check": name,
        "passed": bool(condition)
    })

    print(
        f"{'PASS' if condition else 'FAIL'}: {name}"
    )


check("Expected record count", len(gdf) == 181597)
check("Unique event IDs", gdf["event_id"].is_unique)
check("Valid geometries", gdf.geometry.is_valid.all())
check("Correct CRS", gdf.crs.to_epsg() == 4326)
check("Grid count conservation",
      grid["earthquake_count"].sum() == len(gdf))
check("Positive grid areas", grid["area_km2"].gt(0).all())
check("Cluster assignment completeness",
      strong["cluster_id"].notna().all())
check("City count", len(city_df) == 20)
check("Activity index bounds",
      city_df["activity_index"].between(0, 100).all())
check("Proximity count ordering",
      (
          (city_df["events_100km"] <= city_df["events_250km"]) &
          (city_df["events_250km"] <= city_df["events_500km"]) &
          (city_df["events_500km"] <= city_df["events_1000km"])
      ).all())

for name, original in layers.items():

    exported = gpd.read_file(package, layer=name)

    check(
        f"GeoPackage layer: {name}",
        len(exported) == len(original) and
        exported.geometry.is_valid.all() and
        exported.crs.to_epsg() == 4326
    )

expected_maps = [
    "global_earthquake_map.html",
    "spatial_cluster_map.html",
    "seismic_density_map.html",
    "city_activity_map.html"
]

for name in expected_maps:

    path = FIGURES / name

    check(
        f"Interactive map: {name}",
        path.exists() and path.stat().st_size > 1000
    )

from PIL import Image

expected_plots = [
    "01_spatial_clusters.png",
    "02_seismic_density.png",
    "03_city_activity_index.png",
    "04_city_proximity.png"
]

for name in expected_plots:

    try:
        with Image.open(FIGURES / name) as image:
            image.verify()
        valid = True
    except Exception:
        valid = False

    check(f"Visualization: {name}", valid)

validation = pd.DataFrame(checks)

validation.to_csv(
    REPORTS / "geospatial_validation.csv",
    index=False
)

assert validation["passed"].all(), "Validation failed"

summary = f"""# AEGIS AI - Geospatial Intelligence Report

## Dataset

- Earthquakes: {len(gdf):,}
- Strong earthquakes: {len(strong):,}
- Major earthquakes: {len(major):,}
- Spatial reference system: EPSG:4326
- Historical period: 2000-2025 UTC

## Spatial Clustering

- Algorithm: DBSCAN
- Distance metric: Haversine
- Neighborhood radius: 200 km
- Minimum samples: 5
- Clusters identified: {len(clusters)}
- Noise points: {len(noise)}

## Geographic Density

- Grid resolution: 5 degrees
- Occupied cells: {len(grid)}
- Density normalized by spherical cell area
- Units: recorded events per 10,000 square kilometres

## Proximity Intelligence

- Cities analysed: {len(city_df)}
- Search radii: 100, 250, 500 and 1000 km
- Distance calculation: PostGIS geography

## Historical Activity Index

The index combines log-normalized historical event counts,
strong earthquake counts and major earthquake counts within
500 km of each city.

Weights: 40%, 35% and 25%, respectively.

This is a project-defined descriptive index relative to the
selected cities, not a validated seismic hazard or risk score.

## Limitations

- Historical earthquake frequency does not predict future events.
- Catalog completeness varies across geography and time.
- DBSCAN results depend on selected parameters.
- Spatial clusters are not validated tectonic fault boundaries.
- Heatmap uses a reproducible random sample of 30,000 events.
- Five-degree cells differ in shape despite area normalization.
- City analysis does not incorporate population, building
  vulnerability, infrastructure or emergency preparedness.
- Interactive maps require internet access for map tiles
  and browser-loaded dependencies.
- AEGIS AI is a research prototype, not an operational
  disaster warning system.

## Validation

- Checks passed: {validation["passed"].sum()}/{len(validation)}

## Interactive Maps

"""

for name in expected_maps:
    summary += f"- [{name}](figures/geospatial/{name})\n"

summary += "\n## Visualization Gallery\n\n"

for name in expected_plots:
    summary += f"![{name}](figures/geospatial/{name})\n\n"

(REPORTS / "GEOSPATIAL_REPORT.md").write_text(
    summary,
    encoding="utf-8"
)

heading("PHASE 5 - EXECUTION SUMMARY")

print(f"Earthquakes processed: {len(gdf):,}")
print(f"Spatial clusters: {len(clusters):,}")
print(f"Geographic grid cells: {len(grid):,}")
print(f"Cities analysed: {len(city_df)}")
print(f"Interactive maps: {len(expected_maps)}")
print(f"Static visualizations: {len(expected_plots)}")
print(f"Validation checks: {validation['passed'].sum()}/{len(validation)}")
print(f"Execution time: {time.perf_counter()-START:.2f} seconds")
print("PHASE 5 COMPLETE")
print("=" * 65)
