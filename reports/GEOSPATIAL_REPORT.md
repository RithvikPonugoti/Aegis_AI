# AEGIS AI - Geospatial Intelligence Report

## Dataset

- Earthquakes: 181,597
- Strong earthquakes: 3,874
- Major earthquakes: 387
- Spatial reference system: EPSG:4326
- Historical period: 2000-2025 UTC

## Spatial Clustering

- Algorithm: DBSCAN
- Distance metric: Haversine
- Neighborhood radius: 200 km
- Minimum samples: 5
- Clusters identified: 64
- Noise points: 399

## Geographic Density

- Grid resolution: 5 degrees
- Occupied cells: 1198
- Density normalized by spherical cell area
- Units: recorded events per 10,000 square kilometres

## Proximity Intelligence

- Cities analysed: 20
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

- Checks passed: 22/22

## Interactive Maps

- [global_earthquake_map.html](figures/geospatial/global_earthquake_map.html)
- [spatial_cluster_map.html](figures/geospatial/spatial_cluster_map.html)
- [seismic_density_map.html](figures/geospatial/seismic_density_map.html)
- [city_activity_map.html](figures/geospatial/city_activity_map.html)

## Visualization Gallery

![01_spatial_clusters.png](figures/geospatial/01_spatial_clusters.png)

![02_seismic_density.png](figures/geospatial/02_seismic_density.png)

![03_city_activity_index.png](figures/geospatial/03_city_activity_index.png)

![04_city_proximity.png](figures/geospatial/04_city_proximity.png)

