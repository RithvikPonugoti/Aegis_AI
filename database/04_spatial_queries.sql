\echo '============================================================'
\echo 'AEGIS AI - SPATIAL INTELLIGENCE'
\echo '============================================================'

\echo '1. Top 10 Strongest Earthquakes'

SELECT
    event_id,
    event_time,
    place,
    magnitude,
    depth_km
FROM aegis.earthquakes
ORDER BY magnitude DESC
LIMIT 10;

\echo '2. Earthquakes Within 500 km of Hyderabad'

SELECT
    place,
    event_time,
    magnitude,
    ROUND(
        (ST_Distance(
            geom::geography,
            ST_SetSRID(
                ST_MakePoint(78.4867, 17.3850), 4326
            )::geography
        ) / 1000)::numeric, 2
    ) AS distance_km
FROM aegis.earthquakes
WHERE ST_DWithin(
    geom::geography,
    ST_SetSRID(
        ST_MakePoint(78.4867, 17.3850), 4326
    )::geography,
    500000
)
ORDER BY distance_km
LIMIT 20;

\echo '3. Earthquakes Within 1000 km of Major Indian Cities'

WITH cities(name, longitude, latitude) AS (
    VALUES
        ('Hyderabad', 78.4867, 17.3850),
        ('Delhi', 77.2090, 28.6139),
        ('Mumbai', 72.8777, 19.0760),
        ('Bengaluru', 77.5946, 12.9716),
        ('Chennai', 80.2707, 13.0827),
        ('Kolkata', 88.3639, 22.5726)
)
SELECT
    c.name AS city,
    COUNT(e.event_id) AS earthquake_count,
    MAX(e.magnitude) AS maximum_magnitude,
    ROUND(AVG(e.magnitude)::numeric, 2) AS average_magnitude
FROM cities c
LEFT JOIN aegis.earthquakes e
ON ST_DWithin(
    e.geom::geography,
    ST_SetSRID(
        ST_MakePoint(c.longitude, c.latitude), 4326
    )::geography,
    1000000
)
GROUP BY c.name
ORDER BY earthquake_count DESC;

\echo '4. Global Seismic Activity Grid'

SELECT
    FLOOR(latitude / 5) * 5 AS latitude_grid,
    FLOOR(longitude / 5) * 5 AS longitude_grid,
    COUNT(*) AS earthquake_count,
    ROUND(AVG(magnitude)::numeric, 2) AS average_magnitude,
    MAX(magnitude) AS maximum_magnitude
FROM aegis.earthquakes
GROUP BY 1, 2
ORDER BY earthquake_count DESC
LIMIT 15;

\echo '5. Annual Major Earthquake Activity'

SELECT
    EXTRACT(
        YEAR FROM event_time AT TIME ZONE 'UTC'
    )::integer AS year,
    COUNT(*) AS total_earthquakes,
    COUNT(*) FILTER (
        WHERE magnitude >= 7
    ) AS major_earthquakes,
    COUNT(*) FILTER (
        WHERE magnitude >= 8
    ) AS great_earthquakes
FROM aegis.earthquakes
GROUP BY 1
ORDER BY 1;

\echo '6. Geographic Clustering of Strong Earthquakes'

WITH clustered AS (
    SELECT
        event_id,
        magnitude,
        geom,
        ST_ClusterDBSCAN(
            ST_Transform(geom, 3857),
            eps := 200000,
            minpoints := 5
        ) OVER (ORDER BY event_id) AS cluster_id
    FROM aegis.earthquakes
    WHERE magnitude >= 6
      AND ABS(latitude) <= 70
)
SELECT
    cluster_id,
    COUNT(*) AS earthquake_count,
    ROUND(AVG(magnitude)::numeric, 2) AS average_magnitude,
    MAX(magnitude) AS maximum_magnitude,
    ROUND(AVG(ST_Y(geom))::numeric, 3) AS center_latitude,
    ROUND(AVG(ST_X(geom))::numeric, 3) AS center_longitude
FROM clustered
WHERE cluster_id IS NOT NULL
GROUP BY cluster_id
ORDER BY earthquake_count DESC
LIMIT 15;

\echo '============================================================'
\echo 'SPATIAL INTELLIGENCE QUERIES COMPLETE'
\echo '============================================================'
