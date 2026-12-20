\echo '============================================================'
\echo 'AEGIS AI - DATABASE INTEGRITY VALIDATION'
\echo '============================================================'

\echo '1. Record Count'

SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT event_id) AS unique_events,
    COUNT(*) - COUNT(DISTINCT event_id) AS duplicates
FROM aegis.earthquakes;

\echo '2. Spatial Geometry Validation'

SELECT
    COUNT(*) AS total_records,
    COUNT(geom) AS spatial_records,
    COUNT(*) FILTER (
        WHERE geom IS NULL
    ) AS missing_geometries,
    COUNT(*) FILTER (
        WHERE NOT ST_IsValid(geom)
    ) AS invalid_geometries,
    COUNT(*) FILTER (
        WHERE ST_SRID(geom) != 4326
    ) AS invalid_srid
FROM aegis.earthquakes;

\echo '3. Coordinate Consistency'

SELECT COUNT(*) AS coordinate_mismatches
FROM aegis.earthquakes
WHERE ABS(ST_X(geom) - longitude) > 0.00000001
   OR ABS(ST_Y(geom) - latitude) > 0.00000001;

\echo '4. Temporal Coverage'

SELECT
    MIN(event_time) AS earliest_event,
    MAX(event_time) AS latest_event,
    COUNT(DISTINCT EXTRACT(
        YEAR FROM event_time AT TIME ZONE 'UTC'
    )) AS total_years
FROM aegis.earthquakes;

\echo '5. Seismic Statistics'

SELECT
    MIN(magnitude) AS minimum_magnitude,
    MAX(magnitude) AS maximum_magnitude,
    ROUND(AVG(magnitude)::numeric, 3) AS average_magnitude,
    MIN(depth_km) AS minimum_depth,
    MAX(depth_km) AS maximum_depth
FROM aegis.earthquakes;

\echo '6. PAGER Alert Distribution'

SELECT
    COALESCE(alert, 'Unknown') AS alert_category,
    COUNT(*) AS earthquake_count
FROM aegis.earthquakes
GROUP BY alert
ORDER BY earthquake_count DESC;

\echo '7. Database Storage'

SELECT
    pg_size_pretty(
        pg_relation_size('aegis.earthquakes')
    ) AS table_size,
    pg_size_pretty(
        pg_indexes_size('aegis.earthquakes')
    ) AS index_size,
    pg_size_pretty(
        pg_total_relation_size('aegis.earthquakes')
    ) AS total_size;

\echo '8. Automated Integrity Assertions'

DO $$
BEGIN

    IF (SELECT COUNT(*) FROM aegis.earthquakes) != 181597 THEN
        RAISE EXCEPTION 'Record count mismatch';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM aegis.earthquakes
        WHERE geom IS NULL
           OR NOT ST_IsValid(geom)
           OR ST_SRID(geom) != 4326
           OR ST_IsEmpty(geom)
           OR ABS(ST_X(geom) - longitude) > 0.00000001
           OR ABS(ST_Y(geom) - latitude) > 0.00000001
    ) THEN
        RAISE EXCEPTION 'Spatial validation failed';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM aegis.earthquakes
        WHERE event_time < '2000-01-01 00:00:00+00'
           OR event_time >= '2026-01-01 00:00:00+00'
    ) THEN
        RAISE EXCEPTION 'Timestamp validation failed';
    END IF;

    IF (SELECT COUNT(*) FROM aegis.earthquakes
        WHERE alert IS NOT NULL) != 8450 THEN
        RAISE EXCEPTION 'PAGER label count mismatch';
    END IF;

    RAISE NOTICE 'ALL DATABASE INTEGRITY ASSERTIONS PASSED';

END $$;

\echo '============================================================'
\echo 'DATABASE VALIDATION COMPLETE'
\echo '============================================================'
