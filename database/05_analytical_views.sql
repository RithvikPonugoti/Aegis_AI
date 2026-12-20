BEGIN;

CREATE OR REPLACE VIEW aegis.v_earthquake_summary AS
SELECT
    COUNT(*) AS total_earthquakes,
    MIN(event_time) AS earliest_event,
    MAX(event_time) AS latest_event,
    ROUND(AVG(magnitude)::numeric, 3) AS average_magnitude,
    MAX(magnitude) AS maximum_magnitude,
    ROUND(AVG(depth_km)::numeric, 2) AS average_depth,
    COUNT(*) FILTER (
        WHERE magnitude >= 7
    ) AS major_earthquakes,
    COUNT(*) FILTER (
        WHERE tsunami = 1
    ) AS tsunami_flagged_events,
    COUNT(*) FILTER (
        WHERE alert IS NOT NULL
    ) AS labelled_events,
    COUNT(*) FILTER (
        WHERE alert IN ('yellow', 'orange', 'red')
    ) AS elevated_alert_events
FROM aegis.earthquakes;


CREATE OR REPLACE VIEW aegis.v_yearly_statistics AS
SELECT
    EXTRACT(
        YEAR FROM event_time AT TIME ZONE 'UTC'
    )::integer AS year,
    COUNT(*) AS earthquake_count,
    ROUND(AVG(magnitude)::numeric, 3) AS average_magnitude,
    MAX(magnitude) AS maximum_magnitude,
    ROUND(AVG(depth_km)::numeric, 2) AS average_depth,
    COUNT(*) FILTER (
        WHERE magnitude >= 7
    ) AS major_earthquakes,
    COUNT(*) FILTER (
        WHERE tsunami = 1
    ) AS tsunami_flagged_events
FROM aegis.earthquakes
GROUP BY 1;


CREATE OR REPLACE VIEW aegis.v_monthly_statistics AS
SELECT
    DATE_TRUNC(
        'month', event_time AT TIME ZONE 'UTC'
    )::date AS month,
    COUNT(*) AS earthquake_count,
    ROUND(AVG(magnitude)::numeric, 3) AS average_magnitude,
    MAX(magnitude) AS maximum_magnitude,
    COUNT(*) FILTER (
        WHERE magnitude >= 6
    ) AS strong_earthquakes
FROM aegis.earthquakes
GROUP BY 1;


CREATE OR REPLACE VIEW aegis.v_magnitude_distribution AS
SELECT
    CASE
        WHEN magnitude < 5 THEN '4.5-4.9'
        WHEN magnitude < 6 THEN '5.0-5.9'
        WHEN magnitude < 7 THEN '6.0-6.9'
        WHEN magnitude < 8 THEN '7.0-7.9'
        ELSE '8.0+'
    END AS magnitude_category,
    COUNT(*) AS earthquake_count,
    ROUND(AVG(depth_km)::numeric, 2) AS average_depth
FROM aegis.earthquakes
GROUP BY 1;


CREATE OR REPLACE VIEW aegis.v_depth_distribution AS
SELECT
    CASE
        WHEN depth_km < 70 THEN 'Shallow'
        WHEN depth_km < 300 THEN 'Intermediate'
        ELSE 'Deep'
    END AS depth_category,
    COUNT(*) AS earthquake_count,
    ROUND(AVG(magnitude)::numeric, 3) AS average_magnitude
FROM aegis.earthquakes
GROUP BY 1;


CREATE OR REPLACE VIEW aegis.v_alert_statistics AS
SELECT
    COALESCE(alert, 'Unknown') AS alert_category,
    COUNT(*) AS earthquake_count,
    ROUND(AVG(magnitude)::numeric, 3) AS average_magnitude,
    ROUND(AVG(depth_km)::numeric, 2) AS average_depth
FROM aegis.earthquakes
GROUP BY 1;


CREATE MATERIALIZED VIEW IF NOT EXISTS aegis.mv_seismic_grid AS
SELECT
    FLOOR(latitude / 5)::integer * 5 AS latitude_grid,
    FLOOR(longitude / 5)::integer * 5 AS longitude_grid,
    COUNT(*) AS earthquake_count,
    ROUND(AVG(magnitude)::numeric, 3) AS average_magnitude,
    MAX(magnitude) AS maximum_magnitude,
    ROUND(AVG(depth_km)::numeric, 2) AS average_depth,
    COUNT(*) FILTER (
        WHERE magnitude >= 6
    ) AS strong_earthquakes
FROM aegis.earthquakes
GROUP BY 1, 2;


CREATE UNIQUE INDEX IF NOT EXISTS idx_seismic_grid_unique
ON aegis.mv_seismic_grid (
    latitude_grid,
    longitude_grid
);


CREATE INDEX IF NOT EXISTS idx_seismic_grid_count
ON aegis.mv_seismic_grid (earthquake_count DESC);

REFRESH MATERIALIZED VIEW aegis.mv_seismic_grid;

COMMIT;
