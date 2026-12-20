BEGIN;

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE SCHEMA IF NOT EXISTS aegis;

CREATE TABLE IF NOT EXISTS aegis.earthquakes (
    event_id TEXT PRIMARY KEY,
    event_time TIMESTAMPTZ NOT NULL,
    latitude DOUBLE PRECISION NOT NULL
        CHECK (latitude BETWEEN -90 AND 90),
    longitude DOUBLE PRECISION NOT NULL
        CHECK (longitude BETWEEN -180 AND 180),
    depth_km DOUBLE PRECISION NOT NULL
        CHECK (depth_km <= 800),
    magnitude DOUBLE PRECISION NOT NULL
        CHECK (magnitude BETWEEN 4.5 AND 10),
    magnitude_type TEXT,
    place TEXT,
    tsunami SMALLINT NOT NULL
        CHECK (tsunami IN (0, 1)),
    felt INTEGER,
    cdi DOUBLE PRECISION,
    mmi DOUBLE PRECISION,
    alert TEXT
        CHECK (alert IN ('green', 'yellow', 'orange', 'red')),
    significance INTEGER,
    gap DOUBLE PRECISION,
    rms DOUBLE PRECISION,
    nst INTEGER,
    status TEXT,
    geom GEOMETRY(Point, 4326)
        GENERATED ALWAYS AS (
            ST_SetSRID(
                ST_MakePoint(longitude, latitude),
                4326
            )
        ) STORED
);

CREATE INDEX IF NOT EXISTS idx_earthquakes_geom
ON aegis.earthquakes USING GIST (geom);

CREATE INDEX IF NOT EXISTS idx_earthquakes_geography
ON aegis.earthquakes USING GIST ((geom::geography));

CREATE INDEX IF NOT EXISTS idx_earthquakes_time
ON aegis.earthquakes (event_time);

CREATE INDEX IF NOT EXISTS idx_earthquakes_magnitude
ON aegis.earthquakes (magnitude);

CREATE INDEX IF NOT EXISTS idx_earthquakes_alert
ON aegis.earthquakes (alert);

COMMIT;
