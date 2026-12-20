import sys
from pathlib import Path

import pytest
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from database import engine

EXPECTED_RECORDS = 181597


@pytest.fixture(scope="module")
def conn():
    with engine.connect() as connection:
        yield connection


def scalar(conn, query):
    return conn.execute(text(query)).scalar()


def test_database_connection(conn):
    assert scalar(conn, "SELECT 1") == 1


def test_database_name(conn):
    assert scalar(conn, "SELECT current_database()") == "aegis_ai"


def test_postgis_extension(conn):
    assert scalar(conn, "SELECT PostGIS_Version()")


def test_earthquake_table_exists(conn):
    assert scalar(conn, """
        SELECT to_regclass('aegis.earthquakes')
    """) is not None


def test_total_records(conn):
    assert scalar(conn, """
        SELECT COUNT(*) FROM aegis.earthquakes
    """) == EXPECTED_RECORDS


def test_unique_event_ids(conn):
    assert scalar(conn, """
        SELECT COUNT(DISTINCT event_id)
        FROM aegis.earthquakes
    """) == EXPECTED_RECORDS


def test_valid_coordinates(conn):
    assert scalar(conn, """
        SELECT COUNT(*)
        FROM aegis.earthquakes
        WHERE latitude NOT BETWEEN -90 AND 90
           OR longitude NOT BETWEEN -180 AND 180
    """) == 0


def test_valid_magnitude(conn):
    assert scalar(conn, """
        SELECT COUNT(*)
        FROM aegis.earthquakes
        WHERE magnitude NOT BETWEEN 4.5 AND 10
    """) == 0


def test_geometry_completeness(conn):
    assert scalar(conn, """
        SELECT COUNT(geom)
        FROM aegis.earthquakes
    """) == EXPECTED_RECORDS


def test_geometry_validity(conn):
    assert scalar(conn, """
        SELECT COUNT(*)
        FROM aegis.earthquakes
        WHERE NOT ST_IsValid(geom)
           OR ST_IsEmpty(geom)
    """) == 0


def test_spatial_reference_system(conn):
    assert scalar(conn, """
        SELECT COUNT(*)
        FROM aegis.earthquakes
        WHERE ST_SRID(geom) <> 4326
    """) == 0


def test_geometry_coordinate_consistency(conn):
    assert scalar(conn, """
        SELECT COUNT(*)
        FROM aegis.earthquakes
        WHERE ABS(ST_X(geom) - longitude) > 0.000001
           OR ABS(ST_Y(geom) - latitude) > 0.000001
    """) == 0


def test_temporal_coverage(conn):
    assert scalar(conn, """
        SELECT COUNT(*)
        FROM aegis.earthquakes
        WHERE event_time < TIMESTAMPTZ '2000-01-01 00:00:00+00'
           OR event_time >= TIMESTAMPTZ '2026-01-01 00:00:00+00'
    """) == 0


def test_pager_label_count(conn):
    assert scalar(conn, """
        SELECT COUNT(*)
        FROM aegis.earthquakes
        WHERE alert IS NOT NULL
    """) == 8450


def test_elevated_alert_count(conn):
    assert scalar(conn, """
        SELECT COUNT(*)
        FROM aegis.earthquakes
        WHERE alert IN ('yellow', 'orange', 'red')
    """) == 369


def test_spatial_distance_accuracy(conn):
    distance = scalar(conn, """
        SELECT ST_Distance(
            ST_SetSRID(
                ST_MakePoint(78.4867, 17.3850), 4326
            )::geography,
            ST_SetSRID(
                ST_MakePoint(77.5946, 12.9716), 4326
            )::geography
        ) / 1000
    """)

    assert distance == pytest.approx(497.66, abs=0.1)


def test_hyderabad_proximity_query(conn):
    assert scalar(conn, """
        SELECT COUNT(*)
        FROM aegis.earthquakes
        WHERE ST_DWithin(
            geom::geography,
            ST_SetSRID(
                ST_MakePoint(78.4867, 17.3850), 4326
            )::geography,
            500000
        )
    """) == 8


def test_analytical_views(conn):
    queries = [
        "SELECT total_earthquakes FROM aegis.v_earthquake_summary",
        "SELECT SUM(earthquake_count) FROM aegis.v_yearly_statistics",
        "SELECT SUM(earthquake_count) FROM aegis.v_monthly_statistics",
        "SELECT SUM(earthquake_count) FROM aegis.v_magnitude_distribution",
        "SELECT SUM(earthquake_count) FROM aegis.v_depth_distribution",
        "SELECT SUM(earthquake_count) FROM aegis.v_alert_statistics"
    ]

    for query in queries:
        assert scalar(conn, query) == EXPECTED_RECORDS


def test_materialized_grid(conn):
    assert scalar(conn, """
        SELECT COUNT(*) FROM aegis.mv_seismic_grid
    """) == 1200

    assert scalar(conn, """
        SELECT SUM(earthquake_count)
        FROM aegis.mv_seismic_grid
    """) == EXPECTED_RECORDS


def test_database_indexes(conn):
    indexes = conn.execute(text("""
        SELECT indexname
        FROM pg_indexes
        WHERE schemaname = 'aegis'
    """)).scalars().all()

    expected = {
        "earthquakes_pkey",
        "idx_earthquakes_geom",
        "idx_earthquakes_geography",
        "idx_earthquakes_time",
        "idx_earthquakes_magnitude",
        "idx_earthquakes_alert",
        "idx_seismic_grid_unique",
        "idx_seismic_grid_count"
    }

    assert expected.issubset(set(indexes))
