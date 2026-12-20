from sqlalchemy import text
from database import engine

with engine.connect() as conn:
    version = conn.execute(
        text("SELECT version()")
    ).scalar()

    postgis = conn.execute(
        text("SELECT PostGIS_Version()")
    ).scalar()

    distance = conn.execute(text("""
        SELECT ST_Distance(
            ST_MakePoint(78.4867, 17.3850)::geography,
            ST_MakePoint(77.5946, 12.9716)::geography
        ) / 1000
    """)).scalar()

    print("=" * 50)
    print("AEGIS AI - DATABASE VALIDATION")
    print("=" * 50)
    print("Database connection: SUCCESS")
    print("PostgreSQL:", version)
    print("PostGIS:", postgis)
    print(f"Spatial distance: {distance:.2f} km")
    print("Spatial query: SUCCESS")
    print("=" * 50)
