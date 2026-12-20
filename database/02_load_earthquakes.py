import sys
import time
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from database import engine

INPUT = ROOT / "data/processed/earthquakes_cleaned.csv"

columns = [
    "event_id", "time", "latitude", "longitude",
    "depth_km", "magnitude", "magnitude_type",
    "place", "tsunami", "felt", "cdi", "mmi",
    "alert", "significance", "gap", "rms",
    "nst", "status"
]

print("=" * 65)
print("AEGIS AI - POSTGRESQL BULK DATA LOADING")
print("=" * 65)

start = time.perf_counter()

df = pd.read_csv(INPUT, usecols=columns, low_memory=False)
df = df[columns]

for col in ["felt", "nst", "significance", "tsunami"]:
    df[col] = df[col].astype("Int64")

print(f"Source records: {len(df):,}")

conn = engine.raw_connection()

try:
    with conn.cursor() as cur:

        cur.execute("""
            CREATE TEMP TABLE earthquake_stage
            (LIKE aegis.earthquakes INCLUDING DEFAULTS)
            ON COMMIT DROP
        """)

        print("Temporary staging table: CREATED")

        db_columns = [
            "event_time" if c == "time" else c
            for c in columns
        ]

        copy_sql = (
            "COPY earthquake_stage ("
            + ", ".join(db_columns)
            + ") FROM STDIN"
        )

        with cur.copy(copy_sql) as copy:
            for row in df.itertuples(index=False, name=None):
                copy.write_row(tuple(
                    None if pd.isna(v) else v
                    for v in row
                ))

        cur.execute("SELECT COUNT(*) FROM earthquake_stage")
        staged = cur.fetchone()[0]

        print(f"Staged records: {staged:,}")

        assert staged == len(df)

        names = ", ".join(db_columns)

        updates = ", ".join(
            f"{c} = EXCLUDED.{c}"
            for c in db_columns
            if c != "event_id"
        )

        cur.execute(f"""
            INSERT INTO aegis.earthquakes ({names})
            SELECT {names}
            FROM earthquake_stage
            ON CONFLICT (event_id)
            DO UPDATE SET {updates}
        """)

        cur.execute("SELECT COUNT(*) FROM aegis.earthquakes")
        total = cur.fetchone()[0]

        cur.execute("""
            SELECT COUNT(*)
            FROM aegis.earthquakes
            WHERE geom IS NOT NULL
        """)

        spatial = cur.fetchone()[0]

        assert total == len(df)
        assert spatial == total

        cur.execute("ANALYZE aegis.earthquakes")

    conn.commit()

except Exception:
    conn.rollback()
    raise

finally:
    conn.close()

elapsed = time.perf_counter() - start

print(f"Database records: {total:,}")
print(f"Spatial geometries: {spatial:,}")
print(f"Execution time: {elapsed:.2f} seconds")
print(f"Processing speed: {total / elapsed:,.0f} records/sec")

print("=" * 65)
print("BULK DATA LOADING COMPLETE")
print("=" * 65)
