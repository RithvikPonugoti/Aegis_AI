import sys
import json
import logging
from pathlib import Path
from functools import lru_cache
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, ConfigDict
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from database import engine

REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("aegis")

app = FastAPI(
    title="AEGIS AI",
    description=(
        "Global Disaster Intelligence and Emergency "
        "Response Optimization Research API"
    ),
    version="1.0.0"
)

DISCLAIMER = (
    "Research prototype. Not an operational "
    "earthquake warning or emergency response system."
)


# ==========================================================
# REQUEST VALIDATION
# ==========================================================

class EarthquakeInput(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    magnitude: float = Field(ge=4.5, le=10)
    depth_km: float = Field(ge=-10, le=800)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


# ==========================================================
# SHARED SERVICES
# ==========================================================

def clean_json(data):

    return json.loads(
        json.dumps(
            data,
            default=str,
            allow_nan=False
        )
    )


def read_report(filename):

    path = REPORTS / filename

    if not path.exists():

        raise HTTPException(
            status_code=503,
            detail=f"Required report unavailable: {filename}"
        )

    df = pd.read_csv(path)

    return json.loads(
        df.to_json(
            orient="records",
            date_format="iso"
        )
    )


def execute_query(query, parameters=None):

    try:

        with engine.connect() as connection:

            result = connection.execute(
                text(query),
                parameters or {}
            )

            return clean_json([
                dict(row)
                for row in result.mappings()
            ])

    except Exception:

        logger.exception("Database query failed")

        raise HTTPException(
            status_code=503,
            detail="Database service unavailable"
        )


@lru_cache(maxsize=1)
def load_model():

    path = MODELS / "best_model.joblib"

    if not path.exists():

        raise HTTPException(
            status_code=503,
            detail="Trained model unavailable"
        )

    return joblib.load(path)


def prepare_features(data):

    lat = np.radians(data.latitude)
    lon = np.radians(data.longitude)

    return pd.DataFrame([{
        "magnitude": data.magnitude,
        "depth_km": data.depth_km,
        "sphere_x": np.cos(lat) * np.cos(lon),
        "sphere_y": np.cos(lat) * np.sin(lon),
        "sphere_z": np.sin(lat)
    }])


# ==========================================================
# ROOT AND HEALTH ENDPOINTS
# ==========================================================

@app.get("/")
def root():

    return {
        "project": "AEGIS AI",
        "version": "1.0.0",
        "description": (
            "Global Disaster Intelligence and "
            "Emergency Response Optimization"
        ),
        "documentation": "/docs",
        "disclaimer": DISCLAIMER
    }


@app.get("/health")
def health():

    database_ok = False

    try:

        with engine.connect() as connection:

            database_ok = (
                connection.execute(
                    text("SELECT 1")
                ).scalar() == 1
            )

    except Exception:

        logger.exception("Database health check failed")

    components = {
        "database": database_ok,

        "machine_learning":
            (MODELS / "best_model.joblib").exists(),

        "geospatial":
            (REPORTS / "city_seismic_activity_index.csv").exists(),

        "optimization":
            (REPORTS / "optimization_comparison.csv").exists(),

        "explainability":
            (REPORTS / "shap_feature_importance.csv").exists()
    }

    return {
        "status": (
            "healthy" if all(components.values())
            else "degraded"
        ),
        "components": components,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


# ==========================================================
# EARTHQUAKE INTELLIGENCE
# ==========================================================

@app.get("/api/summary")
def earthquake_summary():

    result = execute_query("""
        SELECT *
        FROM aegis.v_earthquake_summary
    """)

    return result[0]


@app.get("/api/earthquakes")
def earthquakes(

    min_magnitude: float = Query(
        default=4.5, ge=4.5, le=10
    ),

    max_magnitude: float = Query(
        default=10, ge=4.5, le=10
    ),

    start_year: int = Query(
        default=2000, ge=2000, le=2025
    ),

    end_year: int = Query(
        default=2025, ge=2000, le=2025
    ),

    limit: int = Query(
        default=100, ge=1, le=1000
    ),

    offset: int = Query(
        default=0, ge=0, le=181597
    )
):

    if min_magnitude > max_magnitude:

        raise HTTPException(
            status_code=422,
            detail="Invalid magnitude range"
        )

    if start_year > end_year:

        raise HTTPException(
            status_code=422,
            detail="Invalid year range"
        )

    result = execute_query("""
        SELECT
            event_id,
            event_time,
            latitude,
            longitude,
            magnitude,
            depth_km,
            place,
            alert,
            tsunami
        FROM aegis.earthquakes
        WHERE magnitude BETWEEN :min_mag AND :max_mag
        AND event_time >= :start_date
        AND event_time < :end_date
        ORDER BY event_time DESC, event_id
        LIMIT :limit OFFSET :offset
    """, {
        "min_mag": min_magnitude,
        "max_mag": max_magnitude,
        "start_date": datetime(
            start_year, 1, 1, tzinfo=timezone.utc
        ),
        "end_date": datetime(
            end_year + 1, 1, 1, tzinfo=timezone.utc
        ),
        "limit": limit,
        "offset": offset
    })

    return {
        "returned_records": len(result),
        "limit": limit,
        "offset": offset,
        "earthquakes": result
    }


# ==========================================================
# SPATIAL PROXIMITY SEARCH
# ==========================================================

@app.get("/api/nearby")
def nearby(

    latitude: float = Query(ge=-90, le=90),

    longitude: float = Query(ge=-180, le=180),

    radius_km: float = Query(
        default=500, gt=0, le=2000
    ),

    min_magnitude: float = Query(
        default=4.5, ge=4.5, le=10
    ),

    limit: int = Query(
        default=100, ge=1, le=1000
    )
):

    result = execute_query("""
        SELECT
            event_id,
            event_time,
            latitude,
            longitude,
            magnitude,
            depth_km,
            place,
            alert,
            ST_Distance(
                geom::geography,
                ST_SetSRID(
                    ST_MakePoint(:lon, :lat),
                    4326
                )::geography
            ) / 1000 AS distance_km
        FROM aegis.earthquakes
        WHERE ST_DWithin(
            geom::geography,
            ST_SetSRID(
                ST_MakePoint(:lon, :lat),
                4326
            )::geography,
            :radius
        )
        AND magnitude >= :min_mag
        ORDER BY distance_km, event_id
        LIMIT :limit
    """, {
        "lat": latitude,
        "lon": longitude,
        "radius": radius_km * 1000,
        "min_mag": min_magnitude,
        "limit": limit
    })

    return {
        "latitude": latitude,
        "longitude": longitude,
        "radius_km": radius_km,
        "returned_records": len(result),
        "earthquakes": result
    }


# ==========================================================
# GEOSPATIAL ANALYTICS
# ==========================================================

@app.get("/api/cities")
def cities():

    return {
        "cities": read_report(
            "city_seismic_activity_index.csv"
        ),
        "disclaimer": (
            "Relative historical activity index, "
            "not a seismic hazard forecast."
        )
    }


@app.get("/api/clusters")
def clusters():

    return {
        "algorithm": "DBSCAN",
        "distance_metric": "Haversine",
        "radius_km": 200,
        "minimum_samples": 5,
        "clusters": read_report(
            "spatial_cluster_statistics.csv"
        )
    }


@app.get("/api/yearly")
def yearly():

    return execute_query("""
        SELECT *
        FROM aegis.v_yearly_statistics
        ORDER BY year
    """)


@app.get("/api/monthly")
def monthly():

    return execute_query("""
        SELECT *
        FROM aegis.v_monthly_statistics
        ORDER BY month
    """)


# ==========================================================
# MACHINE LEARNING
# ==========================================================

@app.get("/api/models")
def model_results():

    return {
        "comparison": read_report(
            "ml_model_comparison.csv"
        ),
        "metadata": json.loads(
            (MODELS / "model_metadata.json").read_text()
        )
    }


@app.post("/api/predict")
def predict(data: EarthquakeInput):

    bundle = load_model()

    features = prepare_features(data)

    features = features[bundle["features"]]

    score = float(
        bundle["model"].predict_proba(features)[0, 1]
    )

    threshold = float(bundle["threshold"])

    return {
        "model": bundle["model_name"],
        "input": data.model_dump(),
        "model_score": score,
        "threshold": threshold,
        "classification": (
            "Elevated" if score >= threshold
            else "Green"
        ),
        "calibrated": False,
        "disclaimer": DISCLAIMER
    }


# ==========================================================
# EXPLAINABLE AI
# ==========================================================

@app.post("/api/explain")
def explain(data: EarthquakeInput):

    try:

        from explainability.explanation_engine import (
            explain_earthquake
        )

        return explain_earthquake(
            magnitude=data.magnitude,
            depth_km=data.depth_km,
            latitude=data.latitude,
            longitude=data.longitude
        )

    except Exception:

        logger.exception("Explanation failed")

        raise HTTPException(
            status_code=503,
            detail="Explanation engine unavailable"
        )


@app.get("/api/feature-importance")
def feature_importance():

    return {
        "individual": read_report(
            "shap_feature_importance.csv"
        ),
        "grouped": read_report(
            "shap_grouped_importance.csv"
        )
    }


# ==========================================================
# EMERGENCY RESPONSE SIMULATION
# ==========================================================

@app.get("/api/optimization")
def optimization():

    return {
        "comparison": read_report(
            "optimization_comparison.csv"
        ),
        "allocations": read_report(
            "optimized_resource_allocation.csv"
        ),
        "affected_zones": read_report(
            "zone_response_statistics.csv"
        ),
        "supply_centers": read_report(
            "supply_center_utilization.csv"
        ),
        "synthetic_scenario": True,
        "disclaimer": DISCLAIMER
    }


@app.get("/api/scenarios")
def scenarios():

    return {
        "scenarios": read_report(
            "optimization_sensitivity_analysis.csv"
        ),
        "synthetic_scenario": True
    }
