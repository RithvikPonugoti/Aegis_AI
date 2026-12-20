from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[2]

FEATURES = [
    "magnitude",
    "depth_km",
    "sphere_x",
    "sphere_y",
    "sphere_z"
]


@lru_cache(maxsize=1)
def load_engine():

    bundle = joblib.load(
        ROOT / "models/best_model.joblib"
    )

    if bundle["model_name"] != "XGBoost":
        raise ValueError(
            "This explanation engine requires XGBoost"
        )

    explainer = shap.TreeExplainer(
        bundle["model"]
    )

    return bundle, explainer


def prepare_features(magnitude, depth_km, latitude, longitude):

    values = np.array([
        magnitude, depth_km, latitude, longitude
    ], dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Inputs must be finite")

    if not 4.5 <= magnitude <= 10:
        raise ValueError("Magnitude must be between 4.5 and 10")

    if not -10 <= depth_km <= 800:
        raise ValueError("Depth outside supported input range")

    if not -90 <= latitude <= 90:
        raise ValueError("Invalid latitude")

    if not -180 <= longitude <= 180:
        raise ValueError("Invalid longitude")

    lat = np.radians(latitude)
    lon = np.radians(longitude)

    return pd.DataFrame([{
        "magnitude": magnitude,
        "depth_km": depth_km,
        "sphere_x": np.cos(lat) * np.cos(lon),
        "sphere_y": np.cos(lat) * np.sin(lon),
        "sphere_z": np.sin(lat)
    }], columns=FEATURES)


def explain_earthquake(
    magnitude,
    depth_km,
    latitude,
    longitude
):

    bundle, explainer = load_engine()

    X = prepare_features(
        magnitude,
        depth_km,
        latitude,
        longitude
    )

    score = float(
        bundle["model"].predict_proba(X)[0, 1]
    )

    explanation = explainer(X)

    values = explanation.values[0]

    contributions = {
        feature: float(value)
        for feature, value in zip(FEATURES, values)
    }

    geographic_contribution = sum(
        contributions[name]
        for name in ["sphere_x", "sphere_y", "sphere_z"]
    )

    grouped = {
        "Magnitude": contributions["magnitude"],
        "Depth": contributions["depth_km"],
        "Geographic location": geographic_contribution
    }

    ranked = sorted(
        grouped.items(),
        key=lambda item: abs(item[1]),
        reverse=True
    )

    return {
        "model": bundle["model_name"],
        "model_score": score,
        "threshold": float(bundle["threshold"]),
        "classification": (
            "Elevated" if score >= bundle["threshold"]
            else "Green"
        ),
        "base_log_odds": float(
            np.asarray(explanation.base_values).reshape(-1)[0]
        ),
        "feature_contributions": contributions,
        "grouped_contributions": grouped,
        "dominant_feature": ranked[0][0],
        "calibrated": False,
        "explanation_units": "Raw model margin (log-odds)",
        "disclaimer": (
            "Research classification only. "
            "Not an operational earthquake warning."
        )
    }
