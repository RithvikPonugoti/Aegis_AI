import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from api.main import app

client = TestClient(app)

SAMPLE = {
    "magnitude": 7.2,
    "depth_km": 20,
    "latitude": 35.6762,
    "longitude": 139.6503
}


def test_root():

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["project"] == "AEGIS AI"


def test_health():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_summary():

    response = client.get("/api/summary")

    assert response.status_code == 200
    assert response.json()["total_earthquakes"] == 181597


def test_earthquake_limit():

    response = client.get(
        "/api/earthquakes",
        params={"limit": 10}
    )

    assert response.status_code == 200
    assert len(response.json()["earthquakes"]) == 10


def test_magnitude_filter():

    response = client.get(
        "/api/earthquakes",
        params={"min_magnitude": 7, "limit": 20}
    )

    assert response.status_code == 200

    assert all(
        row["magnitude"] >= 7
        for row in response.json()["earthquakes"]
    )


def test_invalid_magnitude_range():

    response = client.get(
        "/api/earthquakes",
        params={
            "min_magnitude": 8,
            "max_magnitude": 6
        }
    )

    assert response.status_code == 422


def test_invalid_year_range():

    response = client.get(
        "/api/earthquakes",
        params={
            "start_year": 2025,
            "end_year": 2000
        }
    )

    assert response.status_code == 422


def test_invalid_limit():

    response = client.get(
        "/api/earthquakes",
        params={"limit": 10000}
    )

    assert response.status_code == 422


def test_nearby_hyderabad():

    response = client.get(
        "/api/nearby",
        params={
            "latitude": 17.3850,
            "longitude": 78.4867,
            "radius_km": 500
        }
    )

    assert response.status_code == 200
    assert response.json()["returned_records"] == 8


def test_nearby_distance_order():

    response = client.get(
        "/api/nearby",
        params={
            "latitude": 35.6762,
            "longitude": 139.6503,
            "radius_km": 500
        }
    )

    assert response.status_code == 200

    distances = [
        row["distance_km"]
        for row in response.json()["earthquakes"]
    ]

    assert distances == sorted(distances)
    assert all(value <= 500 for value in distances)


def test_invalid_coordinates():

    response = client.get(
        "/api/nearby",
        params={
            "latitude": 100,
            "longitude": 78
        }
    )

    assert response.status_code == 422


def test_cities():

    response = client.get("/api/cities")

    assert response.status_code == 200
    assert len(response.json()["cities"]) == 20


def test_clusters():

    response = client.get("/api/clusters")

    assert response.status_code == 200
    assert len(response.json()["clusters"]) == 64


def test_yearly():

    response = client.get("/api/yearly")

    assert response.status_code == 200
    assert len(response.json()) == 26


def test_monthly():

    response = client.get("/api/monthly")

    assert response.status_code == 200
    assert len(response.json()) == 312


def test_models():

    response = client.get("/api/models")

    assert response.status_code == 200
    assert len(response.json()["comparison"]) == 4


def test_prediction():

    response = client.post(
        "/api/predict",
        json=SAMPLE
    )

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["model_score"] <= 1
    assert result["classification"] in ["Green", "Elevated"]
    assert result["calibrated"] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("magnitude", 15),
        ("depth_km", 900),
        ("latitude", 100),
        ("longitude", 200)
    ]
)
def test_invalid_prediction(field, value):

    payload = SAMPLE.copy()
    payload[field] = value

    response = client.post(
        "/api/predict",
        json=payload
    )

    assert response.status_code == 422


def test_explanation():

    response = client.post(
        "/api/explain",
        json=SAMPLE
    )

    assert response.status_code == 200

    result = response.json()

    assert len(result["feature_contributions"]) == 5
    assert len(result["grouped_contributions"]) == 3


def test_prediction_explanation_consistency():

    prediction = client.post(
        "/api/predict",
        json=SAMPLE
    )

    explanation = client.post(
        "/api/explain",
        json=SAMPLE
    )

    assert prediction.status_code == 200
    assert explanation.status_code == 200

    assert prediction.json()["model_score"] == pytest.approx(
        explanation.json()["model_score"],
        abs=1e-6
    )


def test_feature_importance():

    response = client.get(
        "/api/feature-importance"
    )

    assert response.status_code == 200
    assert len(response.json()["individual"]) == 5


def test_optimization():

    response = client.get(
        "/api/optimization"
    )

    assert response.status_code == 200
    assert response.json()["synthetic_scenario"] is True

    assert len(
        response.json()["affected_zones"]
    ) == 10


def test_scenarios():

    response = client.get("/api/scenarios")

    assert response.status_code == 200
    assert len(response.json()["scenarios"]) == 5


def test_swagger_documentation():

    response = client.get("/docs")

    assert response.status_code == 200


def test_openapi_schema():

    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/api/predict" in response.json()["paths"]
