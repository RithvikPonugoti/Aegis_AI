import pytest
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(
        ROOT / "data/raw/earthquakes.csv",
        low_memory=False
    )


@pytest.fixture(scope="module")
def cleaned():
    return pd.read_csv(
        ROOT / "data/processed/earthquakes_cleaned.csv",
        low_memory=False
    )


@pytest.fixture(scope="module")
def features():
    return pd.read_csv(
        ROOT / "data/processed/earthquakes_features.csv",
        low_memory=False
    )


def test_raw_dataset(raw):
    assert len(raw) > 0
    assert raw.shape[1] == 18


def test_cleaned_schema(cleaned):
    assert cleaned.shape[1] == 20


def test_feature_schema(features):
    assert features.shape[1] == 40


def test_unique_event_ids(cleaned):
    assert cleaned["event_id"].is_unique


def test_no_duplicate_rows(cleaned):
    assert cleaned.duplicated().sum() == 0


def test_latitude_range(cleaned):
    assert cleaned["latitude"].between(-90, 90).all()


def test_longitude_range(cleaned):
    assert cleaned["longitude"].between(-180, 180).all()


def test_magnitude_range(cleaned):
    assert cleaned["magnitude"].between(4.5, 10).all()


def test_depth_values(cleaned):
    assert np.isfinite(cleaned["depth_km"]).all()
    assert (cleaned["depth_km"] <= 800).all()


def test_required_fields(cleaned):
    required = [
        "event_id", "time", "latitude",
        "longitude", "magnitude", "depth_km"
    ]
    assert cleaned[required].notna().all().all()


def test_timestamp_range(cleaned):
    dates = pd.to_datetime(cleaned["time"], utc=True)
    assert (dates >= "2000-01-01").all()
    assert (dates < "2026-01-01").all()


def test_tsunami_flags(cleaned):
    assert cleaned["tsunami"].isin([0, 1]).all()


def test_negative_depth_flags(cleaned):
    expected = (cleaned["depth_km"] < 0).astype(int)
    assert (cleaned["negative_depth_flag"] == expected).all()


def test_pager_alert_flags(cleaned):
    expected = cleaned["alert"].isin([
        "green", "yellow", "orange", "red"
    ]).astype(int)
    assert (cleaned["has_pager_alert"] == expected).all()


def test_data_retention(raw, cleaned):
    assert 0 < len(cleaned) <= len(raw)
    assert len(cleaned) / len(raw) >= 0.99


def test_feature_row_preservation(cleaned, features):
    assert len(cleaned) == len(features)
    assert cleaned["event_id"].equals(features["event_id"])


def test_temporal_features(features):
    assert features["month"].between(1, 12).all()
    assert features["hour"].between(0, 23).all()
    assert features["weekday"].between(0, 6).all()
    assert features["quarter"].between(1, 4).all()


def test_cyclical_encoding(features):
    for prefix in ["hour", "month", "latitude", "longitude"]:
        values = (
            features[f"{prefix}_sin"] ** 2 +
            features[f"{prefix}_cos"] ** 2
        )
        assert np.allclose(values, 1)


def test_energy_estimation(features):
    expected = 10 ** (1.5 * features["magnitude"] + 4.8)
    assert np.isfinite(features["estimated_energy_joules"]).all()
    assert np.allclose(
        features["estimated_energy_joules"],
        expected
    )


def test_magnitude_categories(features):
    assert features["magnitude_category"].notna().all()


def test_depth_categories(features):
    assert features["depth_category"].notna().all()


def test_elevated_alert_target(features):
    expected = features["alert"].map({
        "green": 0,
        "yellow": 1,
        "orange": 1,
        "red": 1
    })

    actual = features["elevated_alert"]

    assert actual.isna().equals(expected.isna())

    valid = expected.notna()

    assert np.array_equal(
        actual[valid].to_numpy(),
        expected[valid].to_numpy()
    )


def test_data_dictionary(features):
    dictionary = pd.read_csv(
        ROOT / "docs/data_dictionary.csv"
    )
    assert dictionary["feature"].is_unique
    assert set(dictionary["feature"]) == set(features.columns)
    assert dictionary["description"].notna().all()


def test_dataset_documentation():
    path = ROOT / "docs/DATASET.md"
    assert path.exists()
    assert path.stat().st_size > 0
