from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

PAGES = [
    "Overview",
    "Global Earthquake Explorer",
    "Spatial Intelligence",
    "City Intelligence",
    "Machine Learning Lab",
    "Earthquake Classifier",
    "Explainable AI",
    "Response Optimization",
    "Research & System Status"
]


@pytest.mark.parametrize("page", PAGES)
def test_dashboard_page(page):

    app = AppTest.from_file(
        str(ROOT / "dashboard/app.py"),
        default_timeout=90
    ).run()

    assert not app.exception

    app.sidebar.radio[0].set_value(page).run()

    assert not app.exception
    assert not app.error


def test_classifier_interaction():

    app = AppTest.from_file(
        str(ROOT / "dashboard/app.py"),
        default_timeout=90
    ).run()

    app.sidebar.radio[0].set_value(
        "Earthquake Classifier"
    ).run()

    app.button[0].click().run()

    assert not app.exception
    assert not app.error

    result = app.session_state["classification"]

    prediction = result["prediction"]
    explanation = result["explanation"]

    assert 0 <= prediction["model_score"] <= 1

    assert prediction["model_score"] == pytest.approx(
        explanation["model_score"],
        abs=1e-6
    )
