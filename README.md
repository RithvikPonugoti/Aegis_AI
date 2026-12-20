# AEGIS AI

### Global Disaster Intelligence & Emergency Response Optimization

> When disaster strikes, every second matters.

AEGIS AI is an end-to-end data science research platform integrating
historical earthquake analytics, spatial databases, machine learning,
explainable AI and mathematical resource allocation.

## Project Highlights

| Metric | Result |
|---|---:|
| Historical earthquake records | 181,597 |
| Dataset coverage | 2000-2025 |
| Strong earthquakes | 3,874 |
| Major earthquakes | 387 |
| Spatial clusters | 64 |
| Cities analyzed | 20 |
| XGBoost ROC-AUC | 0.9575 |
| Average precision | 0.6134 |
| Precision | 71.88% |
| Recall | 42.59% |
| F1-score | 0.5349 |
| Interactive dashboard pages | 9 |

## Technology Stack

- Python 3.12
- PostgreSQL and PostGIS
- NumPy, Pandas and SciPy
- GeoPandas, Shapely and Folium
- Scikit-learn and XGBoost
- SHAP explainable AI
- Google OR-Tools
- FastAPI and Uvicorn
- Streamlit and Plotly
- Docker Compose
- Pytest

## Architecture

```mermaid
flowchart TD
    A[USGS Earthquake Catalog] --> B[Data Engineering]
    B --> C[PostgreSQL and PostGIS]
    B --> D[Feature Engineering]
    C --> E[Geospatial Intelligence]
    D --> F[XGBoost Classifier]
    F --> G[SHAP Explainability]
    H[Synthetic Emergency Scenario] --> I[OR-Tools Optimization]
    C --> J[FastAPI Backend]
    E --> J
    F --> J
    G --> J
    I --> J
    J --> K[Streamlit Dashboard]
```

## Dashboard

1. Overview
2. Global Earthquake Explorer
3. Spatial Intelligence
4. City Intelligence
5. Machine Learning Lab
6. Earthquake Classifier
7. Explainable AI
8. Response Optimization
9. Research and System Status

## Machine Learning

The classification model estimates whether a historical earthquake
would receive a green or elevated USGS PAGER alert.

Models evaluated:

- Dummy baseline
- Logistic Regression
- Random Forest
- XGBoost

Evaluation uses a chronological held-out test set.

The model is not a future earthquake prediction system.
Scores are not calibrated probabilities.

## Geospatial Intelligence

- Haversine DBSCAN clustering
- Area-normalized seismic density
- Geographic proximity analysis
- PostGIS spatial indexing
- Historical city activity scoring
- Interactive earthquake maps

## Emergency Response Optimization

Google OR-Tools performs two-stage integer optimization:

1. Minimize priority-weighted unmet demand.
2. Minimize transportation unit-kilometres while preserving
   the first-stage optimum.

All emergency supply and demand scenarios are synthetic.

## Local Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Configure PostgreSQL credentials in `.env`.

Initialize and populate the database using the scripts in
the `database` directory. Generate the required dataset,
model and analytical artifacts using the research pipelines
in `src`.

Start the backend:

```bash
python -m uvicorn api.main:app --port 8000
```

Start the dashboard in another terminal:

```bash
python -m streamlit run dashboard/app.py
```

Dashboard: http://localhost:8501

API documentation: http://localhost:8000/docs

## Docker Deployment

A prepared database snapshot is required at
`deployment/database.sql`.

Generate it from the populated local database:

```bash
pg_dump --no-owner --no-privileges aegis_ai \
  > deployment/database.sql
```

Start the services:

```bash
docker compose up --build -d
```

The database snapshot is intentionally excluded from Git.

## Testing

```bash
python -m pytest tests/ -v
```

The full integration suite requires the historical dataset,
trained model, generated reports, populated database and
running FastAPI backend.

## Data Source

USGS Earthquake Catalog:
https://earthquake.usgs.gov/fdsnws/event/1/

## Research Limitations

- Historical earthquake frequency is not a hazard forecast.
- PAGER label availability introduces selection bias.
- Elevated-alert classification has limited recall.
- SHAP contributions do not establish physical causation.
- Emergency resource allocation uses synthetic scenarios.
- Straight-line distances do not represent navigable routes.
- Not validated for operational emergency response.

## Author

**Rithvik Ponugoti**

Data Science | Machine Learning | Geospatial Intelligence

## Disclaimer

AEGIS AI is an educational research prototype.
It must not be used as an operational earthquake warning
or emergency response system.
