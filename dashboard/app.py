import os
from pathlib import Path

import requests
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

API = os.getenv(
    "AEGIS_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

st.set_page_config(
    page_title="AEGIS AI | Disaster Intelligence",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
[data-testid="stMetric"] {
    background: #111C30;
    border: 1px solid #24344D;
    border-radius: 14px;
    padding: 18px;
}
[data-testid="stMetricValue"] {
    color: #38BDF8;
}
.hero {
    background: linear-gradient(125deg,#111C30,#12304A);
    border: 1px solid #28445D;
    padding: 36px;
    border-radius: 20px;
    margin-bottom: 24px;
}
.hero h1 {
    font-size: 3rem;
    margin: 0;
    color: #F1F5F9;
}
.hero p {
    color: #94A3B8;
    font-size: 1.1rem;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=60, show_spinner=False)
def get(endpoint, params=None):

    response = requests.get(
        API + endpoint,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


def post(endpoint, payload):

    response = requests.post(
        API + endpoint,
        json=payload,
        timeout=60
    )

    response.raise_for_status()

    return response.json()


def table(data):

    st.dataframe(
        pd.DataFrame(data),
        use_container_width=True,
        hide_index=True
    )


def chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20,r=20,t=50,b=20),
        font=dict(color="#E2E8F0"),
        legend=dict(orientation="h")
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def show_map(relative_path):

    path = FIGURES / relative_path

    if path.exists():

        components.html(
            path.read_text(encoding="utf-8"),
            height=650,
            scrolling=False
        )

    else:

        st.warning("Map artifact unavailable.")


def image(relative_path):

    path = FIGURES / relative_path

    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.warning(f"Artifact unavailable: {relative_path}")


def download(df, filename):

    st.download_button(
        "Download CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv"
    )


def page_title(title, subtitle):

    st.title(title)
    st.caption(subtitle)
    st.divider()


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.title("🌐 AEGIS AI")
    st.caption("DISASTER INTELLIGENCE PLATFORM")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Global Earthquake Explorer",
            "Spatial Intelligence",
            "City Intelligence",
            "Machine Learning Lab",
            "Earthquake Classifier",
            "Explainable AI",
            "Response Optimization",
            "Research & System Status"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    try:

        health = get("/health")

        if health["status"] == "healthy":
            st.success("Backend connected")
        else:
            st.warning("Backend degraded")

    except requests.RequestException:

        st.error("Backend disconnected")
        st.code(
            "python -m uvicorn api.main:app "
            "--port 8000",
            language="bash"
        )

        st.stop()

    st.caption("Historical dataset: 2000–2025")
    st.caption("AEGIS AI v1.0")
    st.caption("Research prototype")


# ==========================================================
# PAGE 1: OVERVIEW
# ==========================================================

def overview():

    st.markdown("""
    <div class="hero">
        <p>GLOBAL DISASTER INTELLIGENCE</p>
        <h1>AEGIS AI</h1>
        <p>When disaster strikes, every second matters.</p>
        <p>Geospatial analytics · Machine learning ·
        Explainable AI · Operations research</p>
    </div>
    """, unsafe_allow_html=True)

    summary = get("/api/summary")
    metadata = get("/api/models")["metadata"]

    a,b,c,d = st.columns(4)

    a.metric(
        "Historical earthquakes",
        f"{summary['total_earthquakes']:,}"
    )

    b.metric(
        "Major earthquakes",
        f"{summary['major_earthquakes']:,}"
    )

    c.metric(
        "Maximum magnitude",
        summary["maximum_magnitude"]
    )

    d.metric(
        "Model ROC-AUC",
        f"{metadata['test_metrics']['roc_auc']:.4f}"
    )

    st.subheader("Global seismic activity")

    show_map(
        "geospatial/global_earthquake_map.html"
    )

    yearly = pd.DataFrame(get("/api/yearly"))

    left,right = st.columns(2)

    with left:

        chart(px.area(
            yearly,
            x="year",
            y="earthquake_count",
            title="Annual recorded earthquakes",
            color_discrete_sequence=["#38BDF8"]
        ))

    with right:

        chart(px.bar(
            yearly,
            x="year",
            y="major_earthquakes",
            title="Major earthquakes by year",
            color_discrete_sequence=["#F97316"]
        ))

    st.info(
        "AEGIS AI integrates historical earthquake data, "
        "spatial databases, machine learning and synthetic "
        "resource allocation simulations."
    )


# ==========================================================
# PAGE 2: GLOBAL EARTHQUAKE EXPLORER
# ==========================================================

def explorer():

    page_title(
        "Global Earthquake Explorer",
        "Search and filter the historical USGS earthquake catalog."
    )

    a,b,c = st.columns(3)

    magnitude = a.slider(
        "Magnitude range",
        4.5,10.0,(5.0,10.0),0.1
    )

    years = b.slider(
        "Year range",
        2000,2025,(2000,2025)
    )

    limit = c.selectbox(
        "Maximum returned records",
        [100,250,500,1000],
        index=2
    )

    result = get(
        "/api/earthquakes",
        {
            "min_magnitude": magnitude[0],
            "max_magnitude": magnitude[1],
            "start_year": years[0],
            "end_year": years[1],
            "limit": limit
        }
    )

    df = pd.DataFrame(result["earthquakes"])

    st.metric("Returned earthquakes",len(df))

    if df.empty:

        st.warning("No matching earthquakes.")
        return

    chart(px.scatter_geo(
        df,
        lat="latitude",
        lon="longitude",
        color="magnitude",
        size="magnitude",
        hover_name="place",
        hover_data=["depth_km","event_time"],
        projection="natural earth",
        color_continuous_scale="Turbo",
        title="Matching earthquake locations",
        height=600
    ))

    a,b = st.columns(2)

    with a:

        chart(px.histogram(
            df,
            x="magnitude",
            title="Returned magnitude distribution"
        ))

    with b:

        chart(px.scatter(
            df,
            x="magnitude",
            y="depth_km",
            color="magnitude",
            title="Magnitude versus depth"
        ))

    table(df)
    download(df,"aegis_earthquake_search.csv")

    st.caption(
        "Charts represent returned records only, "
        "not every matching catalog event."
    )


# ==========================================================
# PAGE 3: SPATIAL INTELLIGENCE
# ==========================================================

def spatial():

    page_title(
        "Spatial Intelligence",
        "Haversine DBSCAN clustering and area-normalized density."
    )

    data = get("/api/clusters")
    df = pd.DataFrame(data["clusters"])

    a,b,c = st.columns(3)

    a.metric("Spatial clusters",len(df))
    b.metric("Neighborhood radius","200 km")
    c.metric("Minimum samples",5)

    tab1,tab2,tab3 = st.tabs([
        "Spatial clusters",
        "Seismic density",
        "Cluster statistics"
    ])

    with tab1:

        show_map(
            "geospatial/spatial_cluster_map.html"
        )

    with tab2:

        show_map(
            "geospatial/seismic_density_map.html"
        )

    with tab3:

        chart(px.bar(
            df.nlargest(15,"earthquake_count"),
            x="earthquake_count",
            y="cluster_id",
            orientation="h",
            color="average_magnitude",
            title="Largest seismic clusters"
        ))

        table(df)
        download(df,"aegis_spatial_clusters.csv")

    st.caption(
        "Clusters are exploratory groupings, "
        "not validated tectonic fault boundaries."
    )


# ==========================================================
# PAGE 4: CITY INTELLIGENCE
# ==========================================================

def cities():

    page_title(
        "City Intelligence",
        "Historical seismic activity and proximity search."
    )

    df = pd.DataFrame(
        get("/api/cities")["cities"]
    )

    show_map(
        "geospatial/city_activity_map.html"
    )

    chart(px.bar(
        df.sort_values("activity_index"),
        x="activity_index",
        y="city",
        orientation="h",
        color="activity_index",
        color_continuous_scale="Turbo",
        title="Relative historical activity index",
        height=650
    ))

    st.subheader("Geographic proximity search")

    city = st.selectbox(
        "Select a city",
        df["city"].tolist(),
        index=int(
            df["city"].tolist().index("Hyderabad")
        )
    )

    row = df[df["city"] == city].iloc[0]

    radius = st.slider(
        "Search radius (km)",
        50,2000,500,50
    )

    a,b,c = st.columns(3)

    a.metric(
        "Activity index",
        f"{row['activity_index']:.2f}"
    )

    b.metric(
        "Historical events within 500 km",
        int(row["events_500km"])
    )

    c.metric(
        "Strong events within 500 km",
        int(row["strong_events_500km"])
    )

    nearby = get(
        "/api/nearby",
        {
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "radius_km": radius,
            "limit": 1000
        }
    )

    st.write(
        f"Returned nearby events: "
        f"{nearby['returned_records']:,}"
    )

    table(nearby["earthquakes"])

    st.warning(
        "The activity index is a relative historical "
        "measure, not a forecast of earthquake risk."
    )


# ==========================================================
# PAGE 5: MACHINE LEARNING LAB
# ==========================================================

def machine_learning():

    page_title(
        "Machine Learning Lab",
        "Chronological held-out model evaluation."
    )

    result = get("/api/models")

    df = pd.DataFrame(result["comparison"])
    metadata = result["metadata"]
    metrics = metadata["test_metrics"]

    a,b,c,d = st.columns(4)

    a.metric("Selected model",metadata["selected_model"])
    b.metric("ROC-AUC",f"{metrics['roc_auc']:.4f}")
    c.metric("Average precision",f"{metrics['average_precision']:.4f}")
    d.metric("F1-score",f"{metrics['f1']:.4f}")

    a,b,c = st.columns(3)

    a.metric("Training records",metadata["training_records"])
    b.metric("Validation records",metadata["validation_records"])
    c.metric("Test records",metadata["test_records"])

    melted = df.melt(
        id_vars="model",
        value_vars=[
            "precision","recall","f1",
            "roc_auc","average_precision"
        ],
        var_name="metric",
        value_name="score"
    )

    chart(px.bar(
        melted,
        x="model",
        y="score",
        color="metric",
        barmode="group",
        title="Held-out model performance"
    ))

    a,b = st.columns(2)

    with a:
        image("ml/01_roc_curves.png")

    with b:
        image("ml/02_precision_recall_curves.png")

    a,b = st.columns(2)

    with a:
        image("ml/04_confusion_xgboost.png")

    with b:
        image("ml/05_calibration_curves.png")

    table(df)

    st.warning(
        f"The selected model achieved "
        f"{metrics['recall']:.1%} recall. "
        "High ROC-AUC does not imply that all "
        "elevated alerts are detected."
    )


# ==========================================================
# PAGE 6: EARTHQUAKE CLASSIFIER
# ==========================================================

def classifier():

    page_title(
        "Earthquake Classifier",
        "Interactive retrospective PAGER classification model."
    )

    with st.form("classification_form"):

        a,b = st.columns(2)

        magnitude = a.slider(
            "Magnitude",
            4.5,10.0,7.2,0.1
        )

        depth = b.number_input(
            "Depth (km)",
            -10.0,800.0,20.0
        )

        latitude = a.number_input(
            "Latitude",
            -90.0,90.0,35.6762,
            format="%.4f"
        )

        longitude = b.number_input(
            "Longitude",
            -180.0,180.0,139.6503,
            format="%.4f"
        )

        submitted = st.form_submit_button(
            "Run classification",
            use_container_width=True
        )

    if submitted:

        payload = {
            "magnitude": magnitude,
            "depth_km": depth,
            "latitude": latitude,
            "longitude": longitude
        }

        with st.spinner("Running XGBoost and SHAP..."):

            prediction = post(
                "/api/predict",payload
            )

            explanation = post(
                "/api/explain",payload
            )

        st.session_state["classification"] = {
            "prediction": prediction,
            "explanation": explanation
        }

    if "classification" not in st.session_state:
        return

    result = st.session_state["classification"]

    prediction = result["prediction"]
    explanation = result["explanation"]

    score = prediction["model_score"]
    threshold = prediction["threshold"]

    a,b,c = st.columns(3)

    a.metric(
        "Classification",
        prediction["classification"]
    )

    b.metric("Model score",f"{score:.4f}")

    c.metric("Decision threshold",f"{threshold:.4f}")

    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"valueformat":".4f"},
        title={"text":"Uncalibrated model score"},
        gauge={
            "axis":{"range":[0,1]},
            "bar":{"color":"#38BDF8"},
            "steps":[
                {
                    "range":[0,threshold],
                    "color":"#164E63"
                },
                {
                    "range":[threshold,1],
                    "color":"#78350F"
                }
            ],
            "threshold":{
                "line":{"color":"white","width":3},
                "value":threshold
            }
        }
    ))

    chart(gauge)

    contributions = pd.DataFrame([
        {"feature":key,"contribution":value}
        for key,value in
        explanation["grouped_contributions"].items()
    ])

    contributions["direction"] = contributions[
        "contribution"
    ].apply(
        lambda x:"Increases score" if x>=0
        else "Decreases score"
    )

    chart(px.bar(
        contributions,
        x="contribution",
        y="feature",
        orientation="h",
        color="direction",
        color_discrete_map={
            "Increases score":"#F97316",
            "Decreases score":"#38BDF8"
        },
        title="SHAP feature contributions"
    ))

    st.metric(
        "Dominant feature",
        explanation["dominant_feature"]
    )

    st.caption(
        "Results correspond to the most recently "
        "submitted inputs."
    )

    with st.expander("Raw API response"):

        st.json(result)

    st.warning(
        "This is an uncalibrated classification score, "
        "not a probability of casualties or future earthquakes."
    )


# ==========================================================
# PAGE 7: EXPLAINABLE AI
# ==========================================================

def explainable():

    page_title(
        "Explainable AI",
        "SHAP-based global and individual model interpretation."
    )

    result = get("/api/feature-importance")

    df = pd.DataFrame(result["grouped"])

    chart(px.bar(
        df.sort_values("mean_absolute_shap"),
        x="mean_absolute_shap",
        y="feature",
        orientation="h",
        color="mean_absolute_shap",
        title="Grouped SHAP feature importance"
    ))

    tab1,tab2,tab3 = st.tabs([
        "Global explanations",
        "Individual explanations",
        "Error analysis"
    ])

    with tab1:

        image(
            "explainability/03_shap_beeswarm.png"
        )

        a,b = st.columns(2)

        with a:
            image(
                "explainability/05_magnitude_dependence.png"
            )

        with b:
            image(
                "explainability/06_depth_dependence.png"
            )

    with tab2:

        case = st.selectbox(
            "Classification outcome",
            [
                "true_positive",
                "true_negative",
                "false_positive",
                "false_negative"
            ]
        )

        image(
            f"explainability/08_waterfall_{case}.png"
        )

    with tab3:

        image(
            "explainability/09_error_contributions.png"
        )

        path = REPORTS / "missed_elevated_alerts.csv"

        if path.exists():

            missed = pd.read_csv(path)

            st.metric("Missed elevated alerts",len(missed))
            table(missed)

    st.caption(
        "SHAP explains model behaviour, "
        "not physical causes of earthquake damage."
    )


# ==========================================================
# PAGE 8: RESPONSE OPTIMIZATION
# ==========================================================

def optimization():

    page_title(
        "Emergency Response Optimization",
        "Synthetic resource allocation using Google OR-Tools."
    )

    result = get("/api/optimization")

    comparison = pd.DataFrame(result["comparison"])
    zones = pd.DataFrame(result["affected_zones"])
    hubs = pd.DataFrame(result["supply_centers"])

    optimized = comparison[
        comparison["method"] == "OR-Tools optimized"
    ].iloc[0]

    a,b,c,d = st.columns(4)

    a.metric("Supply centres",len(hubs))
    b.metric("Affected zones",len(zones))
    c.metric("Demand coverage",f"{optimized['coverage_pct']:.2f}%")
    d.metric("Allocated units",int(optimized["allocated_units"]))

    st.warning(
        "All locations, capacities, priorities and "
        "demands in this simulation are illustrative."
    )

    show_map(
        "optimization/emergency_response_map.html"
    )

    a,b = st.columns(2)

    with a:

        chart(px.bar(
            comparison,
            x="method",
            y="weighted_unmet_demand",
            color="method",
            title="Priority-weighted unmet demand"
        ))

    with b:

        chart(px.bar(
            hubs,
            x="hub",
            y="utilization_pct",
            color="utilization_pct",
            title="Supply centre utilization"
        ))

    st.subheader("Resource allocation by zone")

    table(zones)

    st.subheader("Supply sensitivity simulator")

    scenarios = pd.DataFrame(
        get("/api/scenarios")["scenarios"]
    )

    selected = st.select_slider(
        "Available supply scenario",
        options=scenarios["supply_multiplier"].tolist(),
        value=1.0,
        format_func=lambda x:f"{x:.0%}"
    )

    row = scenarios[
        scenarios["supply_multiplier"] == selected
    ].iloc[0]

    a,b,c = st.columns(3)

    a.metric("Available supply",int(row["available_supply"]))
    b.metric("Demand coverage",f"{row['coverage_pct']:.2f}%")
    c.metric("Unmet demand",int(row["unmet_demand"]))

    chart(px.line(
        scenarios,
        x="available_supply",
        y="coverage_pct",
        markers=True,
        title="Supply availability versus demand coverage"
    ))

    allocations = pd.DataFrame(result["allocations"])

    table(allocations)
    download(allocations,"aegis_resource_allocation.csv")

    st.caption(
        "Scenario controls display precomputed optimization "
        "results. Map connections are not road routes."
    )


# ==========================================================
# PAGE 9: RESEARCH AND SYSTEM STATUS
# ==========================================================

def research():

    page_title(
        "Research & System Status",
        "Architecture, validation and project documentation."
    )

    health = get("/health")

    for name,status in health["components"].items():

        label = name.replace("_"," ").title()

        if status:
            st.success(f"{label}: Available")
        else:
            st.error(f"{label}: Unavailable")

    st.subheader("Technology stack")

    table([
        {"Layer":"Data source","Technology":"USGS FDSN"},
        {"Layer":"Database","Technology":"PostgreSQL / PostGIS"},
        {"Layer":"Geospatial","Technology":"GeoPandas / Folium"},
        {"Layer":"Machine learning","Technology":"XGBoost / Scikit-learn"},
        {"Layer":"Explainability","Technology":"SHAP"},
        {"Layer":"Optimization","Technology":"Google OR-Tools"},
        {"Layer":"Backend","Technology":"FastAPI"},
        {"Layer":"Frontend","Technology":"Streamlit / Plotly"}
    ])

    st.subheader("Research reports")

    files = [
        "EDA_REPORT.md",
        "GEOSPATIAL_REPORT.md",
        "ML_REPORT.md",
        "OPTIMIZATION_REPORT.md",
        "EXPLAINABILITY_REPORT.md"
    ]

    for filename in files:

        path = REPORTS / filename

        if path.exists():

            st.download_button(
                filename.replace("_"," ").replace(".md",""),
                path.read_bytes(),
                file_name=filename,
                mime="text/markdown"
            )

    st.subheader("Backend documentation")

    st.markdown(
        f"[Swagger API documentation]({API}/docs)"
    )

    st.markdown(
        f"[ReDoc API reference]({API}/redoc)"
    )

    st.subheader("Research limitations")

    st.markdown("""
    - Historical catalog data is not a future earthquake forecast.
    - PAGER labels represent estimated impacts.
    - Model scores are not calibrated probabilities.
    - Label availability creates selection bias.
    - Emergency resource scenarios use synthetic data.
    - This platform is not validated for operational use.
    """)


# ==========================================================
# PAGE ROUTER
# ==========================================================

pages = {
    "Overview": overview,
    "Global Earthquake Explorer": explorer,
    "Spatial Intelligence": spatial,
    "City Intelligence": cities,
    "Machine Learning Lab": machine_learning,
    "Earthquake Classifier": classifier,
    "Explainable AI": explainable,
    "Response Optimization": optimization,
    "Research & System Status": research
}

try:

    pages[page]()

except requests.RequestException as error:

    st.error(
        "Unable to retrieve backend data. "
        "Check the FastAPI server and required artifacts."
    )

    with st.expander("Technical details"):
        st.code(str(error))

st.divider()

st.caption(
    "AEGIS AI © 2026 | Rithvik Ponugoti | "
    "Data Science & Geospatial Intelligence Research Project"
)

st.caption(
    "Research prototype — not an operational "
    "disaster warning or emergency response system."
)
