import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from scipy.special import expit

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from explanation_engine import (
    FEATURES,
    load_engine,
    explain_earthquake
)

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures/explainability"

FIGURES.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

plt.style.use("dark_background")
plt.rcParams.update({
    "figure.facecolor": "#0B1120",
    "axes.facecolor": "#111827",
    "font.size": 11
})


def heading(title):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def save(name):

    plt.tight_layout()
    plt.savefig(
        FIGURES / name,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close("all")

    print(f"Generated: {name}")


# ==========================================================
# STEP 1: LOAD MODEL AND HELD-OUT DATA
# ==========================================================

heading("STEP 1 - LOAD MODEL AND TEST DATA")

bundle, explainer = load_engine()

model = bundle["model"]
threshold = bundle["threshold"]

df = pd.read_csv(
    ROOT / "data/processed/earthquakes_features.csv",
    low_memory=False
)

test_predictions = pd.read_csv(
    ROOT / "data/processed/ml_test_predictions.csv"
)

df = test_predictions[
    ["event_id", "target"]
].merge(
    df,
    on="event_id",
    how="inner",
    validate="one_to_one"
)

assert len(df) == len(test_predictions)

lat = np.radians(df["latitude"])
lon = np.radians(df["longitude"])

df["sphere_x"] = np.cos(lat) * np.cos(lon)
df["sphere_y"] = np.cos(lat) * np.sin(lon)
df["sphere_z"] = np.sin(lat)

X = df[FEATURES]

scores = model.predict_proba(X)[:, 1]

df["model_score"] = scores

df["prediction"] = (
    scores >= threshold
).astype(int)

print(f"Selected model: {bundle['model_name']}")
print(f"Test earthquakes: {len(df):,}")
print(f"Features: {len(FEATURES)}")
print(f"Decision threshold: {threshold:.4f}")


# ==========================================================
# STEP 2: CALCULATE SHAP VALUES
# ==========================================================

heading("STEP 2 - SHAP EXPLANATION CALCULATION")

explanations = explainer(X)

values = explanations.values

assert values.shape == X.shape
assert np.isfinite(values).all()

base_values = np.broadcast_to(
    np.asarray(explanations.base_values).reshape(-1),
    (len(X),)
)

reconstructed_margin = (
    base_values + values.sum(axis=1)
)

reconstructed_scores = expit(
    reconstructed_margin
)

maximum_error = float(
    np.max(
        np.abs(reconstructed_scores - scores)
    )
)

print(f"SHAP matrix: {values.shape}")
print(f"Maximum reconstruction error: {maximum_error:.8f}")

shap_df = pd.DataFrame(
    values,
    columns=[f"shap_{name}" for name in FEATURES]
)

shap_df.insert(
    0,
    "event_id",
    df["event_id"].to_numpy()
)

shap_df["base_log_odds"] = base_values
shap_df["model_score"] = scores

shap_df.to_csv(
    ROOT / "data/processed/shap_test_values.csv",
    index=False
)


# ==========================================================
# STEP 3: GLOBAL FEATURE IMPORTANCE
# ==========================================================

heading("STEP 3 - GLOBAL FEATURE IMPORTANCE")

importance = pd.DataFrame({
    "feature": FEATURES,
    "mean_absolute_shap": np.abs(values).mean(axis=0),
    "mean_signed_shap": values.mean(axis=0),
    "standard_deviation": values.std(axis=0)
})

importance["importance_pct"] = (
    importance["mean_absolute_shap"] /
    importance["mean_absolute_shap"].sum() * 100
)

importance = importance.sort_values(
    "mean_absolute_shap",
    ascending=False
)

importance.to_csv(
    REPORTS / "shap_feature_importance.csv",
    index=False
)

grouped_values = np.column_stack([
    values[:, 0],
    values[:, 1],
    values[:, 2:].sum(axis=1)
])

grouped_importance = pd.DataFrame({
    "feature": [
        "Magnitude",
        "Depth",
        "Geographic location"
    ],
    "mean_absolute_shap": (
        np.abs(grouped_values).mean(axis=0)
    )
}).sort_values(
    "mean_absolute_shap",
    ascending=False
)

grouped_importance.to_csv(
    REPORTS / "shap_grouped_importance.csv",
    index=False
)

print(importance.round(4).to_string(index=False))

print("\nGROUPED FEATURE IMPORTANCE")
print(grouped_importance.round(4).to_string(index=False))


# ==========================================================
# STEP 4: GLOBAL EXPLANATION VISUALIZATIONS
# ==========================================================

heading("STEP 4 - GLOBAL EXPLANATION VISUALIZATIONS")

ranking = importance.sort_values(
    "mean_absolute_shap"
)

plt.figure(figsize=(11, 7))

plt.barh(
    ranking["feature"],
    ranking["mean_absolute_shap"],
    color="#38BDF8"
)

plt.xlabel("Mean absolute SHAP value")
plt.title("AEGIS AI | Global Feature Importance")

save("01_global_feature_importance.png")


plt.figure(figsize=(11, 7))

ranking = grouped_importance.sort_values(
    "mean_absolute_shap"
)

plt.barh(
    ranking["feature"],
    ranking["mean_absolute_shap"],
    color="#2DD4BF"
)

plt.xlabel("Mean absolute grouped SHAP value")
plt.title("AEGIS AI | Grouped Feature Importance")

save("02_grouped_feature_importance.png")


with plt.style.context("default"):

    shap.plots.beeswarm(
        explanations,
        max_display=5,
        show=False,
        plot_size=(11, 7)
    )

    plt.title("AEGIS AI | SHAP Beeswarm")

    save("03_shap_beeswarm.png")


with plt.style.context("default"):

    shap.plots.bar(
        explanations,
        max_display=5,
        show=False
    )

    plt.title("AEGIS AI | SHAP Summary")

    save("04_shap_summary.png")


# ==========================================================
# STEP 5: FEATURE DEPENDENCE ANALYSIS
# ==========================================================

heading("STEP 5 - FEATURE DEPENDENCE ANALYSIS")

plt.figure(figsize=(11, 7))

scatter = plt.scatter(
    df["magnitude"],
    values[:, 0],
    c=df["depth_km"],
    cmap="viridis",
    s=15,
    alpha=0.65
)

plt.colorbar(scatter, label="Depth (km)")
plt.axhline(0, linestyle="--", color="gray")
plt.xlabel("Magnitude")
plt.ylabel("Magnitude SHAP contribution")
plt.title("AEGIS AI | Magnitude Dependence")

save("05_magnitude_dependence.png")


plt.figure(figsize=(11, 7))

scatter = plt.scatter(
    df["depth_km"],
    values[:, 1],
    c=df["magnitude"],
    cmap="plasma",
    s=15,
    alpha=0.65
)

plt.colorbar(scatter, label="Magnitude")
plt.axhline(0, linestyle="--", color="gray")
plt.xlabel("Depth (km)")
plt.ylabel("Depth SHAP contribution")
plt.title("AEGIS AI | Depth Dependence")

save("06_depth_dependence.png")


plt.figure(figsize=(15, 8))

scatter = plt.scatter(
    df["longitude"],
    df["latitude"],
    c=grouped_values[:, 2],
    cmap="coolwarm",
    s=20,
    alpha=0.8
)

plt.colorbar(
    scatter,
    label="Combined geographic SHAP contribution"
)

plt.xlim(-180, 180)
plt.ylim(-90, 90)
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("AEGIS AI | Geographic Model Contributions")

save("07_geographic_contributions.png")


# ==========================================================
# STEP 6: INDIVIDUAL PREDICTION EXPLANATIONS
# ==========================================================

heading("STEP 6 - INDIVIDUAL EXPLANATIONS")

actual = df["target"].to_numpy()
predicted = df["prediction"].to_numpy()

cases = {
    "true_positive": np.where(
        (actual == 1) & (predicted == 1)
    )[0],

    "true_negative": np.where(
        (actual == 0) & (predicted == 0)
    )[0],

    "false_positive": np.where(
        (actual == 0) & (predicted == 1)
    )[0],

    "false_negative": np.where(
        (actual == 1) & (predicted == 0)
    )[0]
}

case_reports = []

for name, indices in cases.items():

    if len(indices) == 0:
        continue

    if name in ["true_positive", "false_positive"]:

        index = int(
            indices[np.argmax(scores[indices])]
        )

    else:

        index = int(
            indices[np.argmin(scores[indices])]
        )

    row = df.iloc[index]

    result = explain_earthquake(
        float(row["magnitude"]),
        float(row["depth_km"]),
        float(row["latitude"]),
        float(row["longitude"])
    )

    result.update({
        "case": name,
        "event_id": str(row["event_id"]),
        "place": str(row["place"]),
        "actual_alert": str(row["alert"]),
        "magnitude": float(row["magnitude"]),
        "depth_km": float(row["depth_km"])
    })

    case_reports.append(result)

    with plt.style.context("default"):

        shap.plots.waterfall(
            explanations[index],
            max_display=5,
            show=False
        )

        plt.title(
            f"AEGIS AI | {name.replace('_', ' ').title()}"
        )

        save(f"08_waterfall_{name}.png")

    print(
        f"{name}: "
        f"Score={scores[index]:.4f} | "
        f"Dominant={result['dominant_feature']}"
    )

(REPORTS / "individual_explanations.json").write_text(
    json.dumps(case_reports, indent=2),
    encoding="utf-8"
)


# ==========================================================
# STEP 7: MODEL ERROR ANALYSIS
# ==========================================================

heading("STEP 7 - MODEL ERROR ANALYSIS")

df["outcome"] = np.select(
    [
        (actual == 1) & (predicted == 1),
        (actual == 0) & (predicted == 0),
        (actual == 0) & (predicted == 1),
        (actual == 1) & (predicted == 0)
    ],
    [
        "True positive",
        "True negative",
        "False positive",
        "False negative"
    ],
    default="Unknown"
)

errors = df.groupby("outcome").agg(
    earthquake_count=("event_id", "count"),
    average_magnitude=("magnitude", "mean"),
    average_depth=("depth_km", "mean"),
    average_model_score=("model_score", "mean")
).reset_index()

errors.to_csv(
    REPORTS / "model_error_analysis.csv",
    index=False
)

for i, name in enumerate([
    "magnitude",
    "depth",
    "geography"
]):

    df[f"contribution_{name}"] = (
        grouped_values[:, i]
    )

error_contributions = df.groupby(
    "outcome"
)[[
    "contribution_magnitude",
    "contribution_depth",
    "contribution_geography"
]].mean()

error_contributions.to_csv(
    REPORTS / "error_shap_contributions.csv"
)

missed = df[
    df["outcome"] == "False negative"
][[
    "event_id", "time", "place",
    "magnitude", "depth_km", "alert",
    "model_score"
]]

missed.to_csv(
    REPORTS / "missed_elevated_alerts.csv",
    index=False
)

print(errors.round(4).to_string(index=False))

print(f"\nMissed elevated alerts: {len(missed)}")

error_contributions.plot(
    kind="bar",
    figsize=(13, 8),
    color=["#38BDF8", "#F97316", "#2DD4BF"]
)

plt.axhline(0, color="gray", linestyle="--")
plt.ylabel("Mean signed SHAP contribution")
plt.xlabel("Classification outcome")
plt.xticks(rotation=15)
plt.title("AEGIS AI | Explanation-Based Error Analysis")

save("09_error_contributions.png")


# ==========================================================
# STEP 8: EXPLANATION ENGINE DEMONSTRATION
# ==========================================================

heading("STEP 8 - EXPLANATION ENGINE DEMONSTRATION")

demo = explain_earthquake(
    magnitude=7.2,
    depth_km=20,
    latitude=35.6762,
    longitude=139.6503
)

(REPORTS / "explanation_demo.json").write_text(
    json.dumps(demo, indent=2),
    encoding="utf-8"
)

print(json.dumps(demo, indent=2))


# ==========================================================
# STEP 9: AUTOMATED VALIDATION
# ==========================================================

heading("STEP 9 - EXPLAINABILITY VALIDATION")

checks = {
    "Expected test records":
        len(df) == 1268,

    "SHAP matrix dimensions":
        values.shape == X.shape,

    "Finite SHAP values":
        np.isfinite(values).all(),

    "SHAP additivity":
        maximum_error < 1e-4,

    "Original test score consistency":
        np.allclose(
            scores,
            test_predictions["xgboost_score"],
            atol=1e-6
        ),

    "Original classification consistency":
        np.array_equal(
            predicted,
            test_predictions["xgboost_prediction"]
        ),

    "Importance percentage conservation":
        np.isclose(
            importance["importance_pct"].sum(),
            100
        ),

    "Grouped contribution conservation":
        np.allclose(
            grouped_values.sum(axis=1),
            values.sum(axis=1),
            atol=1e-5
        ),

    "Error category conservation":
        errors["earthquake_count"].sum() == len(df),

    "Valid demonstration score":
        0 <= demo["model_score"] <= 1,

    "Explanation engine additivity":
        np.isclose(
            expit(
                demo["base_log_odds"] +
                sum(demo["feature_contributions"].values())
            ),
            demo["model_score"],
            atol=1e-4
        ),

    "Individual explanations generated":
        len(case_reports) == sum(
            len(indices) > 0
            for indices in cases.values()
        )
}

validation = pd.DataFrame([
    {"check": name, "passed": bool(value)}
    for name, value in checks.items()
])

validation.to_csv(
    REPORTS / "explainability_validation.csv",
    index=False
)

for name, passed in checks.items():

    print(
        f"{'PASS' if passed else 'FAIL'}: {name}"
    )

assert validation["passed"].all()


# ==========================================================
# STEP 10: AUTOMATED RESEARCH REPORT
# ==========================================================

heading("STEP 10 - EXPLAINABILITY REPORT")

report = f"""# AEGIS AI - Explainable AI Research Report

## Methodology

SHAP TreeExplainer applied to the selected XGBoost model
using held-out chronological test observations.

## Results

- Model: {bundle['model_name']}
- Explained earthquakes: {len(df):,}
- Model features: {len(FEATURES)}
- Most influential individual feature: {importance.iloc[0]['feature']}
- Most influential grouped feature: {grouped_importance.iloc[0]['feature']}
- Maximum score reconstruction error: {maximum_error:.8f}
- Individual explanations: {len(case_reports)}
- Missed elevated alerts: {len(missed)}
- Validation checks: {validation['passed'].sum()}/{len(validation)}

## Interpretation

Positive SHAP values increase the raw model margin.
Negative SHAP values decrease the raw model margin.

Geographic contributions combine the three spherical
coordinate features for easier interpretation.

SHAP values explain the fitted model, not the physical
causes of earthquake damage.

## Limitations

- Feature contributions are expressed in raw model log-odds.
- Model scores are not calibrated probabilities.
- Geographic features may capture catalog selection effects.
- SHAP importance does not establish causation.
- Grouped importance is a descriptive aggregation.
- Individual examples were selected retrospectively.
- Error analysis must not be used to tune the model against
  the held-out test set.
- This system is not an operational disaster warning tool.

## Visualization Gallery

"""

for path in sorted(FIGURES.glob("*.png")):

    report += (
        f"![{path.stem}]"
        f"(figures/explainability/{path.name})\n\n"
    )

(REPORTS / "EXPLAINABILITY_REPORT.md").write_text(
    report,
    encoding="utf-8"
)

heading("PHASE 8 - FINAL SUMMARY")

print(f"Model: {bundle['model_name']}")
print(f"Earthquakes explained: {len(df):,}")
print(f"SHAP values calculated: {values.size:,}")
print(f"Most influential feature: {importance.iloc[0]['feature']}")
print(f"Most influential group: {grouped_importance.iloc[0]['feature']}")
print(f"Individual explanations: {len(case_reports)}")
print(f"Missed elevated alerts analysed: {len(missed)}")
print(f"Visualizations: {len(list(FIGURES.glob('*.png')))}")
print(f"Validation checks: {validation['passed'].sum()}/{len(validation)}")
print(f"Execution time: {time.perf_counter()-START:.2f} seconds")
print("PHASE 8 COMPLETE")
print("=" * 65)
