import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    brier_score_loss,
    log_loss
)

from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
FIGURES = REPORTS / "figures/ml"

MODELS.mkdir(exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
SEED = 42

plt.style.use("dark_background")
plt.rcParams.update({
    "figure.facecolor": "#0B1120",
    "axes.facecolor": "#111827",
    "font.size": 11,
    "grid.alpha": 0.15
})


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def save_plot(name):
    plt.tight_layout()
    plt.savefig(
        FIGURES / name,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Generated: {name}")


# ==========================================================
# STEP 1: MACHINE LEARNING DATA PREPARATION
# ==========================================================

heading("STEP 1 - MACHINE LEARNING DATA PREPARATION")

df = pd.read_csv(
    ROOT / "data/processed/earthquakes_features.csv",
    low_memory=False
)

df = df[df["alert"].isin(
    ["green", "yellow", "orange", "red"]
)].copy()

df["time"] = pd.to_datetime(df["time"], utc=True)

df["target"] = (
    df["alert"] != "green"
).astype(int)

df = df.sort_values(
    ["time", "event_id"]
).reset_index(drop=True)

FEATURES = [
    "magnitude",
    "depth_km",
    "sphere_x",
    "sphere_y",
    "sphere_z"
]

lat = np.radians(df["latitude"])
lon = np.radians(df["longitude"])

df["sphere_x"] = np.cos(lat) * np.cos(lon)
df["sphere_y"] = np.cos(lat) * np.sin(lon)
df["sphere_z"] = np.sin(lat)

assert len(df) == 8450
assert df["event_id"].is_unique
assert df[FEATURES].notna().all().all()
assert np.isfinite(df[FEATURES].to_numpy()).all()

print(f"Labelled earthquakes: {len(df):,}")
print(f"Input features: {len(FEATURES)}")
print(f"Positive labels: {df['target'].sum():,}")
print(f"Negative labels: {(df['target'] == 0).sum():,}")


# ==========================================================
# STEP 2: CHRONOLOGICAL DATA SPLITTING
# ==========================================================

heading("STEP 2 - TEMPORAL DATA SPLITTING")

n = len(df)

train_cutoff = df.iloc[int(n * 0.70)]["time"]
test_cutoff = df.iloc[int(n * 0.85)]["time"]

train = df[df["time"] < train_cutoff].copy()

validation = df[
    (df["time"] >= train_cutoff) &
    (df["time"] < test_cutoff)
].copy()

test = df[df["time"] >= test_cutoff].copy()

assert train["time"].max() < validation["time"].min()
assert validation["time"].max() < test["time"].min()

assert len(train) + len(validation) + len(test) == n

X_train = train[FEATURES]
y_train = train["target"]

X_val = validation[FEATURES]
y_val = validation["target"]

X_test = test[FEATURES]
y_test = test["target"]

split_results = []

for name, part in [
    ("train", train),
    ("validation", validation),
    ("test", test)
]:

    assert part["target"].nunique() == 2

    split_results.append({
        "split": name,
        "records": len(part),
        "positive": int(part["target"].sum()),
        "negative": int((part["target"] == 0).sum()),
        "positive_rate": part["target"].mean(),
        "start_date": str(part["time"].min()),
        "end_date": str(part["time"].max())
    })

    print(
        f"{name.upper()}: {len(part):,} records | "
        f"Positive: {part['target'].sum()} | "
        f"{part['time'].min().date()} to "
        f"{part['time'].max().date()}"
    )

pd.DataFrame(split_results).to_csv(
    REPORTS / "ml_data_splits.csv",
    index=False
)

weight = (
    (y_train == 0).sum() /
    (y_train == 1).sum()
)

print(f"Training class weight ratio: {weight:.2f}")


# ==========================================================
# STEP 3: MODEL CONFIGURATION AND HYPERPARAMETER TUNING
# ==========================================================

heading("STEP 3 - MODEL TRAINING AND TUNING")

candidates = {
    "Dummy": [
        (
            {"strategy": "prior"},
            DummyClassifier(strategy="prior")
        )
    ],
    "Logistic Regression": [],
    "Random Forest": [],
    "XGBoost": []
}

for c in [0.01, 0.1, 1, 10]:

    candidates["Logistic Regression"].append((
        {"C": c},
        Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=c,
                class_weight="balanced",
                max_iter=2000,
                random_state=SEED
            ))
        ])
    ))

for depth in [5, 10, None]:

    for leaf in [2, 5]:

        candidates["Random Forest"].append((
            {
                "max_depth": depth,
                "min_samples_leaf": leaf
            },
            RandomForestClassifier(
                n_estimators=300,
                max_depth=depth,
                min_samples_leaf=leaf,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=4
            )
        ))

for depth in [3, 5, 7]:

    for rate in [0.03, 0.1]:

        candidates["XGBoost"].append((
            {
                "max_depth": depth,
                "learning_rate": rate
            },
            XGBClassifier(
                n_estimators=300,
                max_depth=depth,
                learning_rate=rate,
                subsample=0.8,
                colsample_bytree=0.9,
                scale_pos_weight=float(weight),
                eval_metric="logloss",
                tree_method="hist",
                random_state=SEED,
                n_jobs=4
            )
        ))

best_models = {}
tuning_results = []

for name, configurations in candidates.items():

    best_score = -1

    for parameters, model in configurations:

        start = time.perf_counter()

        model.fit(X_train, y_train)

        probability = model.predict_proba(X_val)[:, 1]

        score = average_precision_score(
            y_val,
            probability
        )

        elapsed = time.perf_counter() - start

        tuning_results.append({
            "model": name,
            "parameters": json.dumps(parameters),
            "validation_average_precision": score,
            "training_seconds": elapsed
        })

        print(
            f"{name} | {parameters} | "
            f"Val AP: {score:.4f} | {elapsed:.2f}s"
        )

        if score > best_score:

            best_score = score

            best_models[name] = {
                "model": model,
                "parameters": parameters,
                "validation_ap": float(score)
            }

pd.DataFrame(tuning_results).to_csv(
    REPORTS / "ml_hyperparameter_results.csv",
    index=False
)

winner = max(
    best_models,
    key=lambda name: best_models[name]["validation_ap"]
)

print(f"\nSelected model using validation AP: {winner}")


# ==========================================================
# STEP 4: DECISION THRESHOLD OPTIMIZATION
# ==========================================================

heading("STEP 4 - VALIDATION THRESHOLD OPTIMIZATION")

threshold_results = []

for name, info in best_models.items():

    probability = info["model"].predict_proba(
        X_val
    )[:, 1]

    precision, recall, thresholds = (
        precision_recall_curve(y_val, probability)
    )

    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros_like(precision[:-1]),
        where=(precision[:-1] + recall[:-1]) > 0
    )

    index = int(np.argmax(f1))

    threshold = float(thresholds[index])

    info["threshold"] = threshold

    threshold_results.append({
        "model": name,
        "threshold": threshold,
        "validation_f1": float(f1[index]),
        "validation_precision": float(precision[index]),
        "validation_recall": float(recall[index])
    })

    print(
        f"{name}: Threshold={threshold:.4f} | "
        f"Validation F1={f1[index]:.4f}"
    )

pd.DataFrame(threshold_results).to_csv(
    REPORTS / "ml_threshold_results.csv",
    index=False
)


# ==========================================================
# STEP 5: HELD-OUT TEST EVALUATION
# ==========================================================

heading("STEP 5 - HELD-OUT TEST EVALUATION")

results = []
predictions = {}

for name, info in best_models.items():

    model = info["model"]
    threshold = info["threshold"]

    probability = model.predict_proba(X_test)[:, 1]

    prediction = (
        probability >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        prediction,
        labels=[0, 1]
    ).ravel()

    result = {
        "model": name,
        "validation_ap": info["validation_ap"],
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, prediction),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, prediction
        ),
        "precision": precision_score(
            y_test, prediction, zero_division=0
        ),
        "recall": recall_score(
            y_test, prediction, zero_division=0
        ),
        "f1": f1_score(
            y_test, prediction, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test, probability
        ),
        "average_precision": average_precision_score(
            y_test, probability
        ),
        "brier_score": brier_score_loss(
            y_test, probability
        ),
        "log_loss": log_loss(
            y_test, probability, labels=[0, 1]
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }

    results.append(result)

    predictions[name] = {
        "probability": probability,
        "prediction": prediction
    }

    filename = name.lower().replace(" ", "_")

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "threshold": threshold,
            "model_name": name
        },
        MODELS / f"{filename}.joblib"
    )

results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORTS / "ml_model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")

print(
    results_df[
        [
            "model", "precision", "recall",
            "f1", "roc_auc", "average_precision"
        ]
    ].round(4).to_string(index=False)
)

prediction_df = test[
    ["event_id", "time", "target"]
].copy()

for name, output in predictions.items():

    key = name.lower().replace(" ", "_")

    prediction_df[f"{key}_score"] = output["probability"]
    prediction_df[f"{key}_prediction"] = output["prediction"]

prediction_df.to_csv(
    ROOT / "data/processed/ml_test_predictions.csv",
    index=False
)


# ==========================================================
# STEP 6: MODEL EVALUATION VISUALIZATIONS
# ==========================================================

heading("STEP 6 - EVALUATION VISUALIZATIONS")

colors = {
    "Dummy": "#64748B",
    "Logistic Regression": "#38BDF8",
    "Random Forest": "#2DD4BF",
    "XGBoost": "#F97316"
}

# 1. ROC curves

plt.figure(figsize=(10, 8))

for name, output in predictions.items():

    fpr, tpr, _ = roc_curve(
        y_test, output["probability"]
    )

    auc = roc_auc_score(
        y_test, output["probability"]
    )

    plt.plot(
        fpr, tpr,
        color=colors[name],
        linewidth=2,
        label=f"{name}: {auc:.3f}"
    )

plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("AEGIS AI | ROC Curves")
plt.legend()

save_plot("01_roc_curves.png")


# 2. Precision-recall curves

plt.figure(figsize=(10, 8))

for name, output in predictions.items():

    precision, recall, _ = precision_recall_curve(
        y_test, output["probability"]
    )

    ap = average_precision_score(
        y_test, output["probability"]
    )

    plt.plot(
        recall, precision,
        color=colors[name],
        linewidth=2,
        label=f"{name}: AP={ap:.3f}"
    )

plt.axhline(
    y_test.mean(),
    color="gray",
    linestyle="--",
    label="Test prevalence"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("AEGIS AI | Precision-Recall Curves")
plt.legend()

save_plot("02_precision_recall_curves.png")


# 3. Model comparison

metrics = [
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision"
]

x = np.arange(len(metrics))
width = 0.19

plt.figure(figsize=(14, 8))

for i, row in results_df.iterrows():

    plt.bar(
        x + (i - 1.5) * width,
        row[metrics].astype(float),
        width,
        color=colors[row["model"]],
        label=row["model"]
    )

plt.xticks(x, [
    "Precision", "Recall", "F1",
    "ROC-AUC", "Average precision"
])

plt.ylim(0, 1.05)
plt.title("AEGIS AI | Held-Out Model Comparison")
plt.legend()

save_plot("03_model_comparison.png")


# 4. Confusion matrices

for name, output in predictions.items():

    fig, ax = plt.subplots(figsize=(8, 7))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        output["prediction"],
        labels=[0, 1],
        display_labels=["Green", "Elevated"],
        cmap="Blues",
        colorbar=False,
        ax=ax
    )

    ax.set_title(f"AEGIS AI | {name}")

    filename = name.lower().replace(" ", "_")

    save_plot(f"04_confusion_{filename}.png")


# 5. Calibration assessment

plt.figure(figsize=(10, 8))

for name, output in predictions.items():

    observed, predicted = calibration_curve(
        y_test,
        output["probability"],
        n_bins=8,
        strategy="quantile"
    )

    plt.plot(
        predicted,
        observed,
        marker="o",
        color=colors[name],
        label=name
    )

plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("Mean predicted score")
plt.ylabel("Observed positive fraction")
plt.title("AEGIS AI | Calibration Assessment")
plt.legend()

save_plot("05_calibration_curves.png")


# 6. Temporal split distribution

split_df = pd.DataFrame(split_results)

plt.figure(figsize=(10, 7))

plt.bar(
    split_df["split"],
    split_df["negative"],
    color="#22C55E",
    label="Green"
)

plt.bar(
    split_df["split"],
    split_df["positive"],
    bottom=split_df["negative"],
    color="#F97316",
    label="Elevated"
)

plt.title("AEGIS AI | Chronological Dataset Splits")
plt.ylabel("Earthquake count")
plt.legend()

save_plot("06_temporal_splits.png")


# ==========================================================
# STEP 7: BEST MODEL SERIALIZATION
# ==========================================================

heading("STEP 7 - MODEL SERIALIZATION")

selected = best_models[winner]

bundle = {
    "model": selected["model"],
    "model_name": winner,
    "features": FEATURES,
    "threshold": selected["threshold"],
    "parameters": selected["parameters"],
    "validation_ap": selected["validation_ap"],
    "target_definition": "PAGER yellow, orange or red",
    "train_end": str(train["time"].max()),
    "validation_end": str(validation["time"].max()),
    "calibrated": False
}

joblib.dump(
    bundle,
    MODELS / "best_model.joblib"
)

winner_metrics = results_df[
    results_df["model"] == winner
].iloc[0].to_dict()

metadata = {
    "selected_model": winner,
    "selection_metric": "validation_average_precision",
    "features": FEATURES,
    "threshold": selected["threshold"],
    "parameters": selected["parameters"],
    "training_records": len(train),
    "validation_records": len(validation),
    "test_records": len(test),
    "test_metrics": winner_metrics,
    "calibrated": False
}

(MODELS / "model_metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

loaded = joblib.load(
    MODELS / "best_model.joblib"
)

original_scores = selected["model"].predict_proba(
    X_test
)[:, 1]

reloaded_scores = loaded["model"].predict_proba(
    X_test
)[:, 1]

assert np.allclose(original_scores, reloaded_scores)

print("Model serialization validation: PASSED")


# ==========================================================
# STEP 8: AUTOMATED MACHINE LEARNING VALIDATION
# ==========================================================

heading("STEP 8 - MACHINE LEARNING VALIDATION")

checks = {
    "Labelled dataset size": len(df) == 8450,
    "No duplicate events": df["event_id"].is_unique,
    "No missing model features": df[FEATURES].notna().all().all(),
    "Chronological train-validation separation":
        train["time"].max() < validation["time"].min(),
    "Chronological validation-test separation":
        validation["time"].max() < test["time"].min(),
    "Dataset split conservation":
        len(train) + len(validation) + len(test) == len(df),
    "No event overlap":
        not set(train["event_id"]) & set(test["event_id"]) and
        not set(train["event_id"]) & set(validation["event_id"]) and
        not set(validation["event_id"]) & set(test["event_id"]),
    "Four model families evaluated": len(results_df) == 4,
    "Valid classification metrics":
        results_df[metrics].ge(0).all().all() and
        results_df[metrics].le(1).all().all(),
    "Valid thresholds":
        results_df["threshold"].between(0, 1).all(),
    "Complete test predictions":
        len(prediction_df) == len(test),
    "Model reload consistency":
        np.allclose(original_scores, reloaded_scores),
    "Model selected using validation data":
        winner == max(
            best_models,
            key=lambda name: best_models[name]["validation_ap"]
        )
}

validation_report = pd.DataFrame([
    {"check": name, "passed": bool(value)}
    for name, value in checks.items()
])

validation_report.to_csv(
    REPORTS / "ml_validation.csv",
    index=False
)

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'}: {name}")

assert validation_report["passed"].all()


# ==========================================================
# STEP 9: AUTOMATED MACHINE LEARNING REPORT
# ==========================================================

heading("STEP 9 - MACHINE LEARNING REPORT")

lines = [
    "# AEGIS AI - Machine Learning Research Report",
    "",
    "## Objective",
    "",
    "Retrospective classification of elevated USGS PAGER alerts.",
    "",
    "## Dataset",
    "",
    f"- Labelled earthquakes: {len(df):,}",
    f"- Positive labels: {df['target'].sum():,}",
    f"- Training records: {len(train):,}",
    f"- Validation records: {len(validation):,}",
    f"- Test records: {len(test):,}",
    "",
    "## Methodology",
    "",
    "- Chronological 70/15/15 split, approximately.",
    "- Class-weighted supervised learning.",
    "- Hyperparameter selection using validation average precision.",
    "- Classification thresholds selected using validation F1.",
    "- Held-out test evaluation.",
    "",
    "## Model Comparison",
    "",
    "| Model | Precision | Recall | F1 | ROC-AUC | Average Precision |",
    "|---|---:|---:|---:|---:|---:|"
]

for _, row in results_df.iterrows():

    lines.append(
        f"| {row['model']} | "
        f"{row['precision']:.4f} | "
        f"{row['recall']:.4f} | "
        f"{row['f1']:.4f} | "
        f"{row['roc_auc']:.4f} | "
        f"{row['average_precision']:.4f} |"
    )

lines.extend([
    "",
    "## Selected Model",
    "",
    f"- Model: {winner}",
    f"- Validation AP: {selected['validation_ap']:.4f}",
    f"- Test ROC-AUC: {winner_metrics['roc_auc']:.4f}",
    f"- Test average precision: {winner_metrics['average_precision']:.4f}",
    f"- Test F1: {winner_metrics['f1']:.4f}",
    f"- Test recall: {winner_metrics['recall']:.4f}",
    f"- Decision threshold: {selected['threshold']:.4f}",
    "",
    "## Limitations",
    "",
    "- PAGER alerts are estimated impacts, not confirmed losses.",
    "- Label availability introduces substantial selection bias.",
    "- Historical catalog values may differ from initial estimates.",
    "- Model scores are not calibrated probabilities.",
    "- Class weighting can distort probability calibration.",
    "- Temporal splitting does not eliminate all spatial dependence.",
    "- Validation data is reused for tuning and threshold selection.",
    "- The small number of positive labels limits statistical certainty.",
    "- This model is not validated for operational disaster response.",
    "",
    "## Visualization Gallery",
    ""
])

for path in sorted(FIGURES.glob("*.png")):

    lines.extend([
        f"![{path.stem}](figures/ml/{path.name})",
        ""
    ])

(REPORTS / "ML_REPORT.md").write_text(
    "\n".join(lines),
    encoding="utf-8"
)

heading("PHASE 6 - FINAL SUMMARY")

print(f"Labelled earthquakes: {len(df):,}")
print(f"Models evaluated: {len(results_df)}")
print(f"Configurations tested: {len(tuning_results)}")
print(f"Selected model: {winner}")
print(f"Test ROC-AUC: {winner_metrics['roc_auc']:.4f}")
print(f"Test average precision: {winner_metrics['average_precision']:.4f}")
print(f"Test precision: {winner_metrics['precision']:.4f}")
print(f"Test recall: {winner_metrics['recall']:.4f}")
print(f"Test F1-score: {winner_metrics['f1']:.4f}")
print(f"Validation checks: {validation_report['passed'].sum()}/{len(checks)}")
print(f"Execution time: {time.perf_counter()-START:.2f} seconds")
print("PHASE 6 COMPLETE")
print("=" * 65)
