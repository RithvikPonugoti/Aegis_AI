# AEGIS AI - Machine Learning Research Report

## Objective

Retrospective classification of elevated USGS PAGER alerts.

## Dataset

- Labelled earthquakes: 8,450
- Positive labels: 369
- Training records: 5,915
- Validation records: 1,267
- Test records: 1,268

## Methodology

- Chronological 70/15/15 split, approximately.
- Class-weighted supervised learning.
- Hyperparameter selection using validation average precision.
- Classification thresholds selected using validation F1.
- Held-out test evaluation.

## Model Comparison

| Model | Precision | Recall | F1 | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|
| Dummy | 0.0426 | 1.0000 | 0.0817 | 0.5000 | 0.0426 |
| Logistic Regression | 0.2500 | 0.5370 | 0.3412 | 0.8938 | 0.3836 |
| Random Forest | 0.8095 | 0.3148 | 0.4533 | 0.9540 | 0.5690 |
| XGBoost | 0.7188 | 0.4259 | 0.5349 | 0.9575 | 0.6134 |

## Selected Model

- Model: XGBoost
- Validation AP: 0.7274
- Test ROC-AUC: 0.9575
- Test average precision: 0.6134
- Test F1: 0.5349
- Test recall: 0.4259
- Decision threshold: 0.6915

## Limitations

- PAGER alerts are estimated impacts, not confirmed losses.
- Label availability introduces substantial selection bias.
- Historical catalog values may differ from initial estimates.
- Model scores are not calibrated probabilities.
- Class weighting can distort probability calibration.
- Temporal splitting does not eliminate all spatial dependence.
- Validation data is reused for tuning and threshold selection.
- The small number of positive labels limits statistical certainty.
- This model is not validated for operational disaster response.

## Visualization Gallery

![01_roc_curves](figures/ml/01_roc_curves.png)

![02_precision_recall_curves](figures/ml/02_precision_recall_curves.png)

![03_model_comparison](figures/ml/03_model_comparison.png)

![04_confusion_dummy](figures/ml/04_confusion_dummy.png)

![04_confusion_logistic_regression](figures/ml/04_confusion_logistic_regression.png)

![04_confusion_random_forest](figures/ml/04_confusion_random_forest.png)

![04_confusion_xgboost](figures/ml/04_confusion_xgboost.png)

![05_calibration_curves](figures/ml/05_calibration_curves.png)

![06_temporal_splits](figures/ml/06_temporal_splits.png)
