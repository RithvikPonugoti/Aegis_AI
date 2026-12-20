# AEGIS AI - Explainable AI Research Report

## Methodology

SHAP TreeExplainer applied to the selected XGBoost model
using held-out chronological test observations.

## Results

- Model: XGBoost
- Explained earthquakes: 1,268
- Model features: 5
- Most influential individual feature: sphere_x
- Most influential grouped feature: Geographic location
- Maximum score reconstruction error: 0.00000073
- Individual explanations: 4
- Missed elevated alerts: 31
- Validation checks: 12/12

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

![01_global_feature_importance](figures/explainability/01_global_feature_importance.png)

![02_grouped_feature_importance](figures/explainability/02_grouped_feature_importance.png)

![03_shap_beeswarm](figures/explainability/03_shap_beeswarm.png)

![04_shap_summary](figures/explainability/04_shap_summary.png)

![05_magnitude_dependence](figures/explainability/05_magnitude_dependence.png)

![06_depth_dependence](figures/explainability/06_depth_dependence.png)

![07_geographic_contributions](figures/explainability/07_geographic_contributions.png)

![08_waterfall_false_negative](figures/explainability/08_waterfall_false_negative.png)

![08_waterfall_false_positive](figures/explainability/08_waterfall_false_positive.png)

![08_waterfall_true_negative](figures/explainability/08_waterfall_true_negative.png)

![08_waterfall_true_positive](figures/explainability/08_waterfall_true_positive.png)

![09_error_contributions](figures/explainability/09_error_contributions.png)

