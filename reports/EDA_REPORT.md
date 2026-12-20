# AEGIS AI
## Exploratory Data Analysis Research Report

> Global Disaster Intelligence and Emergency Response Optimization

## 1. Executive Summary

- Total earthquakes: 181,597
- Dataset features: 40
- Years covered: 2000-2025
- Average magnitude: 4.829
- Maximum magnitude: 9.1
- Average depth: 64.10 km
- Major earthquakes (M7+): 387
- Statistical reports: 18
- Research visualizations: 26

## 2. Temporal Analysis

- Years analysed: 26
- Average annual count: 6,984.50
- Highest-count year: 2011
- Lowest-count year: 2001

## 3. PAGER Alert Analysis

- Labelled earthquakes: 8,450
- Unlabelled earthquakes: 173,147
- Label coverage: 4.65%
- Elevated alerts: 369
- Elevated alert prevalence among labelled events: 4.37%

| Alert | Count | Percentage of labelled events |
|---|---:|---:|
| Green | 8,081 | 95.63% |
| Yellow | 270 | 3.20% |
| Orange | 59 | 0.70% |
| Red | 40 | 0.47% |

## 4. Feature Relationships

| Feature 1 | Feature 2 | Pearson | Spearman | Paired observations |
|---|---|---:|---:|---:|
| magnitude | significance | 0.8621 | 0.9936 | 181,597 |
| felt | cdi | 0.0910 | 0.8499 | 28,138 |
| gap | nst | -0.4879 | -0.6158 | 100,691 |
| cdi | mmi | 0.6093 | 0.6066 | 6,339 |
| significance | nst | 0.5827 | 0.5782 | 114,232 |
| magnitude | nst | 0.6738 | 0.5742 | 114,232 |
| significance | felt | 0.2264 | 0.5342 | 28,138 |
| significance | cdi | 0.5013 | 0.5040 | 28,138 |
| significance | gap | -0.3671 | -0.4744 | 164,291 |
| magnitude | gap | -0.4527 | -0.4707 | 164,291 |

## 5. Statistical Hypothesis Testing

Multiple-testing correction: Holm-Bonferroni.

| Hypothesis | Adjusted p-value | Effect size | Metric | Decision |
|---|---:|---:|---|---|
| H1: Magnitude vs elevated alert | 1.320e-55 | 0.4835 | Rank-biserial correlation | Reject null hypothesis |
| H2: Depth vs elevated alert | 7.634e-13 | -0.2214 | Rank-biserial correlation | Reject null hypothesis |
| H3: Magnitude across alert categories | 2.855e-57 | 0.0315 | Eta-squared H | Reject null hypothesis |
| H4: Depth across alert categories | 2.083e-11 | 0.0061 | Eta-squared H | Reject null hypothesis |
| H5: Depth category vs elevated alert | 9.465e-10 | 0.0701 | Cramer's V | Reject null hypothesis |
| H6: Magnitude vs label availability | Below numerical precision | 0.8603 | Rank-biserial correlation | Reject null hypothesis |

## 6. Research Limitations

- Earthquake observations may be spatially and temporally dependent.
- PAGER labels represent estimated impacts, not confirmed losses.
- Missing PAGER labels must not be interpreted as green alerts.
- Label availability introduces substantial selection bias.
- Catalog completeness may vary across regions and years.
- Different magnitude scales are present in the catalog.
- Correlation does not establish causation.
- Statistical significance does not guarantee practical importance.
- Historical catalog values may differ from initial event estimates.
- This project is a research prototype, not an operational warning system.

## 7. Machine Learning Recommendations

- Use chronological train, validation and test splits.
- Exclude post-event variables that may introduce leakage.
- Compare weighted classification models against simple baselines.
- Evaluate precision, recall, PR-AUC and calibration.
- Select thresholds using validation data only.
- Assess performance across geographic regions and time periods.

## 8. Visualization Gallery

### Magnitude Distribution

![Magnitude Distribution](figures/eda/01_magnitude_distribution.png)

### Depth Distribution

![Depth Distribution](figures/eda/02_depth_distribution.png)

### Magnitude Categories

![Magnitude Categories](figures/eda/03_magnitude_categories.png)

### Depth Categories

![Depth Categories](figures/eda/04_depth_categories.png)

### Magnitude Depth Density

![Magnitude Depth Density](figures/eda/05_magnitude_depth_density.png)

### Magnitude Exceedance

![Magnitude Exceedance](figures/eda/06_magnitude_exceedance.png)

### Annual Activity

![Annual Activity](figures/eda/07_annual_activity.png)

### Monthly Activity

![Monthly Activity](figures/eda/08_monthly_activity.png)

### Temporal Heatmap

![Temporal Heatmap](figures/eda/09_temporal_heatmap.png)

### Monthly Seasonality

![Monthly Seasonality](figures/eda/10_monthly_seasonality.png)

### Major Earthquake Trends

![Major Earthquake Trends](figures/eda/11_major_earthquake_trends.png)

### Yearly Growth

![Yearly Growth](figures/eda/12_yearly_growth.png)

### Pearson Correlation

![Pearson Correlation](figures/eda/13_pearson_correlation.png)

### Spearman Correlation

![Spearman Correlation](figures/eda/14_spearman_correlation.png)

### Magnitude Feature Relationships

![Magnitude Feature Relationships](figures/eda/15_magnitude_feature_relationships.png)

### Missing Data Analysis

![Missing Data Analysis](figures/eda/16_missing_data_analysis.png)

### Missingness Correlation

![Missingness Correlation](figures/eda/17_missingness_correlation.png)

### Magnitude By Depth

![Magnitude By Depth](figures/eda/18_magnitude_by_depth.png)

### Pager Alert Distribution

![Pager Alert Distribution](figures/eda/19_pager_alert_distribution.png)

### Pager Label Availability

![Pager Label Availability](figures/eda/20_pager_label_availability.png)

### Magnitude By Alert

![Magnitude By Alert](figures/eda/21_magnitude_by_alert.png)

### Depth By Alert

![Depth By Alert](figures/eda/22_depth_by_alert.png)

### Elevated Alert By Magnitude

![Elevated Alert By Magnitude](figures/eda/23_elevated_alert_by_magnitude.png)

### Annual Label Coverage

![Annual Label Coverage](figures/eda/24_annual_label_coverage.png)

### Statistical Significance

![Statistical Significance](figures/eda/25_statistical_significance.png)

### Statistical Effect Sizes

![Statistical Effect Sizes](figures/eda/26_statistical_effect_sizes.png)

## 9. Statistical Report Inventory

- [descriptive_statistics.csv](descriptive_statistics.csv)
- [categorical_statistics.csv](categorical_statistics.csv)
- [outlier_analysis.csv](outlier_analysis.csv)
- [magnitude_exceedance.csv](magnitude_exceedance.csv)
- [annual_temporal_statistics.csv](annual_temporal_statistics.csv)
- [monthly_temporal_statistics.csv](monthly_temporal_statistics.csv)
- [seasonal_statistics.csv](seasonal_statistics.csv)
- [pearson_correlation.csv](pearson_correlation.csv)
- [spearman_correlation.csv](spearman_correlation.csv)
- [feature_relationships.csv](feature_relationships.csv)
- [missingness_correlation.csv](missingness_correlation.csv)
- [correlation_sample_sizes.csv](correlation_sample_sizes.csv)
- [pager_alert_statistics.csv](pager_alert_statistics.csv)
- [elevated_alert_analysis.csv](elevated_alert_analysis.csv)
- [pager_label_coverage.csv](pager_label_coverage.csv)
- [pager_selection_bias.csv](pager_selection_bias.csv)
- [hypothesis_test_results.csv](hypothesis_test_results.csv)
- [depth_alert_contingency.csv](depth_alert_contingency.csv)

## 10. Data Source

USGS Earthquake Catalog (ComCat), 2000-2025 UTC.

https://earthquake.usgs.gov/fdsnws/event/1/

---

AEGIS AI - Exploratory Data Analysis