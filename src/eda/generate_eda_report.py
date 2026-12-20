from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures/eda"

expected_reports = [
    "descriptive_statistics.csv",
    "categorical_statistics.csv",
    "outlier_analysis.csv",
    "magnitude_exceedance.csv",
    "annual_temporal_statistics.csv",
    "monthly_temporal_statistics.csv",
    "seasonal_statistics.csv",
    "pearson_correlation.csv",
    "spearman_correlation.csv",
    "feature_relationships.csv",
    "missingness_correlation.csv",
    "correlation_sample_sizes.csv",
    "pager_alert_statistics.csv",
    "elevated_alert_analysis.csv",
    "pager_label_coverage.csv",
    "pager_selection_bias.csv",
    "hypothesis_test_results.csv",
    "depth_alert_contingency.csv"
]

expected_figures = [
    "01_magnitude_distribution.png",
    "02_depth_distribution.png",
    "03_magnitude_categories.png",
    "04_depth_categories.png",
    "05_magnitude_depth_density.png",
    "06_magnitude_exceedance.png",
    "07_annual_activity.png",
    "08_monthly_activity.png",
    "09_temporal_heatmap.png",
    "10_monthly_seasonality.png",
    "11_major_earthquake_trends.png",
    "12_yearly_growth.png",
    "13_pearson_correlation.png",
    "14_spearman_correlation.png",
    "15_magnitude_feature_relationships.png",
    "16_missing_data_analysis.png",
    "17_missingness_correlation.png",
    "18_magnitude_by_depth.png",
    "19_pager_alert_distribution.png",
    "20_pager_label_availability.png",
    "21_magnitude_by_alert.png",
    "22_depth_by_alert.png",
    "23_elevated_alert_by_magnitude.png",
    "24_annual_label_coverage.png",
    "25_statistical_significance.png",
    "26_statistical_effect_sizes.png"
]

print("=" * 65)
print("AEGIS AI - EDA REPORT GENERATION")
print("=" * 65)

errors = []

for name in expected_reports:
    path = REPORTS / name

    try:
        data = pd.read_csv(path)
        if data.empty:
            raise ValueError("Empty report")
        print(f"PASS CSV: {name}")
    except Exception as error:
        errors.append(f"{name}: {error}")

for name in expected_figures:
    path = FIGURES / name

    try:
        with Image.open(path) as img:
            img.verify()

        print(f"PASS PNG: {name}")
    except Exception as error:
        errors.append(f"{name}: {error}")

if errors:
    print("\nVALIDATION FAILED")

    for error in errors:
        print(error)

    raise SystemExit(1)

df = pd.read_csv(
    ROOT / "data/processed/earthquakes_features.csv",
    low_memory=False
)

annual = pd.read_csv(
    REPORTS / "annual_temporal_statistics.csv"
)

hypotheses = pd.read_csv(
    REPORTS / "hypothesis_test_results.csv"
)

relationships = pd.read_csv(
    REPORTS / "feature_relationships.csv"
)

labelled = df[df["alert"].isin(
    ["green", "yellow", "orange", "red"]
)]

elevated = labelled[labelled["alert"] != "green"]

total = len(df)

lines = [
    "# AEGIS AI",
    "## Exploratory Data Analysis Research Report",
    "",
    "> Global Disaster Intelligence and Emergency Response Optimization",
    "",
    "## 1. Executive Summary",
    "",
    f"- Total earthquakes: {total:,}",
    f"- Dataset features: {df.shape[1]}",
    f"- Years covered: {df['year'].min()}-{df['year'].max()}",
    f"- Average magnitude: {df['magnitude'].mean():.3f}",
    f"- Maximum magnitude: {df['magnitude'].max():.1f}",
    f"- Average depth: {df['depth_km'].mean():.2f} km",
    f"- Major earthquakes (M7+): {(df['magnitude'] >= 7).sum():,}",
    f"- Statistical reports: {len(expected_reports)}",
    f"- Research visualizations: {len(expected_figures)}",
    "",
    "## 2. Temporal Analysis",
    "",
    f"- Years analysed: {len(annual)}",
    f"- Average annual count: {annual['earthquake_count'].mean():,.2f}",
    f"- Highest-count year: {annual.loc[annual['earthquake_count'].idxmax(), 'year']}",
    f"- Lowest-count year: {annual.loc[annual['earthquake_count'].idxmin(), 'year']}",
    "",
    "## 3. PAGER Alert Analysis",
    "",
    f"- Labelled earthquakes: {len(labelled):,}",
    f"- Unlabelled earthquakes: {total-len(labelled):,}",
    f"- Label coverage: {len(labelled)/total*100:.2f}%",
    f"- Elevated alerts: {len(elevated):,}",
    f"- Elevated alert prevalence among labelled events: {len(elevated)/len(labelled)*100:.2f}%",
    "",
    "| Alert | Count | Percentage of labelled events |",
    "|---|---:|---:|"
]

for alert in ["green", "yellow", "orange", "red"]:
    count = (labelled["alert"] == alert).sum()

    lines.append(
        f"| {alert.title()} | {count:,} | "
        f"{count/len(labelled)*100:.2f}% |"
    )

lines.extend([
    "",
    "## 4. Feature Relationships",
    "",
    "| Feature 1 | Feature 2 | Pearson | Spearman | Paired observations |",
    "|---|---|---:|---:|---:|"
])

for _, row in relationships.head(10).iterrows():

    lines.append(
        f"| {row['feature_1']} | "
        f"{row['feature_2']} | "
        f"{row['pearson']:.4f} | "
        f"{row['spearman']:.4f} | "
        f"{int(row['paired_observations']):,} |"
    )

lines.extend([
    "",
    "## 5. Statistical Hypothesis Testing",
    "",
    "Multiple-testing correction: Holm-Bonferroni.",
    "",
    "| Hypothesis | Adjusted p-value | Effect size | Metric | Decision |",
    "|---|---:|---:|---|---|"
])

for _, row in hypotheses.iterrows():

    p = row["adjusted_p_value"]

    p_text = (
        "Below numerical precision"
        if p == 0
        else f"{p:.3e}"
    )

    lines.append(
        f"| {row['hypothesis']} | "
        f"{p_text} | "
        f"{row['effect_size']:.4f} | "
        f"{row['effect_type']} | "
        f"{row['decision']} |"
    )

lines.extend([
    "",
    "## 6. Research Limitations",
    "",
    "- Earthquake observations may be spatially and temporally dependent.",
    "- PAGER labels represent estimated impacts, not confirmed losses.",
    "- Missing PAGER labels must not be interpreted as green alerts.",
    "- Label availability introduces substantial selection bias.",
    "- Catalog completeness may vary across regions and years.",
    "- Different magnitude scales are present in the catalog.",
    "- Correlation does not establish causation.",
    "- Statistical significance does not guarantee practical importance.",
    "- Historical catalog values may differ from initial event estimates.",
    "- This project is a research prototype, not an operational warning system.",
    "",
    "## 7. Machine Learning Recommendations",
    "",
    "- Use chronological train, validation and test splits.",
    "- Exclude post-event variables that may introduce leakage.",
    "- Compare weighted classification models against simple baselines.",
    "- Evaluate precision, recall, PR-AUC and calibration.",
    "- Select thresholds using validation data only.",
    "- Assess performance across geographic regions and time periods.",
    "",
    "## 8. Visualization Gallery",
    ""
])

for name in expected_figures:

    title = name[3:-4].replace("_", " ").title()

    lines.extend([
        f"### {title}",
        "",
        f"![{title}](figures/eda/{name})",
        ""
    ])

lines.extend([
    "## 9. Statistical Report Inventory",
    ""
])

for name in expected_reports:
    lines.append(f"- [{name}]({name})")

lines.extend([
    "",
    "## 10. Data Source",
    "",
    "USGS Earthquake Catalog (ComCat), 2000-2025 UTC.",
    "",
    "https://earthquake.usgs.gov/fdsnws/event/1/",
    "",
    "---",
    "",
    "AEGIS AI - Exploratory Data Analysis"
])

output = REPORTS / "EDA_REPORT.md"

output.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

print("\nVALIDATION SUMMARY")
print(f"CSV reports verified: {len(expected_reports)}")
print(f"PNG visualizations verified: {len(expected_figures)}")
print(f"Total artifacts verified: {len(expected_reports)+len(expected_figures)}")
print(f"Earthquakes analysed: {total:,}")
print(f"Hypotheses tested: {len(hypotheses)}")
print(f"Significant hypotheses: {hypotheses['significant'].sum()}")
print(f"Research report: {output}")

print("=" * 65)
print("EDA REPORT GENERATION COMPLETE")
print("=" * 65)
