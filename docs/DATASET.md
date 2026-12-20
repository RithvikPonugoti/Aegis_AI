# AEGIS AI — Global Earthquake Dataset

## Overview

A historical earthquake dataset designed for geospatial
intelligence, impact estimation and emergency response
optimization research.

## Data Source

- Provider: United States Geological Survey (USGS)
- Source: USGS Earthquake Catalog
- API: https://earthquake.usgs.gov/fdsnws/event/1/
- Coverage: Global
- Period: January 2000 to December 2025
- Minimum magnitude: 4.5

## Data Engineering

- Monthly API ingestion
- Automatic request retries
- Resumable yearly checkpoints
- Duplicate event detection
- Coordinate validation
- UTC timestamp standardization
- Missing value auditing
- Temporal and geographic feature engineering

## Dataset Statistics

- Raw records: 181,598
- Cleaned records: 181,597
- Removed records: 1
- Data retention: 99.9994%
- Duplicate event IDs: 0
- Original variables: 18
- Available PAGER labels: 8,450

## Machine Learning Target

The preliminary elevated_alert target uses:

- 0: Green PAGER alert
- 1: Yellow, orange or red PAGER alert
- Missing: No available PAGER assessment

Missing labels are not treated as negative examples.

## Known Limitations

- Most earthquakes do not have PAGER assessments.
- Impact labels exhibit severe class imbalance.
- Label availability may introduce selection bias.
- Historical reporting coverage varies across regions.
- Multiple magnitude measurement scales are present.
- Estimated seismic energy is an approximation.
- Tsunami flags do not confirm tsunami occurrence.
- Historical earthquake counts do not directly measure risk.
- Final catalog values may differ from initial event reports.
- Post-event measurements may introduce target leakage.

## Intended Use

- Historical seismic activity analysis
- Geospatial disaster intelligence
- Research-oriented impact classification
- Emergency resource allocation simulations

## Disclaimer

AEGIS AI is a research and educational prototype.
It is not an operational earthquake prediction, emergency
warning or disaster response system.
