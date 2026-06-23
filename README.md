# GRIDLOCK2: Traffic Event Priority Prediction and Resource Allocation

## Problem Statement

Urban traffic teams need to identify high-priority traffic events early and allocate personnel, barricading, and diversion resources quickly. This project predicts event priority using only information available at event creation time, then converts the predicted priority into operational recommendations.

## Solution Overview

The final solution is a leakage-safe machine learning pipeline with a recommendation engine:

1. Load raw traffic event data from `data/raw/events.csv`.
2. Engineer safe location, time, and categorical features.
3. Remove target-derived, future, identifier, and duplicate-leakage features before model training.
4. Train and compare Logistic Regression, Random Forest, XGBoost, and LightGBM.
5. Save the best model and generate predicted-priority based deployment recommendations.
6. Produce executive summaries, plots, and final reports for submission.

## Dataset Description

The dataset contains 8,173 traffic event records with raw event fields such as location, event cause, timestamps, administrative identifiers, status fields, and priority labels. The target variable is `priority`.

Rows with missing target values are removed before modeling, and duplicate rows are checked before the train/test split.

## Architecture

```text
data/raw/events.csv
        |
        v
src/pipeline_v2.py
        |
        +--> src/feature_engineering.py
        +--> data/processed/model_data.csv
        |
        +--> src/model_training.py
        +--> models/best_model.pkl
        +--> models/scaler.pkl
        +--> models/label_encoder.pkl
        +--> models/feature_names.txt
        +--> outputs/model_metrics.csv
        +--> outputs/leakage_audit.csv
        |
        +--> src/recommendation_engine.py
        +--> outputs/recommendations.csv
        +--> outputs/executive_report.json
        +--> outputs/executive_report.csv
```

## Leakage Prevention

The final pipeline excludes target-derived, future-information, duration, status, comment, identifier, encoded-identifier, global-frequency, and risk-flag features from model training.

Forbidden columns are not present in `models/feature_names.txt` or `outputs/leakage_audit.csv`, including:

```text
priority
impact_score
impact_category
status
id_encoded
kgid_encoded
created_by_id_encoded
resolved_datetime
closed_datetime
modified_datetime
```

The final leakage audit is saved at:

```text
outputs/leakage_audit.csv
```

## Feature Engineering

Final training features include safe geographic, time, and categorical features:

```text
latitude
longitude
endlatitude
endlongitude
age_of_truck
hour
weekday
month
quarter
is_weekend
rush_hour
hour_sin
hour_cos
weekday_sin
weekday_cos
month_sin
month_cos
event_cause_encoded
zone_encoded
junction_encoded
```

## Models Used

The final pipeline evaluates:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM

SMOTE is applied only to the training split. Model selection uses weighted F1 score on the holdout set, with 5-fold stratified cross-validation reported for additional validation.

## Results

Best Model: LightGBM

| Metric | Final Value |
| --- | ---: |
| Accuracy | 94.74% |
| Weighted F1 Score | 94.70% |
| CV Weighted F1 Score | 95.46% |

Model comparison is saved at:

```text
outputs/model_metrics.csv
outputs/figures/model_comparison_final.png
outputs/figures/confusion_matrix_final.png
```

Final feature importance is saved at:

```text
outputs/reports/feature_importance_final.csv
outputs/figures/feature_importance_final.png
```

## Recommendation Engine

The recommendation engine uses model `predicted_priority`, not the original target label. It produces:

- `predicted_priority`
- `deployment_urgency`
- `severity`
- `total_personnel`
- `personnel_breakdown`
- `barricading_breakdown`
- `diversion_routes`
- `estimated_cost_inr`
- `recommended_response_minutes`

The solution output is:

```text
outputs/recommendations.csv
```

The executive summary is:

```text
outputs/executive_report.json
```

It includes total events, priority distribution, total estimated cost, total personnel required, immediate actions, and critical hotspots.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the final locked pipeline:

```bash
python src/pipeline_v2.py
```

Expected terminal output:

```text
Pipeline completed successfully
Best model: LightGBM
```

Regenerate final feature importance:

```bash
python src/generate_final_outputs.py
```

Regenerate model comparison and confusion matrix:

```bash
python src/generate_evaluation_plots.py
```

## Outputs

Important final files:

```text
models/best_model.pkl
models/scaler.pkl
models/label_encoder.pkl
models/feature_names.txt
outputs/model_metrics.csv
outputs/recommendations.csv
outputs/executive_report.json
outputs/executive_report.csv
outputs/leakage_audit.csv
outputs/reports/feature_importance_final.csv
outputs/figures/feature_importance_final.png
outputs/figures/model_comparison_final.png
outputs/figures/confusion_matrix_final.png
```

## Future Scope

- Add time-based validation for production-style evaluation.
- Add automated unit tests for leakage checks and recommendation validation.
- Calibrate LightGBM probabilities for better operational thresholds.
- Build a Streamlit dashboard for control-room usage.
- Add geospatial hotspot visualizations for priority deployment zones.
