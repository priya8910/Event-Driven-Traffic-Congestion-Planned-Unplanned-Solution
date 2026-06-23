"""
End-to-end GRIDLOCK2 pipeline.

Runs leakage-safe feature engineering, model training, predicted-priority based
recommendations, and artifact/report generation from start to finish.
"""

import json
import os
import sys

import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data_preprocessing import load_data
from feature_engineering import run_feature_pipeline
from impact_score import add_impact_scores
from model_training import run_training_pipeline
from recommendation_engine import batch_recommend, generate_summary_report


RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "events.csv")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")


def _predict_for_recommendations(df_features, trained_model, training_data):
    feature_names = training_data["feature_names"]
    scaler = training_data["scaler"]
    label_encoder = training_data["label_encoder"]

    X_recommend = df_features[feature_names].copy()
    X_recommend = X_recommend.fillna(X_recommend.median(numeric_only=True)).fillna(0)
    X_recommend_scaled = scaler.transform(X_recommend)
    predictions = trained_model.predict(X_recommend_scaled)

    if label_encoder is not None:
        predictions = label_encoder.inverse_transform(predictions)

    return predictions


def _flatten_recommendations(recommendations):
    rows = []
    for item in recommendations:
        resource_plan = item.get("resource_plan", {})
        personnel = resource_plan.get("personnel", {})
        barricading = resource_plan.get("barricading", {})
        diversion = resource_plan.get("diversion", {})
        impact = item.get("impact_assessment", {})
        response = item.get("response_timeframe", {})

        rows.append({
            "event_id": item.get("event_id"),
            "event_cause": item.get("event_cause"),
            "zone": item.get("zone"),
            "junction": item.get("junction"),
            "predicted_priority": item.get("predicted_priority"),
            "deployment_urgency": impact.get("deployment_urgency"),
            "severity": impact.get("severity"),
            "total_personnel": personnel.get("total_personnel"),
            "personnel_breakdown": json.dumps(personnel.get("breakdown", {})),
            "barricading_breakdown": json.dumps(barricading.get("breakdown", {})),
            "diversion_routes": diversion.get("routes_needed"),
            "diversion_signs": diversion.get("signs_needed"),
            "estimated_delay_minutes": diversion.get("max_delay_minutes"),
            "affected_intersections": diversion.get("affected_intersections"),
            "estimated_cost_inr": resource_plan.get("estimated_cost"),
            "recommended_response_minutes": response.get("recommended_response_minutes"),
        })
    return pd.DataFrame(rows)


def _save_executive_report(report):
    report_row = {
        "total_events": report.get("total_events", 0),
        "priority_distribution": json.dumps(report.get("priority_distribution", {})),
        "total_estimated_cost_inr": report.get("total_estimated_cost_inr", 0),
        "total_personnel_required": report.get("total_personnel_required", 0),
        "immediate_actions": report.get("immediate_actions", 0),
        "critical_hotspots_count": len(report.get("critical_hotspots", [])),
    }
    pd.DataFrame([report_row]).to_csv(
        os.path.join(OUTPUT_DIR, "executive_report.csv"),
        index=False,
    )


def _to_json_safe(value):
    if isinstance(value, dict):
        return {key: _to_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_json_safe(item) for item in value]
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return value


def run_complete_pipeline():
    print("=" * 60)
    print("GRIDLOCK2: TRAFFIC EVENT IMPACT ASSESSMENT")
    print("=" * 60)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n[1/5] Loading raw data")
    df = load_data(RAW_DATA_PATH)

    print("\n[2/5] Leakage-safe feature engineering")
    df_features = run_feature_pipeline(df)
    model_data_path = os.path.join(PROCESSED_DIR, "model_data.csv")
    df_features.to_csv(model_data_path, index=False)

    print("\n[3/5] Training and validating models")
    results, best_model_name, training_data, metrics_df, feature_importance_df = run_training_pipeline(
        model_data_path,
        target="priority",
        model_dir=MODEL_DIR,
        output_dir=OUTPUT_DIR,
    )
    best_model = results[best_model_name]["model"]

    print("\n[4/5] Generating recommendations from predicted priority")
    predicted_priority = _predict_for_recommendations(df_features, best_model, training_data)

    df_recommendation_context = df.copy()
    for col in ["hour", "weekday", "month", "quarter", "is_weekend", "rush_hour"]:
        if col in df_features.columns:
            df_recommendation_context[col] = df_features[col]

    recommendations = batch_recommend(df_recommendation_context, predicted_priority)
    recommendations_df = _flatten_recommendations(recommendations)
    recommendations_df.to_csv(os.path.join(OUTPUT_DIR, "recommendations.csv"), index=False)

    print("\n[5/5] Generating executive and reporting outputs")
    report = generate_summary_report(recommendations)
    _save_executive_report(report)

    df_report = add_impact_scores(df_features)
    df_report["predicted_priority"] = predicted_priority
    df_report.to_csv(
        os.path.join(OUTPUT_DIR, "final_engineered_dataset_with_reporting_scores.csv"),
        index=False,
    )

    with open(os.path.join(OUTPUT_DIR, "executive_report.json"), "w", encoding="UTF-8") as handle:
        json.dump(_to_json_safe(report), handle, indent=2, allow_nan=False)

    print("\nPipeline completed successfully")
    print(f"Best model: {best_model_name}")
    print(f"Metrics saved: {os.path.join(OUTPUT_DIR, 'model_metrics.csv')}")
    print(f"Feature importance saved: {os.path.join(OUTPUT_DIR, 'feature_importance.csv')}")
    print(f"Recommendations saved: {os.path.join(OUTPUT_DIR, 'recommendations.csv')}")

    return {
        "best_model": best_model_name,
        "metrics": metrics_df,
        "feature_importance": feature_importance_df,
        "recommendations": recommendations_df,
        "executive_report": report,
        "training_data": training_data,
    }


if __name__ == "__main__":
    run_complete_pipeline()
