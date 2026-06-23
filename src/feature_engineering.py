"""
Feature Engineering Module

Extract leakage-safe features from raw event data for priority prediction.

Target:
    priority

Leakage policy:
- Do not create features from priority.
- Do not use post-event timestamps such as end_datetime, resolved_datetime,
  closed_datetime, or modified_datetime.
- Do not use global frequency features computed on the full dataset.
- Do not use identifier-like columns or encoded identifiers.
- Do not use impact_score or impact_category for model training.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


TARGET_COL = "priority"

POST_EVENT_COLS = [
    "end_datetime",
    "closed_datetime",
    "resolved_datetime",
    "modified_datetime",
    "resolved_by_id",
    "closed_by_id",
    "resolved_at_address",
    "resolved_at_latitude",
    "resolved_at_longitude",
    "status",
    "comment",
]

POST_EVENT_DERIVED_COLS = [
    "duration_minutes",
    "duration_hours",
    "resolution_minutes",
    "resolution_hours",
]

TARGET_DERIVED_COLS = [
    "impact_score",
    "impact_category",
]

IDENTIFIER_COLS = [
    "id",
    "event_id",
    "id_encoded",
    "event_id_encoded",
    "created_by_id",
    "created_by_id_encoded",
    "assigned_to_police_id",
    "assigned_to_police_id_encoded",
    "citizen_accident_id",
    "citizen_accident_id_encoded",
    "kgid",
    "kgid_encoded",
    "gba_identifier",
    "gba_identifier_encoded",
    "client_id",
    "client_id_encoded",
    "last_modified_by_id",
    "last_modified_by_id_encoded",
    "resolved_by_id",
    "resolved_by_id_encoded",
    "closed_by_id",
    "closed_by_id_encoded",
]

GLOBAL_FREQUENCY_COLS = [
    "junction_frequency",
    "zone_frequency",
    "event_cause_frequency",
    "police_station_frequency",
    "location_frequency",
]

GLOBAL_RISK_COLS = [
    "location_cluster",
    "high_risk_zone",
    "high_risk_junction",
    "zone_rush_hour",
    "zone_weekend",
]

SUSPECT_CONTEXT_COLS = [
    "requires_road_closure_encoded",
]

SAFE_CATEGORICAL_COLS = [
    "event_cause",
    "zone",
    "junction",
]

SAFE_NUMERIC_COLS = [
    "hour",
    "weekday",
    "month",
    "quarter",
    "is_weekend",
    "rush_hour",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "month_sin",
    "month_cos",
]


def extract_time_features(df):
    """
    Extract leakage-safe temporal features from start_datetime.

    start_datetime is safe if it is known when the event is created.
    """
    df = df.copy()

    if "start_datetime" not in df.columns:
        print("Warning: start_datetime not found, skipping time features")
        return df

    df["start_datetime"] = pd.to_datetime(df["start_datetime"], errors="coerce")

    df["hour"] = df["start_datetime"].dt.hour
    df["weekday"] = df["start_datetime"].dt.dayofweek
    df["month"] = df["start_datetime"].dt.month
    df["quarter"] = df["start_datetime"].dt.quarter

    df["is_weekend"] = (df["weekday"] >= 5).astype(int)

    df["rush_hour"] = (
        ((df["hour"] >= 7) & (df["hour"] <= 10)) |
        ((df["hour"] >= 17) & (df["hour"] <= 20))
    ).astype(int)

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"] / 7)
    df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"] / 7)

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    print("Time features extracted")
    return df


def create_duration_features(df):
    """
    Deprecated for model training.

    Duration and resolution features require end/resolved timestamps,
    which are not available at prediction time. This function is kept only
    for compatibility, but its output must be removed before training.
    """
    df = df.copy()

    datetime_cols = [
        "start_datetime",
        "end_datetime",
        "resolved_datetime",
        "closed_datetime",
    ]

    for col in datetime_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    if "start_datetime" in df.columns and "end_datetime" in df.columns:
        df["duration_minutes"] = (
            df["end_datetime"] - df["start_datetime"]
        ).dt.total_seconds() / 60
        df["duration_hours"] = df["duration_minutes"] / 60

    if "start_datetime" in df.columns and "resolved_datetime" in df.columns:
        df["resolution_minutes"] = (
            df["resolved_datetime"] - df["start_datetime"]
        ).dt.total_seconds() / 60
        df["resolution_hours"] = df["resolution_minutes"] / 60

    for col in POST_EVENT_DERIVED_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    print("Warning: duration features are post-event leakage and must be removed")
    return df


def create_geospatial_features(df):
    """
    Deprecated for leakage-safe training.

    location_frequency and location_cluster are computed using the full dataset.
    That can leak test-set distribution information if run before splitting.
    """
    df = df.copy()

    if "zone" in df.columns and "junction" in df.columns:
        df["zone_junction"] = (
            df["zone"].astype(str) + "_" + df["junction"].astype(str)
        )

        zone_junc_freq = df["zone_junction"].value_counts()
        df["location_frequency"] = df["zone_junction"].map(zone_junc_freq)

        le = LabelEncoder()
        location_encoded = le.fit_transform(df["zone_junction"].fillna("Unknown"))

        unique_count = len(np.unique(location_encoded))
        if unique_count > 1:
            df["location_cluster"] = location_encoded % min(10, unique_count)
        else:
            df["location_cluster"] = 0

        df = df.drop(columns=["zone_junction"], errors="ignore")

        print("Warning: geospatial frequency/cluster features may leak distribution information")
    else:
        print("Warning: zone/junction not found, skipping geospatial features")

    return df


def create_frequency_features(df):
    """
    Deprecated for leakage-safe training.

    Frequency features computed on the full dataframe leak information from
    validation/test rows into training.
    """
    df = df.copy()

    freq_cols = {
        "junction": "junction_frequency",
        "zone": "zone_frequency",
        "event_cause": "event_cause_frequency",
        "police_station": "police_station_frequency",
    }

    for col, new_col in freq_cols.items():
        if col in df.columns:
            freq_map = df[col].value_counts()
            df[new_col] = df[col].map(freq_map).fillna(0)
            print(f"Warning: created global frequency feature: {new_col}")

    return df


def create_risk_features(df):
    """
    Deprecated for leakage-safe training.

    high_risk_zone and high_risk_junction are computed from the full dataset.
    They may leak test-set distribution information if created before splitting.
    """
    df = df.copy()

    if "zone" in df.columns:
        top_zones = df["zone"].value_counts().head(5).index
        df["high_risk_zone"] = df["zone"].isin(top_zones).astype(int)

    if "junction" in df.columns:
        top_junctions = df["junction"].value_counts().head(10).index
        df["high_risk_junction"] = df["junction"].isin(top_junctions).astype(int)

    if "requires_road_closure" in df.columns:
        df["requires_road_closure"] = df["requires_road_closure"].fillna(0).astype(int)

    if "high_risk_zone" in df.columns and "rush_hour" in df.columns:
        df["zone_rush_hour"] = df["high_risk_zone"] * df["rush_hour"]

    if "high_risk_zone" in df.columns and "is_weekend" in df.columns:
        df["zone_weekend"] = df["high_risk_zone"] * df["is_weekend"]

    print("Warning: risk features may leak global dataset information")
    return df


def encode_categorical_features(df, method="label", allowed_cols=None):
    """
    Encode only leakage-safe categorical columns.

    This avoids encoding IDs, priority, impact fields, post-event fields,
    and operational/admin columns that may allow memorization.
    """
    df = df.copy()

    if allowed_cols is None:
        allowed_cols = SAFE_CATEGORICAL_COLS

    object_cols = df.select_dtypes(include=["object"]).columns.tolist()
    object_cols = [c for c in object_cols if c in allowed_cols]

    le_dict = {}

    if method == "label":
        for col in object_cols:
            le = LabelEncoder()
            df[col + "_encoded"] = le.fit_transform(df[col].fillna("Unknown").astype(str))
            le_dict[col] = le
            print(f"Label encoded: {col} -> {col}_encoded")

        df.attrs["label_encoders"] = le_dict

    elif method == "onehot":
        for col in object_cols:
            dummies = pd.get_dummies(
                df[col].fillna("Unknown"),
                prefix=col,
                drop_first=True,
            )
            df = pd.concat([df, dummies], axis=1)
            print(f"One-hot encoded: {col}")

    else:
        raise ValueError("method must be either 'label' or 'onehot'")

    print(f"Categorical encoding completed using method: {method}")
    return df


def remove_leakage_features(df, target_col=TARGET_COL):
    """
    Remove known leakage columns from the dataframe.

    Keeps the target column because model_training.py needs it as y.
    """
    df = df.copy()

    leakage_cols = []

    leakage_cols.extend(TARGET_DERIVED_COLS)
    leakage_cols.extend(POST_EVENT_COLS)
    leakage_cols.extend(POST_EVENT_DERIVED_COLS)
    leakage_cols.extend(IDENTIFIER_COLS)
    leakage_cols.extend(GLOBAL_FREQUENCY_COLS)
    leakage_cols.extend(GLOBAL_RISK_COLS)
    leakage_cols.extend(SUSPECT_CONTEXT_COLS)

    for col in df.columns:
        col_lower = col.lower()

        if col == target_col:
            continue

        if any(term in col_lower for term in [
            "impact",
            "closed",
            "resolved",
            "modified",
            "duration",
            "resolution",
            "status",
            "comment",
        ]):
            leakage_cols.append(col)

        if (
            col_lower.endswith("_id")
            or col_lower.endswith("_id_encoded")
            or "identifier" in col_lower
            or col_lower == "id"
            or col_lower == "id_encoded"
            or "kgid" in col_lower
        ):
            leakage_cols.append(col)

    leakage_cols = list(dict.fromkeys(leakage_cols))
    existing_leakage_cols = [c for c in leakage_cols if c in df.columns]

    df = df.drop(columns=existing_leakage_cols, errors="ignore")

    print(f"Removed leakage features: {existing_leakage_cols}")
    return df


def run_feature_pipeline(df, target_col=TARGET_COL):
    """
    Run leakage-safe feature engineering pipeline.

    This intentionally skips:
    - duration features
    - resolution features
    - global frequency features
    - global high-risk features
    - location cluster features
    - impact score/category features
    """
    print("=" * 60)
    print("FEATURE ENGINEERING PIPELINE - LEAKAGE SAFE")
    print("=" * 60)

    print("\n[1/3] Extracting start-time features...")
    df = extract_time_features(df)

    print("\n[2/3] Encoding safe categorical features...")
    df = encode_categorical_features(
        df,
        method="label",
        allowed_cols=SAFE_CATEGORICAL_COLS,
    )

    print("\n[3/3] Removing leakage features...")
    df = remove_leakage_features(df, target_col=target_col)

    print(f"\nFinal feature set shape: {df.shape}")
    return df


def get_numeric_features(df, target_col=TARGET_COL):
    """
    Get numeric feature columns after leakage removal.
    """
    df = remove_leakage_features(df, target_col=target_col)

    exclude_cols = [
        target_col,
        "start_datetime",
    ]

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in exclude_cols]

    return feature_cols


def leakage_feature_report(df, target_col=TARGET_COL):
    """
    Report which leakage-risk columns are present.
    """
    risk_groups = {
        "target_derived": TARGET_DERIVED_COLS,
        "post_event": POST_EVENT_COLS,
        "post_event_derived": POST_EVENT_DERIVED_COLS,
        "identifiers": IDENTIFIER_COLS,
        "global_frequency": GLOBAL_FREQUENCY_COLS,
        "global_risk": GLOBAL_RISK_COLS,
        "suspect_context": SUSPECT_CONTEXT_COLS,
    }

    report = {}

    print("\n" + "=" * 60)
    print("LEAKAGE FEATURE REPORT")
    print("=" * 60)

    for group_name, cols in risk_groups.items():
        present = [c for c in cols if c in df.columns]
        report[group_name] = present
        print(f"{group_name}: {present}")

    numeric_features = get_numeric_features(df, target_col=target_col)
    report["numeric_features_after_removal"] = numeric_features

    print(f"\nNumeric features after removal: {numeric_features}")
    return report


if __name__ == "__main__":
    df = pd.read_csv("../data/raw/events.csv", encoding="UTF-8")
    df = run_feature_pipeline(df)

    os.makedirs("../data/processed", exist_ok=True)
    df.to_csv("../data/processed/model_data.csv", index=False)

    print("\nFinal dataset saved to: ../data/processed/model_data.csv")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
