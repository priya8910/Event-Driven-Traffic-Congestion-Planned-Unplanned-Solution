"""
Leakage-safe model training for traffic event priority prediction.

The module removes target, future, duration, identifier, encoded leakage, and
global frequency features before splitting. Duplicates are removed before the
train/test split, validation uses stratified holdout plus cross-validation, and
artifacts are written in a submission-friendly structure.
"""

import os
import warnings

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None


LEAKAGE_FEATURES = [
    "priority",
    "priority_encoded",
    "impact_score",
    "impact_category",
    "end_datetime",
    "closed_datetime",
    "resolved_datetime",
    "modified_datetime",
    "resolved_by_id",
    "resolved_by_id_encoded",
    "closed_by_id",
    "closed_by_id_encoded",
    "resolved_at_address",
    "resolved_at_latitude",
    "resolved_at_longitude",
    "status",
    "status_encoded",
    "comment",
    "comment_encoded",
    "duration_minutes",
    "duration_hours",
    "resolution_minutes",
    "resolution_hours",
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
    "client_id",
    "client_id_encoded",
    "last_modified_by_id",
    "last_modified_by_id_encoded",
    "kgid",
    "kgid_encoded",
    "gba_identifier",
    "gba_identifier_encoded",
    "junction_frequency",
    "zone_frequency",
    "event_cause_frequency",
    "police_station_frequency",
    "location_frequency",
    "location_cluster",
    "high_risk_zone",
    "high_risk_junction",
    "zone_rush_hour",
    "zone_weekend",
    "requires_road_closure_encoded",
]

LEAKAGE_TERMS = [
    "priority",
    "impact",
    "closed",
    "resolved",
    "modified",
    "duration",
    "resolution",
    "status",
    "comment",
    "identifier",
    "kgid",
]


def load_model_data(filepath="data/processed/model_data.csv"):
    df = pd.read_csv(filepath, encoding="UTF-8")
    print(f"Loaded model data: {df.shape[0]} rows, {df.shape[1]} cols")
    return df


def identify_leakage_columns(df, target_col="priority"):
    leakage_cols = list(LEAKAGE_FEATURES)

    for col in df.columns:
        col_lower = col.lower()

        if col == target_col:
            leakage_cols.append(col)

        if any(term in col_lower for term in LEAKAGE_TERMS):
            leakage_cols.append(col)

        if (
            col_lower == "id"
            or col_lower == "id_encoded"
            or col_lower.endswith("_id")
            or col_lower.endswith("_id_encoded")
        ):
            leakage_cols.append(col)

        if col_lower.endswith("_frequency"):
            leakage_cols.append(col)

    leakage_cols = list(dict.fromkeys(leakage_cols))
    return [c for c in leakage_cols if c in df.columns]


def remove_leakage_columns(df, target_col="priority"):
    leakage_cols = identify_leakage_columns(df, target_col=target_col)
    feature_leakage_cols = [c for c in leakage_cols if c != target_col]
    clean_df = df.drop(columns=feature_leakage_cols, errors="ignore").copy()
    print(f"Removed leakage columns before training: {feature_leakage_cols}")
    return clean_df, feature_leakage_cols


def _drop_constant_features(X):
    constant_cols = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    if constant_cols:
        X = X.drop(columns=constant_cols)
        print(f"Dropped constant/all-null features: {constant_cols}")
    return X, constant_cols


def _assert_no_leakage_features(feature_cols):
    bad = []
    for col in feature_cols:
        col_lower = col.lower()
        if any(term in col_lower for term in LEAKAGE_TERMS):
            bad.append(col)
        if (
            col_lower == "id"
            or col_lower == "id_encoded"
            or col_lower.endswith("_id")
            or col_lower.endswith("_id_encoded")
            or col_lower.endswith("_frequency")
        ):
            bad.append(col)

    bad = sorted(set(bad))
    if bad:
        raise ValueError(f"Leakage-risk features still present in X: {bad}")


def prepare_data(df, target_col="priority", test_size=0.2, random_state=42):
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found")

    starting_rows = len(df)
    duplicate_rows = int(df.duplicated().sum())
    df_clean = df.drop_duplicates().dropna(subset=[target_col]).copy()
    dropped_target_rows = starting_rows - duplicate_rows - len(df_clean)

    df_clean, removed_leakage_cols = remove_leakage_columns(
        df_clean,
        target_col=target_col,
    )

    exclude_cols = [target_col, "start_datetime"]
    feature_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in feature_cols if c not in exclude_cols]

    if not feature_cols:
        raise ValueError("No numeric features remain after leakage removal")

    _assert_no_leakage_features(feature_cols)

    X = df_clean[feature_cols].copy()
    X = X.fillna(X.median(numeric_only=True)).fillna(0)
    X, constant_cols = _drop_constant_features(X)
    feature_cols = X.columns.tolist()
    _assert_no_leakage_features(feature_cols)

    y = df_clean[target_col].copy()
    label_encoder = None
    if not is_numeric_dtype(y):
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    try:
        smote = SMOTE(random_state=random_state)
        X_train_resampled, y_train_resampled = smote.fit_resample(
            X_train_scaled,
            y_train,
        )
        print(f"SMOTE applied: {X_train_scaled.shape[0]} -> {X_train_resampled.shape[0]} samples")
    except Exception as exc:
        print(f"SMOTE failed ({exc}), using original training data")
        X_train_resampled, y_train_resampled = X_train_scaled, y_train

    data = {
        "X_train": X_train_resampled,
        "X_test": X_test_scaled,
        "y_train": y_train_resampled,
        "y_test": y_test,
        "feature_names": feature_cols,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "X_train_orig": X_train_scaled,
        "y_train_orig": y_train,
        "X_test_df": X_test,
        "removed_leakage_cols": removed_leakage_cols,
        "dropped_constant_cols": constant_cols,
        "duplicate_rows_removed": duplicate_rows,
        "dropped_target_rows": dropped_target_rows,
    }

    print(f"Duplicate rows removed before split: {duplicate_rows}")
    print(f"Dropped rows with NaN target: {dropped_target_rows}")
    print(f"Train: {X_train_resampled.shape[0]} samples, Test: {X_test_scaled.shape[0]} samples")
    print(f"Features entering X: {len(feature_cols)}")
    print(f"Feature columns: {feature_cols}")
    return data


def evaluate_model(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def _with_cv_metrics(model, data, metrics):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        model,
        data["X_train_orig"],
        data["y_train_orig"],
        cv=cv,
        scoring="f1_weighted",
    )
    metrics["cv_f1_weighted_mean"] = float(scores.mean())
    metrics["cv_f1_weighted_std"] = float(scores.std())
    return metrics


def _fit_and_score(name, model, data):
    print(f"\nTraining {name}...")
    model.fit(data["X_train"], data["y_train"])
    y_pred = model.predict(data["X_test"])
    metrics = evaluate_model(data["y_test"], y_pred)
    metrics = _with_cv_metrics(model, data, metrics)
    metrics["model"] = name
    for key in ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted", "cv_f1_weighted_mean"]:
        print(f"  {key}: {metrics[key]:.4f}")
    return model, metrics


def get_models(n_classes):
    models = {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            random_state=42,
            n_jobs=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=160,
            max_depth=16,
            min_samples_split=4,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    }

    if XGBClassifier is not None:
        objective = "multi:softprob" if n_classes > 2 else "binary:logistic"
        models["XGBoost"] = XGBClassifier(
            n_estimators=140,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective=objective,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
            eval_metric="mlogloss" if n_classes > 2 else "logloss",
        )

    if LGBMClassifier is not None:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=160,
            max_depth=-1,
            learning_rate=0.06,
            num_leaves=31,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

    return models


def get_feature_importance(model, feature_names, model_name, top_n=20):
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame(columns=["model", "rank", "feature", "importance"])

    importances = np.asarray(model.feature_importances_, dtype=float)
    order = np.argsort(importances)[::-1][:top_n]
    rows = []
    for rank, idx in enumerate(order, start=1):
        rows.append({
            "model": model_name,
            "rank": rank,
            "feature": feature_names[idx],
            "importance": float(importances[idx]),
        })
    return pd.DataFrame(rows)


def save_best_model(model, scaler, label_encoder, feature_names, metrics, model_dir):
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(model_dir, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
    joblib.dump(label_encoder, os.path.join(model_dir, "label_encoder.pkl"))

    with open(os.path.join(model_dir, "feature_names.txt"), "w", encoding="UTF-8") as handle:
        for feature in feature_names:
            handle.write(f"{feature}\n")

    pd.DataFrame([metrics]).to_csv(os.path.join(model_dir, "model_metrics.csv"), index=False)


def load_best_model(model_dir):
    model = joblib.load(os.path.join(model_dir, "best_model.pkl"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    label_encoder = joblib.load(os.path.join(model_dir, "label_encoder.pkl"))
    with open(os.path.join(model_dir, "feature_names.txt"), "r", encoding="UTF-8") as handle:
        feature_names = [line.strip() for line in handle if line.strip()]
    return model, scaler, label_encoder, feature_names


def run_training_pipeline(
    data_path="data/processed/model_data.csv",
    target="priority",
    model_dir="models",
    output_dir="outputs",
):
    print("=" * 60)
    print("MODEL TRAINING PIPELINE - LEAKAGE SAFE")
    print("=" * 60)

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    df = load_model_data(data_path)
    data = prepare_data(df, target_col=target)
    n_classes = len(np.unique(data["y_train_orig"]))

    results = {}
    metrics_rows = []
    importance_frames = []

    for name, model in get_models(n_classes).items():
        try:
            trained_model, metrics = _fit_and_score(name, model, data)
            results[name] = {"model": trained_model, "metrics": metrics}
            metrics_rows.append(metrics)
            importance_df = get_feature_importance(
                trained_model,
                data["feature_names"],
                name,
                top_n=20,
            )
            if not importance_df.empty:
                importance_frames.append(importance_df)
        except Exception as exc:
            print(f"Warning: {name} failed: {exc}")
            results[name] = {"model": None, "metrics": None}

    if not metrics_rows:
        raise RuntimeError("No model trained successfully")

    metrics_df = pd.DataFrame(metrics_rows).sort_values("f1_weighted", ascending=False)
    metrics_df.to_csv(os.path.join(output_dir, "model_metrics.csv"), index=False)

    feature_importance_df = (
        pd.concat(importance_frames, ignore_index=True)
        if importance_frames
        else pd.DataFrame(columns=["model", "rank", "feature", "importance"])
    )
    feature_importance_df.to_csv(os.path.join(output_dir, "feature_importance.csv"), index=False)

    best_model_name = metrics_df.iloc[0]["model"]
    best_result = results[best_model_name]
    save_best_model(
        best_result["model"],
        data["scaler"],
        data["label_encoder"],
        data["feature_names"],
        best_result["metrics"],
        model_dir=model_dir,
    )

    pd.DataFrame({
        "category": [
            "removed_leakage_columns",
            "dropped_constant_columns",
            "duplicate_rows_removed",
            "dropped_target_rows",
            "final_training_features",
        ],
        "details": [
            ", ".join(data["removed_leakage_cols"]),
            ", ".join(data["dropped_constant_cols"]),
            str(data["duplicate_rows_removed"]),
            str(data["dropped_target_rows"]),
            ", ".join(data["feature_names"]),
        ],
    }).to_csv(os.path.join(output_dir, "leakage_audit.csv"), index=False)

    print("\nModel comparison:")
    print(metrics_df.to_string(index=False))
    print(f"\nBest model: {best_model_name}")

    return results, best_model_name, data, metrics_df, feature_importance_df


if __name__ == "__main__":
    run_training_pipeline()
