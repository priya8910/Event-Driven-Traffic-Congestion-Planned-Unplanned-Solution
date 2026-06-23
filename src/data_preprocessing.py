"""
Data Preprocessing Module

EDA and data understanding for event-driven congestion analysis.

Leakage policy:
- This module must only load and inspect raw data.
- It must not create model features.
- It must not transform or encode the target column.
- It must not derive any feature from priority.
"""

import os
import pandas as pd


TARGET_COL = "priority"

POST_EVENT_DATETIME_COLS = [
    "end_datetime",
    "modified_datetime",
    "closed_datetime",
    "resolved_datetime",
]

IDENTIFIER_COL_PATTERNS = [
    "id",
    "_id",
    "identifier",
    "kgid",
]

KNOWN_IDENTIFIER_COLS = [
    "id",
    "event_id",
    "created_by_id",
    "assigned_to_police_id",
    "citizen_accident_id",
    "kgid",
    "gba_identifier",
]

KNOWN_LEAKAGE_COLS = [
    "impact_score",
    "impact_category",
    "duration_minutes",
    "duration_hours",
    "resolution_minutes",
    "resolution_hours",
]


def load_data(file_path="data/raw/events.csv"):
    """
    Load dataset from CSV file.

    This function only loads raw data. It does not clean, encode,
    engineer, or remove columns.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")

    df = pd.read_csv(file_path, encoding="UTF-8")
    print(f"Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def data_quality_report(df):
    """
    Generate a data quality report.
    """
    print("\n" + "=" * 60)
    print("DATA QUALITY REPORT")
    print("=" * 60)

    print(f"\nDataset Shape: {df.shape}")
    print(f"Number of Rows: {df.shape[0]}")
    print(f"Number of Columns: {df.shape[1]}")

    print("\n--- Memory Usage ---")
    memory_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    print(f"Total Memory: {memory_mb:.2f} MB")

    print("\n--- Column Names ---")
    for col in df.columns:
        print(f"  - {col}")

    print("\n--- Data Types ---")
    dtype_counts = df.dtypes.value_counts()
    for dtype, count in dtype_counts.items():
        print(f"  {dtype}: {count} columns")

    return {
        "shape": df.shape,
        "memory_mb": round(memory_mb, 2),
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }


def missing_value_analysis(df):
    """
    Analyze missing values in the dataset.
    """
    print("\n" + "=" * 60)
    print("MISSING VALUE ANALYSIS")
    print("=" * 60)

    missing = pd.DataFrame({
        "Column": df.columns,
        "Missing Count": df.isnull().sum().values,
        "Missing %": round(df.isnull().mean().values * 100, 2),
        "Dtype": df.dtypes.values,
    })

    missing = missing.sort_values("Missing %", ascending=False).reset_index(drop=True)

    print(f"\nTotal missing cells: {df.isnull().sum().sum()}")
    print(f"Columns with any missing: {len(missing[missing['Missing Count'] > 0])}")
    print(f"Columns with >50% missing: {len(missing[missing['Missing %'] > 50])}")
    print(f"Columns with >90% missing: {len(missing[missing['Missing %'] > 90])}")

    return missing


def duplicate_analysis(df):
    """
    Analyze duplicate rows in the dataset.
    """
    print("\n" + "=" * 60)
    print("DUPLICATE ANALYSIS")
    print("=" * 60)

    total_duplicates = df.duplicated(keep=False).sum()
    duplicate_rows = df.duplicated(keep="first").sum()
    duplicate_pct = round(duplicate_rows / len(df) * 100, 2) if len(df) else 0

    print(f"\nTotal duplicate rows including first occurrence: {total_duplicates}")
    print(f"Duplicate rows excluding first occurrence: {duplicate_rows}")
    print(f"Duplicate percentage: {duplicate_pct}%")

    return {
        "total_duplicates": int(total_duplicates),
        "duplicate_rows": int(duplicate_rows),
        "duplicate_pct": duplicate_pct,
    }


def categorical_analysis(df, max_categories=30):
    """
    Analyze categorical columns.
    """
    print("\n" + "=" * 60)
    print("CATEGORICAL ANALYSIS")
    print("=" * 60)

    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    results = {}

    for col in cat_cols:
        value_counts = df[col].value_counts(dropna=False)
        top_values = value_counts.head(max_categories)
        top_pct = round(
            df[col].value_counts(normalize=True, dropna=False).head(max_categories) * 100,
            2,
        )

        print(f"\n--- {col} ---")
        print(f"  Unique Values: {df[col].nunique(dropna=True)}")
        print(f"  Missing: {df[col].isnull().sum()} ({round(df[col].isnull().mean() * 100, 2)}%)")
        print("  Top Values:")

        for val, count in top_values.head(10).items():
            pct = top_pct[val]
            print(f"    {str(val)[:50]:<50s} {count:>8d} ({pct:.2f}%)")

        results[col] = {
            "nunique": int(df[col].nunique(dropna=True)),
            "missing": int(df[col].isnull().sum()),
            "missing_pct": round(df[col].isnull().mean() * 100, 2),
            "top_values": top_values.head(10).to_dict(),
        }

    return results


def datetime_analysis(df, datetime_cols=None):
    """
    Analyze datetime columns.

    Post-event datetime columns are reported but should not be used
    as model features for priority prediction.
    """
    print("\n" + "=" * 60)
    print("DATETIME ANALYSIS")
    print("=" * 60)

    if datetime_cols is None:
        datetime_cols = [
            "start_datetime",
            "end_datetime",
            "modified_datetime",
            "closed_datetime",
            "resolved_datetime",
        ]

    datetime_cols = [c for c in datetime_cols if c in df.columns]

    results = {}

    for col in datetime_cols:
        print(f"\n--- {col} ---")

        try:
            series = pd.to_datetime(df[col], errors="coerce")
            valid = series.notna()

            is_post_event = col in POST_EVENT_DATETIME_COLS

            print(f"  Valid dates: {valid.sum()} / {len(series)}")
            print(f"  Invalid/Null: {series.isna().sum()} ({round(series.isna().mean() * 100, 2)}%)")
            print(f"  Min: {series.min()}")
            print(f"  Max: {series.max()}")
            print(f"  Range: {series.max() - series.min()}")

            if is_post_event:
                print("  Leakage warning: post-event timestamp. Do not use for model training.")

            results[col] = {
                "valid_count": int(valid.sum()),
                "null_count": int(series.isna().sum()),
                "null_pct": round(series.isna().mean() * 100, 2),
                "min": str(series.min()),
                "max": str(series.max()),
                "post_event_information": is_post_event,
            }

        except Exception as e:
            print(f"  Error parsing: {e}")
            results[col] = {"error": str(e)}

    return results


def leakage_column_audit(df, target_col=TARGET_COL):
    """
    Flag raw columns that may cause leakage later in the pipeline.

    This function does not remove anything. It only reports risks.
    Actual removal should happen in feature_engineering.py and model_training.py.
    """
    print("\n" + "=" * 60)
    print("LEAKAGE COLUMN AUDIT")
    print("=" * 60)

    columns = list(df.columns)

    target_columns = [c for c in columns if c == target_col]

    post_event_columns = [
        c for c in POST_EVENT_DATETIME_COLS
        if c in columns
    ]

    known_leakage_columns = [
        c for c in KNOWN_LEAKAGE_COLS
        if c in columns
    ]

    identifier_columns = []
    for col in columns:
        col_lower = col.lower()

        if col in KNOWN_IDENTIFIER_COLS:
            identifier_columns.append(col)
            continue

        if any(pattern in col_lower for pattern in IDENTIFIER_COL_PATTERNS):
            identifier_columns.append(col)

    identifier_columns = sorted(set(identifier_columns))

    print("\nTarget columns:")
    print(target_columns if target_columns else "  None found")

    print("\nPost-event columns:")
    print(post_event_columns if post_event_columns else "  None found")

    print("\nKnown leakage columns:")
    print(known_leakage_columns if known_leakage_columns else "  None found")

    print("\nIdentifier-like columns:")
    print(identifier_columns if identifier_columns else "  None found")

    print("\nAudit interpretation:")
    print("  - Target column must be used only as y, never as an input feature.")
    print("  - Post-event columns contain future information.")
    print("  - Identifier columns can allow memorization.")
    print("  - impact_score and impact_category must not be used for training.")

    return {
        "target_columns": target_columns,
        "post_event_columns": post_event_columns,
        "known_leakage_columns": known_leakage_columns,
        "identifier_columns": identifier_columns,
    }


def run_preprocessing_audit(file_path="data/raw/events.csv"):
    """
    Run all data understanding checks.

    This is an audit-only function. It does not modify the dataset.
    """
    df = load_data(file_path)

    reports = {
        "data_quality": data_quality_report(df),
        "missing_values": missing_value_analysis(df),
        "duplicates": duplicate_analysis(df),
        "categorical": categorical_analysis(df),
        "datetime": datetime_analysis(df),
        "leakage_audit": leakage_column_audit(df),
    }

    return df, reports


if __name__ == "__main__":
    df, reports = run_preprocessing_audit()