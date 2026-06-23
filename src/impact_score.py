"""
Impact Score Engine

Calculates a 0-100 operational impact score for events.

Leakage policy:
- impact_score must never use priority.
- priority is the ML target and using it here would create target leakage.
- impact_score and impact_category should not be used as input features when
  training a model to predict priority.
"""

import os
import pandas as pd


ROAD_CLOSURE_WEIGHTS = {
    True: 20,
    False: 0,
}

EVENT_CAUSE_WEIGHTS = {
    "accident": 20,
    "congestion": 20,
    "vehicle_breakdown": 15,
    "water_logging": 15,
    "construction": 10,
    "tree_fall": 10,
}

DEFAULT_CAUSE_WEIGHT = 5

HIGH_RISK_ZONE_WEIGHT = 10
HIGH_RISK_JUNCTION_WEIGHT = 10
RUSH_HOUR_WEIGHT = 10


def _is_truthy(value):
    """
    Normalize common true-like values.
    """
    return value in [True, 1, "1", "True", "true", "Yes", "yes", "Y", "y"]


def calculate_impact_score(row):
    """
    Calculate an operational impact score for an event row.

    Parameters:
    - row: dict or pandas Series with optional keys:
        requires_road_closure, event_cause, high_risk_zone,
        high_risk_junction, rush_hour

    Returns:
    - score: int from 0 to 100
    - category: string, one of Low / Medium / High / Critical

    Important:
    This function intentionally does not read priority.
    """
    score = 0

    road_closure = row.get("requires_road_closure", False)
    if _is_truthy(road_closure):
        score += ROAD_CLOSURE_WEIGHTS[True]

    cause = str(row.get("event_cause", "")).lower().strip()
    found = False

    for key, weight in EVENT_CAUSE_WEIGHTS.items():
        if key in cause:
            score += weight
            found = True
            break

    if not found:
        score += DEFAULT_CAUSE_WEIGHT

    high_risk_zone = row.get("high_risk_zone", 0)
    if _is_truthy(high_risk_zone):
        score += HIGH_RISK_ZONE_WEIGHT

    high_risk_junction = row.get("high_risk_junction", 0)
    if _is_truthy(high_risk_junction):
        score += HIGH_RISK_JUNCTION_WEIGHT

    rush_hour = row.get("rush_hour", 0)
    if _is_truthy(rush_hour):
        score += RUSH_HOUR_WEIGHT

    score = min(int(score), 100)

    if score <= 30:
        category = "Low"
    elif score <= 60:
        category = "Medium"
    elif score <= 80:
        category = "High"
    else:
        category = "Critical"

    return score, category


def add_impact_scores(df):
    """
    Add impact_score and impact_category columns to a dataframe.

    These fields are useful for operational reporting, but they must be removed
    before model training when priority is the target.
    """
    scores = []
    categories = []

    for _, row in df.iterrows():
        score, category = calculate_impact_score(row)
        scores.append(score)
        categories.append(category)

    df = df.copy()
    df["impact_score"] = scores
    df["impact_category"] = categories

    print(
        "Impact scores added. Do not use impact_score or impact_category "
        "as training features for priority prediction."
    )

    return df


def impact_score_leakage_audit():
    """
    Return leakage status for this module.
    """
    return {
        "uses_priority": False,
        "impact_score_depends_on_priority": False,
        "impact_category_depends_on_priority": False,
        "safe_for_training_features": False,
        "reason": (
            "The score no longer uses priority, but impact_score and "
            "impact_category are still engineered severity outputs and should "
            "not be used as predictors for priority."
        ),
    }


if __name__ == "__main__":
    data_path = "../data/raw/events.csv"

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path, encoding="UTF-8")

    from feature_engineering import extract_time_features

    df = extract_time_features(df)
    df = add_impact_scores(df)

    os.makedirs("../outputs", exist_ok=True)

    cols = [
        "event_cause",
        "requires_road_closure",
        "high_risk_zone",
        "high_risk_junction",
        "rush_hour",
        "impact_score",
        "impact_category",
    ]

    available = [c for c in cols if c in df.columns]

    df[available].head(100).to_csv(
        "../outputs/impact_score_examples.csv",
        index=False,
    )

    print("Saved 100 sample rows to ../outputs/impact_score_examples.csv")

    print("\nImpact Category Distribution:")
    print(df["impact_category"].value_counts())

    print("\nSample scores:")
    print(df[available].head(10).to_string())