"""
Recommendation Engine

Generates manpower, barricading, and diversion plans based on predicted priority.

Leakage policy:
- This module must consume model predictions, not true priority labels.
- Do not pass df["priority"], df["impact_category"], or df["impact_score"]
  into batch_recommend during model evaluation or pipeline reporting.
- impact_category is label-derived in the original project and must not be used
  as a stand-in for prediction.
"""

import copy
import pandas as pd
import numpy as np


LEAKAGE_PREDICTION_SOURCE_NAMES = {
    "priority",
    "impact_category",
    "impact_score",
}


RESOURCE_TEMPLATES = {
    "Critical": {
        "manpower": {
            "traffic_police": 8,
            "traffic_wardens": 12,
            "emergency_responders": 4,
            "coordination_officer": 2,
        },
        "barricading": {
            "concrete_barriers": 30,
            "plastic_cones": 50,
            "tapes": 2000,
            "signage_boards": 15,
            "temporary_traffic_lights": 4,
        },
        "diversion": {
            "diversion_routes": 4,
            "diversion_signs": 20,
            "alternate_route_distance_km": 5.0,
            "estimated_delay_minutes": 30,
            "affected_intersections": 6,
        },
        "communication": {
            "public_notifications": True,
            "sms_alerts": True,
            "social_media_updates": True,
            "media_coverage": True,
        },
    },
    "High": {
        "manpower": {
            "traffic_police": 5,
            "traffic_wardens": 8,
            "emergency_responders": 2,
            "coordination_officer": 1,
        },
        "barricading": {
            "concrete_barriers": 15,
            "plastic_cones": 30,
            "tapes": 1000,
            "signage_boards": 8,
            "temporary_traffic_lights": 2,
        },
        "diversion": {
            "diversion_routes": 3,
            "diversion_signs": 12,
            "alternate_route_distance_km": 3.0,
            "estimated_delay_minutes": 20,
            "affected_intersections": 4,
        },
        "communication": {
            "public_notifications": True,
            "sms_alerts": True,
            "social_media_updates": True,
            "media_coverage": False,
        },
    },
    "Medium": {
        "manpower": {
            "traffic_police": 3,
            "traffic_wardens": 5,
            "emergency_responders": 1,
            "coordination_officer": 1,
        },
        "barricading": {
            "concrete_barriers": 8,
            "plastic_cones": 20,
            "tapes": 500,
            "signage_boards": 5,
            "temporary_traffic_lights": 1,
        },
        "diversion": {
            "diversion_routes": 2,
            "diversion_signs": 8,
            "alternate_route_distance_km": 2.0,
            "estimated_delay_minutes": 15,
            "affected_intersections": 2,
        },
        "communication": {
            "public_notifications": True,
            "sms_alerts": False,
            "social_media_updates": True,
            "media_coverage": False,
        },
    },
    "Low": {
        "manpower": {
            "traffic_police": 1,
            "traffic_wardens": 3,
            "emergency_responders": 0,
            "coordination_officer": 0,
        },
        "barricading": {
            "concrete_barriers": 4,
            "plastic_cones": 10,
            "tapes": 200,
            "signage_boards": 3,
            "temporary_traffic_lights": 0,
        },
        "diversion": {
            "diversion_routes": 1,
            "diversion_signs": 4,
            "alternate_route_distance_km": 1.0,
            "estimated_delay_minutes": 10,
            "affected_intersections": 1,
        },
        "communication": {
            "public_notifications": False,
            "sms_alerts": False,
            "social_media_updates": True,
            "media_coverage": False,
        },
    },
}


def get_priority_level(priority_value):
    """
    Map predicted priority value to a standard resource level.

    Accepts string labels or numeric encoded labels.
    """
    priority_mapping = {
        3: "Critical",
        2: "High",
        1: "Medium",
        0: "Low",
        "Critical": "Critical",
        "High": "High",
        "Medium": "Medium",
        "Low": "Low",
    }

    if isinstance(priority_value, (int, np.integer)):
        return priority_mapping.get(int(priority_value), "Medium")

    if isinstance(priority_value, (float, np.floating)) and not pd.isna(priority_value):
        if float(priority_value).is_integer():
            return priority_mapping.get(int(priority_value), "Medium")

    priority_text = str(priority_value)

    if priority_text in priority_mapping:
        return priority_mapping[priority_text]

    if priority_text in RESOURCE_TEMPLATES:
        return priority_text

    return "Medium"


def _is_truthy(value):
    """
    Normalize common true-like values.
    """
    return value in [True, 1, "1", "True", "true", "Yes", "yes", "Y", "y"]


def _event_info_to_dict(event_info):
    """
    Convert event info to a plain dictionary.
    """
    if event_info is None:
        return {}

    if hasattr(event_info, "to_dict"):
        return event_info.to_dict()

    if isinstance(event_info, dict):
        return event_info

    return {}


def _clean_display_value(value, default="Unknown"):
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except TypeError:
        pass
    return value


def get_resource_recommendation(priority_level, event_info=None):
    """
    Get resource recommendations based on predicted priority level.

    priority_level should be a model prediction, not the true priority label.
    """
    level = get_priority_level(priority_level)
    template = RESOURCE_TEMPLATES.get(level, RESOURCE_TEMPLATES["Medium"])

    recommendation = copy.deepcopy(template)
    recommendation["priority_level"] = level

    event_info = _event_info_to_dict(event_info)

    if event_info:
        recommendation = _adjust_recommendation(recommendation, event_info)

    return recommendation


def _adjust_recommendation(recommendation, event_info):
    """
    Adjust resource allocation based on event context known at prediction time.
    """
    if _is_truthy(event_info.get("rush_hour", False)):
        for category in ["manpower", "barricading"]:
            for key in recommendation[category]:
                if isinstance(recommendation[category][key], (int, float)):
                    recommendation[category][key] = int(
                        recommendation[category][key] * 1.3
                    )

    if _is_truthy(event_info.get("is_weekend", False)):
        for key in recommendation["manpower"]:
            if isinstance(recommendation["manpower"][key], (int, float)):
                recommendation["manpower"][key] = int(
                    recommendation["manpower"][key] * 0.85
                )

    if _is_truthy(event_info.get("is_night", False)):
        recommendation["manpower"]["traffic_police"] = max(
            1,
            int(recommendation["manpower"]["traffic_police"] * 0.6),
        )
        recommendation["barricading"]["signage_boards"] += 5
        recommendation["barricading"]["tapes"] += 200

    # Use this only if high_risk_zone was created from training-only historical data.
    if _is_truthy(event_info.get("high_risk_zone", False)):
        for category in ["manpower", "barricading"]:
            for key in recommendation[category]:
                if isinstance(recommendation[category][key], (int, float)):
                    recommendation[category][key] = int(
                        recommendation[category][key] * 1.25
                    )

    # Use this only if requires_road_closure is known before prediction.
    if _is_truthy(event_info.get("requires_road_closure", False)):
        recommendation["diversion"]["diversion_routes"] += 2
        recommendation["diversion"]["diversion_signs"] += 10
        recommendation["diversion"]["affected_intersections"] += 3

    return recommendation


def generate_deployment_plan(recommendation, event_info=None):
    """
    Generate a structured deployment plan from recommendations.
    """
    event_info = _event_info_to_dict(event_info)

    priority = recommendation["priority_level"]
    manpower = recommendation["manpower"]
    barricading = recommendation["barricading"]
    diversion = recommendation["diversion"]

    total_personnel = sum(manpower.values())

    total_cost_estimate = (
        total_personnel * 500
        + barricading["concrete_barriers"] * 1500
        + barricading["plastic_cones"] * 200
        + barricading["tapes"] * 15
        + barricading["signage_boards"] * 500
        + barricading["temporary_traffic_lights"] * 5000
    )

    deployment_plan = {
        "priority_level": priority,
        "severity_score": {
            "Critical": 5,
            "High": 4,
            "Medium": 3,
            "Low": 2,
        }.get(priority, 3),
        "personnel_summary": {
            "total_personnel": total_personnel,
            "breakdown": manpower,
        },
        "barricading_summary": {
            "total_items": sum(
                value for value in barricading.values()
                if isinstance(value, (int, float))
            ),
            "breakdown": barricading,
        },
        "traffic_diversion_summary": {
            "routes_needed": diversion["diversion_routes"],
            "signs_needed": diversion["diversion_signs"],
            "max_delay_minutes": diversion["estimated_delay_minutes"],
            "affected_intersections": diversion["affected_intersections"],
        },
        "estimated_cost_inr": total_cost_estimate,
        "deployment_urgency": (
            "IMMEDIATE" if priority in ["Critical", "High"] else "SCHEDULED"
        ),
    }

    if event_info:
        deployment_plan["response_timeframe"] = _get_response_timeframe(
            priority,
            event_info,
        )

    return deployment_plan


def _get_response_timeframe(priority, event_info):
    """
    Calculate recommended response timeframe.
    """
    base_minutes = {
        "Critical": 5,
        "High": 15,
        "Medium": 30,
        "Low": 60,
    }.get(priority, 30)

    if _is_truthy(event_info.get("rush_hour", False)):
        base_minutes = int(base_minutes * 0.7)

    return {
        "recommended_response_minutes": base_minutes,
        "status": "ON_TIME" if base_minutes <= 15 else "PLANNED",
    }


def generate_event_impact_summary(event_row, prediction, recommendation):
    """
    Generate a comprehensive summary for an event.
    """
    event_info = _event_info_to_dict(event_row)

    deployment = generate_deployment_plan(recommendation, event_info)

    summary = {
        "event_id": _clean_display_value(event_info.get("event_id"), "N/A"),
        "event_cause": _clean_display_value(event_info.get("event_cause")),
        "zone": _clean_display_value(event_info.get("zone")),
        "junction": _clean_display_value(event_info.get("junction")),
        "predicted_priority": get_priority_level(prediction),
        "start_datetime": str(event_info.get("start_datetime", "")),
        "rush_hour": event_info.get("rush_hour", False),
        "weekend": event_info.get("is_weekend", False),
        "impact_assessment": {
            "severity": deployment["severity_score"],
            "priority_level": deployment["priority_level"],
            "deployment_urgency": deployment["deployment_urgency"],
        },
        "resource_plan": {
            "personnel": deployment["personnel_summary"],
            "barricading": deployment["barricading_summary"],
            "diversion": deployment["traffic_diversion_summary"],
            "estimated_cost": deployment["estimated_cost_inr"],
        },
        "response_timeframe": deployment.get("response_timeframe", {}),
    }

    return summary


def _validate_prediction_source(priority_predictions):
    """
    Guard against accidentally passing label-derived columns.

    This catches calls like:
        batch_recommend(df, df["impact_category"])
        batch_recommend(df, df["priority"])
    """
    if isinstance(priority_predictions, pd.Series):
        source_name = priority_predictions.name

        if source_name in LEAKAGE_PREDICTION_SOURCE_NAMES:
            raise ValueError(
                f"Leakage risk: priority_predictions came from '{source_name}'. "
                "Pass actual model predictions instead."
            )


def batch_recommend(events_df, priority_predictions):
    """
    Generate recommendations for multiple events.

    priority_predictions must be model predictions, not true labels or
    impact_category.
    """
    _validate_prediction_source(priority_predictions)

    if isinstance(priority_predictions, pd.Series):
        priority_predictions = priority_predictions.reset_index(drop=True).tolist()
    elif isinstance(priority_predictions, np.ndarray):
        priority_predictions = priority_predictions.tolist()
    else:
        priority_predictions = list(priority_predictions)

    recommendations = []

    events_df = events_df.reset_index(drop=True)

    for idx, row in events_df.iterrows():
        priority = (
            priority_predictions[idx]
            if idx < len(priority_predictions)
            else "Medium"
        )

        recommendation = get_resource_recommendation(priority, row)
        summary = generate_event_impact_summary(row, priority, recommendation)
        recommendations.append(summary)

    return recommendations


def generate_summary_report(recommendations):
    """
    Generate a summary report from all event recommendations.
    """
    if not recommendations:
        return "No recommendations to summarize."

    total_cost = sum(
        rec["resource_plan"]["estimated_cost"]
        for rec in recommendations
    )

    total_personnel = sum(
        rec["resource_plan"]["personnel"]["total_personnel"]
        for rec in recommendations
    )

    priority_counts = {}

    for rec in recommendations:
        level = rec["impact_assessment"]["priority_level"]
        priority_counts[level] = priority_counts.get(level, 0) + 1

    return {
        "total_events": len(recommendations),
        "priority_distribution": priority_counts,
        "total_estimated_cost_inr": total_cost,
        "total_personnel_required": total_personnel,
        "immediate_actions": sum(
            1 for rec in recommendations
            if rec["impact_assessment"]["deployment_urgency"] == "IMMEDIATE"
        ),
        "critical_hotspots": [
            rec for rec in recommendations
            if rec["impact_assessment"]["priority_level"] in ["Critical", "High"]
        ],
    }


def display_recommendation(recommendation):
    """
    Pretty print a single recommendation.
    """
    print("=" * 60)
    print("EVENT IMPACT & RESOURCE RECOMMENDATION")
    print("=" * 60)

    print(
        f"\nEvent: {recommendation['event_cause']} "
        f"@ {recommendation['zone']}/{recommendation['junction']}"
    )
    print(
        f"Priority: {recommendation['predicted_priority']} | "
        f"Severity: {recommendation['impact_assessment']['severity']}/5"
    )
    print(f"Urgency: {recommendation['impact_assessment']['deployment_urgency']}")

    print("\nManpower Required:")
    for role, count in recommendation["resource_plan"]["personnel"]["breakdown"].items():
        print(f"  - {role.replace('_', ' ').title()}: {count}")

    print("\nBarricading Required:")
    for item, qty in recommendation["resource_plan"]["barricading"]["breakdown"].items():
        unit = "meters" if item == "tapes" else "units"
        print(f"  - {item.replace('_', ' ').title()}: {qty} {unit}")

    print("\nDiversion Plan:")
    diversion = recommendation["resource_plan"]["diversion"]
    print(f"  - Routes: {diversion['routes_needed']}")
    print(f"  - Signs: {diversion['signs_needed']}")
    print(f"  - Estimated Delay: {diversion['max_delay_minutes']} min")
    print(f"  - Affected Intersections: {diversion['affected_intersections']}")

    print(f"\nEstimated Cost: INR {recommendation['resource_plan']['estimated_cost']:,}")

    if recommendation.get("response_timeframe"):
        response_time = recommendation["response_timeframe"]
        print(
            "Response Time: Within "
            f"{response_time['recommended_response_minutes']} minutes"
        )

    print("=" * 60)


if __name__ == "__main__":
    print("Recommendation Engine Demo\n")

    sample_events = [
        {
            "event_id": "EVT001",
            "event_cause": "Political Rally",
            "zone": "Zone_A",
            "junction": "Junction_5",
            "rush_hour": True,
            "is_weekend": False,
            "is_night": False,
            "high_risk_zone": True,
            "requires_road_closure": True,
        },
        {
            "event_id": "EVT002",
            "event_cause": "Construction Work",
            "zone": "Zone_B",
            "junction": "Junction_12",
            "rush_hour": False,
            "is_weekend": False,
            "is_night": False,
            "high_risk_zone": False,
            "requires_road_closure": False,
        },
    ]

    sample_predictions = ["Critical", "Medium"]

    for event, prediction in zip(sample_events, sample_predictions):
        recommendation = get_resource_recommendation(prediction, event)
        summary = generate_event_impact_summary(event, prediction, recommendation)
        display_recommendation(summary)
