
"""Reusable feature engineering for Part B predictive models."""

import numpy as np
import pandas as pd


# Numerical predictors
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "order_hour",
    "day_of_week",
    "is_weekend",
    "is_peak_hour",
    "value_per_item",
]


# Categorical predictors
CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
]


# Variables excluded to prevent target leakage
LEAKAGE_COLUMNS = [
    "delivery_time_min",
    "cancelled",
    "refund_issued",
    "delivery_time_min_missing",
]


def build_features(df):
    """Create prediction-time features without modifying input."""

    data = df.copy()

    required_columns = [
        "order_ts",
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
        "city",
        "weather",
        "payment_mode",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Parse cleaned timestamps
    timestamps = pd.to_datetime(
        data["order_ts"],
        errors="raise"
    )

    if timestamps.isna().any():
        raise ValueError("Missing order timestamps detected.")

    # Time-based features
    data["order_hour"] = timestamps.dt.hour
    data["day_of_week"] = timestamps.dt.day_of_week

    data["is_weekend"] = (
        data["day_of_week"] >= 5
    ).astype(int)

    # Peak hours: 19:00 to 21:59
    data["is_peak_hour"] = (
        data["order_hour"].between(19, 21)
    ).astype(int)

    # Safe division for order value per item
    valid_items = data["items"].where(data["items"] > 0)

    data["value_per_item"] = (
        data["order_value_inr"] / valid_items
    )

    # Explicit feature selection
    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    features = data[feature_columns].copy()

    # Replace infinite numerical values
    features[NUMERIC_FEATURES] = (
        features[NUMERIC_FEATURES]
        .replace([np.inf, -np.inf], np.nan)
    )

    # Validation assertions
    assert len(features) == len(df)

    assert features.index.equals(df.index)

    assert not set(LEAKAGE_COLUMNS).intersection(
        features.columns
    )

    assert features.columns.is_unique

    return features



def package_prediction_pipeline(trained_pipeline):
    """Include stateless feature engineering in the fitted model artifact."""
    from sklearn.preprocessing import FunctionTransformer

    if trained_pipeline.steps[0][0] == "feature_engineering":
        return trained_pipeline

    return type(trained_pipeline)([
        ("feature_engineering", FunctionTransformer(build_features, validate=False)),
        *trained_pipeline.steps,
    ])
