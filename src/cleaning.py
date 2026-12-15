
"""
CAPSTONE_09: Zomato Order Intelligence Platform
Reusable data cleaning function.
"""

import pandas as pd


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean order data without modifying the original DataFrame.
    """

    df = df.copy()

    # 1. Clean currency-formatted order values
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype("string")
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    # 2. Convert numerical columns
    numeric_columns = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "delivery_time_min"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. Flag invalid values
    df["invalid_distance"] = (
        df["distance_km"] < 0
    ).fillna(False).astype(int)

    df["invalid_items"] = (
        df["items"] <= 0
    ).fillna(False).astype(int)

    # 4. Replace invalid values with NaN
    df.loc[df["distance_km"] < 0, "distance_km"] = float("nan")
    df.loc[df["items"] <= 0, "items"] = float("nan")

    # 5. Preserve missing-value indicators
    for col in numeric_columns:
        df[f"{col}_missing"] = df[col].isna().astype(int)

    # 6. Handle missing weather values
    df["weather"] = df["weather"].fillna("unknown")

    # 7. Convert order timestamps
    df["order_ts"] = pd.to_datetime(
        df["order_ts"], errors="coerce"
    )

    # 8. Standardize city names
    df["city"] = (
        df["city"]
        .astype("string")
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .replace({"bangalore": "bengaluru"})
        .str.title()
    )

    # 9. Return the cleaned DataFrame
    return df

