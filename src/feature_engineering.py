import pandas as pd
from pathlib import Path

# Define project paths
ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/orders_cleaned.csv"
OUTPUT = ROOT / "data/processed/orders_features.csv"

# Load cleaned dataset
df = pd.read_csv(INPUT)

print("FEATURE ENGINEERING REPORT")
print("=" * 50)

# Convert timestamp
df["order_ts"] = pd.to_datetime(
    df["order_ts"], errors="coerce"
)

# Time-based features
df["order_hour"] = df["order_ts"].dt.hour
df["order_day"] = df["order_ts"].dt.day
df["day_of_week"] = df["order_ts"].dt.dayofweek
df["order_month"] = df["order_ts"].dt.month

# Weekend indicator
df["is_weekend"] = (
    df["day_of_week"].isin([5, 6])
).astype(int)

# Peak-hour indicator
df["is_peak_hour"] = (
    df["order_hour"].isin(
        [12, 13, 14, 19, 20, 21, 22]
    )
).astype(int)

# Late-night order indicator
df["is_late_night"] = (
    (df["order_hour"] >= 23) |
    (df["order_hour"] <= 4)
).astype(int)

# Average value per item
df["value_per_item"] = (
    df["order_value_inr"] /
    df["items"].where(df["items"] > 0)
)

# Distance-based feature
df["is_long_distance"] = (
    df["distance_km"] > 5
).where(df["distance_km"].notna()).astype("Int64")

# Display newly created features
features = [
    "order_hour",
    "order_day",
    "day_of_week",
    "order_month",
    "is_weekend",
    "is_peak_hour",
    "is_late_night",
    "value_per_item",
    "is_long_distance"
]

print("\nNew features created:")
print(features)

print("\nSample feature values:")
print(df[features].head().to_string())

print("\nMissing values in new features:")
print(df[features].isna().sum())

# Save feature-engineered dataset
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nTotal rows:", len(df))
print("Total columns:", len(df.columns))
print("Dataset saved to:", OUTPUT)
print("\nFeature engineering completed successfully.")
