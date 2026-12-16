import pandas as pd
from pathlib import Path

# Define project paths
ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/orders_cleaned.csv"
OUTPUT = ROOT / "data/processed/orders_features.csv"

# Load cleaned dataset
df = pd.read_csv(INPUT)
# Validate input dataset
required_columns = [
    "order_id",
    "order_ts",
    "order_value_inr",
    "items",
    "distance_km"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

assert not missing_columns, (
    f"Missing required columns: {missing_columns}"
)

original_row_count = len(df)

assert original_row_count > 0, "Input dataset is empty"

assert df["order_id"].notna().all(), (
    "Missing order IDs detected"
)

assert df["order_id"].is_unique, (
    "Duplicate order IDs detected"
)

print("Input dataset validation passed.")


print("FEATURE ENGINEERING REPORT")
print("=" * 50)

# Convert timestamp
df["order_ts"] = pd.to_datetime(
    df["order_ts"], errors="coerce"
)# Validate timestamp conversion
assert df["order_ts"].notna().all(), (
    "Invalid or missing timestamps detected"
)

print("Timestamp validation passed.")

# Time-based features
df["order_hour"] = df["order_ts"].dt.hour
df["order_day"] = df["order_ts"].dt.day
df["day_of_week"] = df["order_ts"].dt.day_of_week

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

# Validate engineered features
assert len(df) == 12000, "Unexpected output row count"

assert df["order_id"].is_unique, (
    "Duplicate order IDs in output"
)

assert all(col in df.columns for col in features), (
    "Engineered features are missing"
)

assert df["order_hour"].between(0, 23).all(), (
    "Invalid order hour"
)

assert df["order_day"].between(1, 31).all(), (
    "Invalid order day"
)

assert df["day_of_week"].between(0, 6).all(), (
    "Invalid day of week"
)

assert df["order_month"].between(1, 12).all(), (
    "Invalid order month"
)

for col in ["is_weekend", "is_peak_hour", "is_late_night"]:
    assert df[col].isin([0, 1]).all(), (
        f"Invalid binary values in {col}"
    )

assert df["is_long_distance"].dropna().isin([0, 1]).all(), (
    "Invalid long-distance indicator"
)

print("Output feature validation passed.")

# Save feature-engineered dataset
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nTotal rows:", len(df))
print("Total columns:", len(df.columns))
print("Dataset saved to:", OUTPUT)
print("\nFeature engineering completed successfully.")
