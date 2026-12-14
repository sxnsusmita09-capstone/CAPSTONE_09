import pandas as pd
from pathlib import Path

# Define project paths
ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/orders_deduplicated.csv"
OUTPUT = ROOT / "data/processed/orders_cleaned.csv"

# Load deduplicated dataset
df = pd.read_csv(INPUT)

print("DATA CLEANING REPORT")
print("=" * 50)
print("Rows before cleaning:", len(df))

# Clean currency-formatted order values
df["order_value_inr"] = (
    df["order_value_inr"]
    .astype("string")
    .str.replace("INR", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)

# Convert numerical columns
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

# Flag invalid values
df["invalid_distance"] = (
    df["distance_km"] < 0
).astype(int)

df["invalid_items"] = (
    df["items"] <= 0
).astype(int)

print("\nNegative distances:",
      df["invalid_distance"].sum())

print("Invalid item counts:",
      df["invalid_items"].sum())

# Replace invalid values with missing values
df.loc[df["distance_km"] < 0, "distance_km"] = float("nan")
df.loc[df["items"] <= 0, "items"] = float("nan")

# Preserve missing-value indicators
for col in numeric_columns:
    df[f"{col}_missing"] = df[col].isna().astype(int)

# Handle missing weather values
df["weather"] = df["weather"].fillna("unknown")

# Convert order timestamp
df["order_ts"] = pd.to_datetime(
    df["order_ts"], errors="coerce"
)

# --------------------------------------------------
# Standardize city names
# --------------------------------------------------

print("\nCity distribution before standardization:")
print(df["city"].value_counts(dropna=False))

df["city"] = (
    df["city"]
    .astype("string")
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .replace({"bangalore": "bengaluru"})
    .str.title()
)

print("\nCity distribution after standardization:")
print(df["city"].value_counts(dropna=False))

print("Unique cities:", df["city"].nunique())

print("City name standardization completed.")


# Display remaining missing values
print("\nRemaining missing values:")
print(df.isna().sum().to_string())

# Save cleaned dataset
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nRows after cleaning:", len(df))
print("Dataset saved to:", OUTPUT)
print("\nData cleaning completed successfully.")