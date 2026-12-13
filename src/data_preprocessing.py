import pandas as pd
from pathlib import Path

# Define project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Load original orders dataset
df = pd.read_csv(DATA_DIR / "orders.csv")

print("DATA PREPROCESSING")
print("=" * 50)

print("Original dataset shape:", df.shape)

# Remove exact duplicate rows
duplicate_count = df.duplicated().sum()
df = df.drop_duplicates().copy()

print("Duplicates removed:", duplicate_count)
print("Dataset shape after deduplication:", df.shape)

# Check unique order identifiers
print("Unique order IDs:", df["order_id"].nunique())

# Convert order timestamps using explicit formats
timestamps = df["order_ts"].astype("string").str.strip()

iso_dates = pd.to_datetime(
    timestamps,
    format="%Y-%m-%d %H:%M",
    errors="coerce"
)

indian_dates = pd.to_datetime(
    timestamps,
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

df["order_ts"] = iso_dates.fillna(indian_dates)

print("Invalid timestamps:", df["order_ts"].isna().sum())

assert df["order_ts"].notna().all(), "Timestamp conversion failed"


# Check missing values
print("\nMissing values after deduplication:")
print(df.isna().sum().to_string())

# Inspect numerical columns
numeric_columns = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "delivery_time_min"
]

print("\nNumerical data summary:")
print(df[numeric_columns].describe().to_string())

# Check weather categories
print("\nWeather categories:")
print(df["weather"].value_counts(dropna=False))

# Save intermediate dataset
output_path = PROCESSED_DIR / "orders_deduplicated.csv"

df.to_csv(output_path, index=False)

print("\nDataset saved to:", output_path)
print("Initial preprocessing completed successfully.")



