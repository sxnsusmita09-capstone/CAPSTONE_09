
"""
Data enrichment module for the Zomato Order Intelligence Platform.

Integrates engineered order data with restaurant and customer
profile features while preserving the original order records.
"""

from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

ORDERS_PATH = PROCESSED_DIR / "orders_features.csv"
RESTAURANTS_PATH = DATA_DIR / "restaurants.csv"
CUSTOMERS_PATH = DATA_DIR / "customers.csv"

OUTPUT_PATH = PROCESSED_DIR / "orders_enriched.csv"


def enrich_orders():
    """Integrate and validate restaurant and customer features."""

    orders = pd.read_csv(ORDERS_PATH)
    restaurants = pd.read_csv(RESTAURANTS_PATH)
    customers = pd.read_csv(CUSTOMERS_PATH)

    print("DATA ENRICHMENT")
    print("=" * 60)

    print("Original orders shape:", orders.shape)
    print("Restaurants shape:", restaurants.shape)
    print("Customers shape:", customers.shape)

    # Validate reference IDs
    assert restaurants["restaurant_id"].is_unique
    assert customers["customer_id"].is_unique
    assert orders["order_id"].is_unique

    assert orders["restaurant_id"].isin(
        restaurants["restaurant_id"]
    ).all()

    assert orders["customer_id"].isin(
        customers["customer_id"]
    ).all()

    # Integrate restaurant features
    enriched = orders.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one"
    )

    # Integrate customer features
    enriched = enriched.merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_customer")
    )

    # Validate city consistency
    assert enriched["city"].eq(
        enriched["city_customer"]
    ).all(), "Customer city mismatch detected."

    # Remove redundant customer city
    enriched = enriched.drop(columns=["city_customer"])

    # Identify newly added features
    new_features = [
        col for col in enriched.columns
        if col not in orders.columns
    ]

    # Final validation
    assert len(enriched) == len(orders)
    assert enriched["order_id"].is_unique
    assert enriched.columns.is_unique
    assert len(new_features) == 8
    assert enriched[new_features].isna().sum().sum() == 0
    assert orders.equals(enriched[orders.columns])

    # Save enriched dataset
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(OUTPUT_PATH, index=False)

    print("\nEnriched dataset shape:", enriched.shape)
    print("Duplicate order IDs:",
          enriched["order_id"].duplicated().sum())

    print("\nNew features:")
    for feature in new_features:
        print("-", feature)

    print("\nMissing values in new features:")
    print(enriched[new_features].isna().sum())

    print("\nAll original columns preserved: True")
    print("All enrichment validation checks passed.")
    print("\nDataset saved to:", OUTPUT_PATH)

    return enriched


if __name__ == "__main__":
    enrich_orders()
