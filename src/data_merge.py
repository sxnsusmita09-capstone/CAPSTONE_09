from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"


def merge_partition(orders, restaurants, customers, name):
    """Merge one partition with named merge indicators."""

    original_rows = len(orders)

    assert orders["order_id"].is_unique
    assert orders["restaurant_id"].notna().all()
    assert orders["customer_id"].notna().all()

    # Merge restaurant attributes
    merged = orders.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
        indicator="restaurant_merge",
    )

    print(f"\n{name} restaurant merge:")
    print(merged["restaurant_merge"].value_counts())

    assert len(merged) == original_rows
    assert merged["restaurant_merge"].eq("both").all()

    # Merge customer attributes
    merged = merged.merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one",
        indicator="customer_merge",
        suffixes=("", "_customer"),
    )

    print(f"\n{name} customer merge:")
    print(merged["customer_merge"].value_counts())

    assert len(merged) == original_rows
    assert merged["customer_merge"].eq("both").all()

    # Validate city consistency
    assert merged["city"].eq(
        merged["city_customer"]
    ).all(), "Customer city mismatch detected."

    merged = merged.drop(columns=["city_customer"])

    # Final validation
    assert merged["order_id"].is_unique
    assert merged["order_id"].tolist() == orders["order_id"].tolist()
    assert merged[orders.columns].equals(
        orders.reset_index(drop=True)
    ), "Original order data changed."

    assert merged.isna().sum().sum() == 0

    print(f"\n{name} original shape: {orders.shape}")
    print(f"{name} merged shape: {merged.shape}")
    print(f"{name} missing values: {merged.isna().sum().sum()}")
    print(f"{name} city consistency: Passed")
    print(f"{name} validation: Passed")

    return merged


def merge_datasets():
    """Merge training and testing datasets independently."""

    train = pd.read_csv(
        PROCESSED_DIR / "orders_train.csv"
    )

    test = pd.read_csv(
        PROCESSED_DIR / "orders_test.csv"
    )

    restaurants = pd.read_csv(
        DATA_DIR / "restaurants.csv"
    )

    customers = pd.read_csv(
        DATA_DIR / "customers.csv"
    )

    # Validate reference tables
    assert restaurants["restaurant_id"].is_unique
    assert customers["customer_id"].is_unique
    assert restaurants.isna().sum().sum() == 0
    assert customers.isna().sum().sum() == 0

    train_merged = merge_partition(
        train, restaurants, customers, "Training"
    )

    test_merged = merge_partition(
        test, restaurants, customers, "Testing"
    )

    # Validate partition independence
    overlap = set(train_merged["order_id"]) & set(
        test_merged["order_id"]
    )

    assert len(overlap) == 0
    assert len(train_merged) == 9600
    assert len(test_merged) == 2400
    assert len(train_merged) + len(test_merged) == 12000
    assert train_merged.columns.equals(test_merged.columns)

    # Save merged datasets
    train_merged.to_csv(
        PROCESSED_DIR / "orders_train_merged.csv",
        index=False,
    )

    test_merged.to_csv(
        PROCESSED_DIR / "orders_test_merged.csv",
        index=False,
    )

    print("\nOverlapping order IDs:", len(overlap))
    print("Total orders:", len(train_merged) + len(test_merged))

    print("\nGenerated files:")
    print("data/processed/orders_train_merged.csv")
    print("data/processed/orders_test_merged.csv")

    print("\nAll merge validation assertions passed.")
    print("Task 5 merge completed successfully.")


if __name__ == "__main__":
    merge_datasets()
    