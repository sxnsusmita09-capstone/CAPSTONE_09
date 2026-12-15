"""Part A - Task 4: Split, outliers and imputation."""

from pathlib import Path
import json

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

INPUT_PATH = PROCESSED_DIR / "orders_cleaned.csv"

NUMERIC_COLUMNS = [
    "items",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "order_value_inr",
]


def split_and_preprocess():

    df = pd.read_csv(INPUT_PATH)

    # 1. Stratified 80:20 split
    train, test = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["cancelled"],
    )

    train = train.copy()
    test = test.copy()

    assert len(train) == 9600
    assert len(test) == 2400
    assert df["order_id"].is_unique

    assert not (
        set(train["order_id"]) &
        set(test["order_id"])
    )

    # 2. Calculate IQR fences from training only
    q1 = train[NUMERIC_COLUMNS].quantile(0.25)
    q3 = train[NUMERIC_COLUMNS].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    # 3. Calculate training-only medians
    medians = train[NUMERIC_COLUMNS].median()

    # 4. Calculate training-only weather mode
    weather_mode = (
        train["weather"]
        .replace("unknown", pd.NA)
        .dropna()
        .mode()
        .iloc[0]
    )

    # 5. Apply identical parameters to both datasets
    for partition in (train, test):

        for col in NUMERIC_COLUMNS:

            # Flag outliers without deleting observations
            partition[f"{col}_outlier"] = (
                (partition[col] < lower[col]) |
                (partition[col] > upper[col])
            ).astype(int)

            # Median imputation
            partition[col] = partition[col].fillna(
                medians[col]
            )

        # Mode imputation
        partition["weather"] = (
            partition["weather"]
            .replace("unknown", pd.NA)
            .fillna(weather_mode)
        )

    # 6. Validate processed datasets
    for partition in (train, test):

        assert partition[NUMERIC_COLUMNS].notna().all().all()
        assert partition["weather"].notna().all()
        assert not partition["weather"].eq("unknown").any()

        assert partition["items"].gt(0).all()
        assert partition["distance_km"].gt(0).all()

    # 7. Save preprocessing parameters
    parameters = {
        "random_state": 42,
        "test_size": 0.20,
        "stratify": "cancelled",
        "medians": medians.to_dict(),
        "weather_mode": weather_mode,
        "iqr_lower_fences": lower.to_dict(),
        "iqr_upper_fences": upper.to_dict(),
        "outlier_treatment": "flag_only",
    }

    with open(
        PROCESSED_DIR / "preprocessing_parameters.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(parameters, file, indent=4)

    # 8. Save processed datasets
    train.to_csv(
        PROCESSED_DIR / "orders_train.csv",
        index=False,
    )

    test.to_csv(
        PROCESSED_DIR / "orders_test.csv",
        index=False,
    )

    # 9. Display validation results
    print("=" * 60)
    print("PART A - TASK 4")
    print("SPLIT, OUTLIERS AND IMPUTATION")
    print("=" * 60)

    print("Total orders:", len(df))
    print("Training orders:", len(train))
    print("Testing orders:", len(test))

    print("\nTraining-only medians:")
    print(medians.to_string())

    print("\nTraining-only weather mode:", weather_mode)

    print("\nTraining-only IQR fences:")
    print(pd.DataFrame({
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "Lower": lower,
        "Upper": upper,
    }).to_string())

    print("\nOutlier counts:")

    outlier_columns = [
        f"{col}_outlier"
        for col in NUMERIC_COLUMNS
    ]

    print(pd.DataFrame({
        "Train": train[outlier_columns].sum(),
        "Test": test[outlier_columns].sum(),
    }).to_string())

    print("\nRemaining training missing values:")
    print(train.isna().sum().sum())

    print("\nRemaining testing missing values:")
    print(test.isna().sum().sum())

    print("\nTraining cancellation rate:",
          train["cancelled"].mean())

    print("Testing cancellation rate:",
          test["cancelled"].mean())

    print("\nAll validation assertions passed.")
    print("Task 4 completed successfully.")


if __name__ == "__main__":
    split_and_preprocess()
    