
"""Part A - Task 6: NumPy masks and pandas comparison."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
REPORTS_DIR = ROOT_DIR / "reports"

TOLERANCE = 1e-6


def compare_masks(df, dataset_name):
    """Compare NumPy and pandas calculations."""

    results = []

    cancelled = df["cancelled"].to_numpy()
    promo = df["promo_used"].to_numpy()
    weather = df["weather"].to_numpy()
    city = df["city"].to_numpy()
    order_value = df["order_value_inr"].to_numpy()
    delivery_time = df["delivery_time_min"].to_numpy()

    def record(metric, numpy_value, pandas_value):
        difference = abs(float(numpy_value) - float(pandas_value))

        passed = np.isclose(
            numpy_value,
            pandas_value,
            atol=TOLERANCE,
            rtol=0
        )

        results.append({
            "dataset": dataset_name,
            "metric": metric,
            "numpy_result": float(numpy_value),
            "pandas_result": float(pandas_value),
            "absolute_difference": difference,
            "tolerance": TOLERANCE,
            "status": "PASS" if passed else "FAIL"
        })

    # 1. Number of promotional orders
    record(
        "Promotional order count",
        np.sum(promo == 1),
        df.loc[df["promo_used"] == 1].shape[0]
    )

    # 2. Number of cancelled orders
    record(
        "Cancelled order count",
        np.sum(cancelled == 1),
        df.loc[df["cancelled"] == 1].shape[0]
    )

    # 3. Overall cancellation rate
    record(
        "Overall cancellation rate",
        np.mean(cancelled == 1),
        df["cancelled"].mean()
    )

    # 4. Mean order value for promotional orders
    record(
        "Mean promotional order value",
        np.mean(order_value[promo == 1]),
        df.loc[
            df["promo_used"] == 1,
            "order_value_inr"
        ].mean()
    )

    # 5. Cancellation rate for promotional orders
    record(
        "Promotional cancellation rate",
        np.mean(cancelled[promo == 1]),
        df.loc[
            df["promo_used"] == 1,
            "cancelled"
        ].mean()
    )

    # 6. Mean delivery time by weather
    for condition in ["clear", "rain", "heavy_rain"]:

        numpy_mask = (
            (weather == condition)
            & (cancelled == 0)
        )

        pandas_mask = (
            (df["weather"] == condition)
            & (df["cancelled"] == 0)
        )

        record(
            f"Mean delivery time - {condition}",
            np.mean(delivery_time[numpy_mask]),
            df.loc[
                pandas_mask,
                "delivery_time_min"
            ].mean()
        )

    # 7. Combined Boolean mask
    numpy_mask = (
        (promo == 1)
        & (cancelled == 1)
    )

    pandas_mask = (
        (df["promo_used"] == 1)
        & (df["cancelled"] == 1)
    )

    record(
        "Cancelled promotional orders",
        np.sum(numpy_mask),
        df.loc[pandas_mask].shape[0]
    )

    # 8. City-specific cancellation rates
    for city_name in sorted(df["city"].unique()):

        record(
            f"Cancellation rate - {city_name}",
            np.mean(cancelled[city == city_name]),
            df.loc[
                df["city"] == city_name,
                "cancelled"
            ].mean()
        )

    return pd.DataFrame(results)


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(
        PROCESSED_DIR / "orders_train_merged.csv"
    )

    test = pd.read_csv(
        PROCESSED_DIR / "orders_test_merged.csv"
    )

    train_results = compare_masks(train, "Training")
    test_results = compare_masks(test, "Testing")

    results = pd.concat(
        [train_results, test_results],
        ignore_index=True
    )

    output_path = (
        REPORTS_DIR / "numpy_pandas_comparison.csv"
    )

    results.to_csv(output_path, index=False)

    print("\nNUMPY AND PANDAS COMPARISON")
    print("=" * 70)

    print(results.to_string(index=False))

    print("\nVALIDATION SUMMARY")
    print("=" * 70)

    print("Training shape:", train.shape)
    print("Testing shape:", test.shape)
    print("Total comparisons:", len(results))

    print(
        "Passed comparisons:",
        (results["status"] == "PASS").sum()
    )

    print(
        "Failed comparisons:",
        (results["status"] == "FAIL").sum()
    )

    print(
        "Maximum absolute difference:",
        results["absolute_difference"].max()
    )

    print("Tolerance:", TOLERANCE)
    print("Results saved to:", output_path)

    assert results["status"].eq("PASS").all(), (
        "NumPy and pandas comparison failed."
    )

    print("\nAll NumPy and pandas comparisons passed.")
    print("Task 6 numerical validation completed.")


if __name__ == "__main__":
    main()

