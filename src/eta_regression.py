
"""Delivery-time regression models for Part B Stage 1."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.features import build_features


# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

TARGET = "delivery_time_min"
RANDOM_STATE = 42


def load_datasets():
    """Load the existing Part A train and test datasets."""

    train = pd.read_csv(DATA_DIR / "orders_train.csv")
    test = pd.read_csv(DATA_DIR / "orders_test.csv")

    X_train = build_features(train)
    X_test = build_features(test)

    y_train = train[TARGET]
    y_test = test[TARGET]

    # Validate dataset consistency
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert X_train.columns.equals(X_test.columns)
    assert X_train.dtypes.equals(X_test.dtypes)
    assert TARGET not in X_train.columns
    assert TARGET not in X_test.columns
    assert not y_train.isna().any()
    assert not y_test.isna().any()

    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)
    print("Training target:", y_train.shape)
    print("Testing target:", y_test.shape)
    print("Dataset validation successful.")

    return X_train, X_test, y_train, y_test



def train_mean_baseline(X_train, X_test, y_train):
    """Train a mean-based baseline regression model."""

    model = DummyRegressor(strategy="mean")

    # Fit using training data only
    model.fit(X_train, y_train)

    # Generate predictions
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    # Validate predictions
    assert len(train_predictions) == len(X_train)
    assert len(test_predictions) == len(X_test)

    assert np.allclose(
        train_predictions, y_train.mean()
    )

    assert np.allclose(
        test_predictions, y_train.mean()
    )

    print("\nMean Baseline Regression")
    print("-" * 40)
    print(f"Training target mean: {y_train.mean():.4f}")
    print(f"Baseline prediction: {test_predictions[0]:.4f}")
    print("Training predictions:", train_predictions.shape)
    print("Testing predictions:", test_predictions.shape)
    print("Mean baseline validation successful.")

    return model, train_predictions, test_predictions



def evaluate_regression(y_true, y_pred, dataset_name):
    """Calculate standard regression evaluation metrics."""

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    metrics = {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
    }

    # Validate evaluation metrics
    assert np.isfinite(mae)
    assert np.isfinite(rmse)
    assert np.isfinite(r2)
    assert mae >= 0
    assert rmse >= 0
    assert rmse >= mae - 1e-10
    assert r2 <= 1.0

    print(f"\n{dataset_name} Evaluation")
    print("-" * 40)
    print(f"MAE:  {mae:.4f} minutes")
    print(f"RMSE: {rmse:.4f} minutes")
    print(f"R2:   {r2:.6f}")

    return metrics


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_datasets()

    baseline_model, train_pred, test_pred = train_mean_baseline(
        X_train, X_test, y_train
    )

    train_metrics = evaluate_regression(
        y_train, train_pred, "Training Baseline"
    )

    test_metrics = evaluate_regression(
        y_test, test_pred, "Testing Baseline"
    )

    print("\nBaseline evaluation completed successfully.")

    # Save baseline evaluation results
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    baseline_results = pd.DataFrame([
        {
            "model": "Mean Baseline",
            "dataset": "Training",
            "n_samples": len(y_train),
            "baseline_prediction_min": float(y_train.mean()),
            **train_metrics,
        },
        {
            "model": "Mean Baseline",
            "dataset": "Testing",
            "n_samples": len(y_test),
            "baseline_prediction_min": float(y_train.mean()),
            **test_metrics,
        },
    ])

    output_path = reports_dir / "eta_baseline_metrics.csv"

    baseline_results.to_csv(
        output_path,
        index=False,
        float_format="%.6f",
    )

    print("\nSaved Baseline Results")
    print("-" * 40)
    print(baseline_results.to_string(index=False))
    print(f"\nResults saved to: {output_path}")




