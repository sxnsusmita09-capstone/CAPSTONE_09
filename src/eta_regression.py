from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
"""Delivery-time regression models for Part B Stage 1."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.features import (
    build_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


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


def build_preprocessor():
    """Create a reusable preprocessing transformer for ETA regression."""

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    return preprocessor


def build_linear_regression_pipeline():
    """Create a preprocessing and Linear Regression pipeline."""

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", LinearRegression()),
        ]
    )

    return pipeline

def build_knn_regression_pipeline(n_neighbors=5):
    """Create a preprocessing and kNN Regression pipeline."""

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", KNeighborsRegressor(
                n_neighbors=n_neighbors
            )),
        ]
    )

    return pipeline


def train_linear_regression(X_train, X_test, y_train):
    """Train the Linear Regression pipeline and generate predictions."""

    pipeline = build_linear_regression_pipeline()

    pipeline.fit(X_train, y_train)

    train_pred = pipeline.predict(X_train)
    test_pred = pipeline.predict(X_test)

    print("\nLinear Regression model trained successfully.")
    print(f"Training predictions: {len(train_pred)}")
    print(f"Testing predictions: {len(test_pred)}")

    return pipeline, train_pred, test_pred

def train_knn_regression(X_train, X_test, y_train, n_neighbors=5):
    """Train the kNN Regression pipeline and generate predictions."""

    pipeline = build_knn_regression_pipeline(
        n_neighbors=n_neighbors
    )

    pipeline.fit(X_train, y_train)

    train_pred = pipeline.predict(X_train)
    test_pred = pipeline.predict(X_test)

    print("\nkNN Regression model trained successfully.")
    print(f"Number of neighbors: {n_neighbors}")
    print(f"Training predictions: {len(train_pred)}")
    print(f"Testing predictions: {len(test_pred)}")

    return pipeline, train_pred, test_pred




def save_regression_plots(y_true, y_pred):
    """Generate and save Linear Regression diagnostic plots."""

    figures_dir = ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    residuals = y_true - y_pred

    # Plot 1: Actual vs Predicted ETA
    lower = min(y_true.min(), y_pred.min())
    upper = max(y_true.max(), y_pred.max())

    plt.figure(figsize=(8, 6))
    plt.scatter(
        y_true, y_pred,
        alpha=0.4, s=15, color="royalblue",
        label="Test predictions"
    )
    plt.plot(
        [lower, upper], [lower, upper],
        "r--", linewidth=2,
        label="Perfect prediction"
    )
    plt.xlabel("Actual delivery time (minutes)")
    plt.ylabel("Predicted delivery time (minutes)")
    plt.title("Linear Regression: Actual vs Predicted ETA")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        figures_dir / "eta_actual_vs_predicted.png",
        dpi=300, bbox_inches="tight"
    )
    plt.close()

    # Plot 2: Residuals vs Predicted ETA
    plt.figure(figsize=(8, 6))
    plt.scatter(
        y_pred, residuals,
        alpha=0.4, s=15, color="royalblue",
        label="Test residuals"
    )
    plt.axhline(
        0, color="red", linestyle="--",
        linewidth=2, label="Zero residual"
    )
    plt.xlabel("Predicted delivery time (minutes)")
    plt.ylabel("Residual (minutes)")
    plt.title("Linear Regression: Residuals vs Predicted ETA")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        figures_dir / "eta_residuals_vs_predicted.png",
        dpi=300, bbox_inches="tight"
    )
    plt.close()

    # Plot 3: Residual Distribution
    plt.figure(figsize=(8, 6))
    plt.hist(
        residuals, bins=50,
        color="royalblue", edgecolor="black",
        alpha=0.7
    )
    plt.axvline(
        0, color="red", linestyle="--",
        linewidth=2, label="Zero residual"
    )
    plt.xlabel("Residual (minutes)")
    plt.ylabel("Frequency")
    plt.title("Linear Regression: Residual Distribution")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        figures_dir / "eta_residual_distribution.png",
        dpi=300, bbox_inches="tight"
    )
    plt.close()

    print("\nAll three diagnostic plots saved successfully.")
    print(f"Figures directory: {figures_dir}")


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






    # Train the Linear Regression model
    linear_model, linear_train_pred, linear_test_pred = train_linear_regression(
        X_train, X_test, y_train
    )

    # Evaluate Linear Regression performance
    linear_train_metrics = evaluate_regression(
        y_train,
        linear_train_pred,
        "Linear Regression Training",
    )

    linear_test_metrics = evaluate_regression(
        y_test,
        linear_test_pred,
        "Linear Regression Testing",
    )

    print("\nLinear Regression evaluation completed successfully.")

        # Generate diagnostic plots using testing predictions
    save_regression_plots(y_test, linear_test_pred)

        # Train kNN Regression model
    knn_pipeline, knn_train_pred, knn_test_pred = train_knn_regression(
        X_train,
        X_test,
        y_train,
        n_neighbors=5,
    )

    # Validate kNN predictions
    assert len(knn_train_pred) == len(y_train)
    assert len(knn_test_pred) == len(y_test)
    assert np.isfinite(knn_train_pred).all()
    assert np.isfinite(knn_test_pred).all()

    print("\nkNN Regression prediction validation passed.")

        # Evaluate kNN Regression performance
    knn_train_metrics = evaluate_regression(
        y_train,
        knn_train_pred,
        "kNN Regression Training",
    )

    knn_test_metrics = evaluate_regression(
        y_test,
        knn_test_pred,
        "kNN Regression Testing",
    )

    print("\nkNN Regression evaluation completed successfully.")
        # Compare regression model performance
    comparison_df = pd.DataFrame([
        {
            "Model": "Mean Baseline",
            "Dataset": "Training",
            **train_metrics,
        },
        {
            "Model": "Mean Baseline",
            "Dataset": "Testing",
            **test_metrics,
        },
        {
            "Model": "Linear Regression",
            "Dataset": "Training",
            **linear_train_metrics,
        },
        {
            "Model": "Linear Regression",
            "Dataset": "Testing",
            **linear_test_metrics,
        },
        {
            "Model": "kNN Regression (K=5)",
            "Dataset": "Training",
            **knn_train_metrics,
        },
        {
            "Model": "kNN Regression (K=5)",
            "Dataset": "Testing",
            **knn_test_metrics,
        },
    ])

    # Display regression model comparison
    print("\nRegression Model Performance Comparison")
    print("-" * 80)
    print(comparison_df.round(6).to_string(index=False))

    # Validate regression model comparison table
    assert comparison_df.shape == (6, 5)

    assert set(comparison_df["Dataset"]) == {
        "Training", "Testing"
    }

    assert comparison_df["Model"].nunique() == 3

    assert not comparison_df.duplicated(
        subset=["Model", "Dataset"]
    ).any()

    assert np.isfinite(
        comparison_df[["MAE", "RMSE", "R2"]].to_numpy()
    ).all()

    assert (comparison_df["MAE"] >= 0).all()
    assert (comparison_df["RMSE"] >= 0).all()

    assert (
        comparison_df["RMSE"]
        >= comparison_df["MAE"] - 1e-10
    ).all()

    assert (comparison_df["R2"] <= 1.0).all()

    print("\nRegression model comparison validation passed.")

    # Save validated regression model comparison
    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = reports_dir / "eta_regression_comparison.csv"

    comparison_df.to_csv(
        comparison_path,
        index=False,
        float_format="%.6f",
    )

    # Validate saved comparison file
    assert comparison_path.is_file()

    saved_comparison = pd.read_csv(comparison_path)

    assert saved_comparison.shape == comparison_df.shape

    assert saved_comparison.columns.tolist() == (
        comparison_df.columns.tolist()
    )

    pd.testing.assert_frame_equal(
        saved_comparison,
        comparison_df.round(6),
        check_dtype=False,
    )

    print("\nRegression model comparison CSV saved successfully.")
    print(f"Comparison file: {comparison_path}")


    # Residual analysis for all regression models
    residual_sets = {
        ("Mean Baseline", "Training"):
            np.asarray(y_train) - np.asarray(train_pred),

        ("Mean Baseline", "Testing"):
            np.asarray(y_test) - np.asarray(test_pred),

        ("Linear Regression", "Training"):
            np.asarray(y_train) - np.asarray(linear_train_pred),

        ("Linear Regression", "Testing"):
            np.asarray(y_test) - np.asarray(linear_test_pred),

        ("kNN Regression (K=5)", "Training"):
            np.asarray(y_train) - np.asarray(knn_train_pred),

        ("kNN Regression (K=5)", "Testing"):
            np.asarray(y_test) - np.asarray(knn_test_pred),
    }

        # Validate residual arrays
    assert len(residual_sets) == 6

    for (model_name, dataset_name), residuals in residual_sets.items():

        expected_size = (
            len(y_train)
            if dataset_name == "Training"
            else len(y_test)
        )

        assert residuals.ndim == 1, (
            f"Invalid residual dimensions: {model_name}, {dataset_name}"
        )

        assert len(residuals) == expected_size, (
            f"Residual count mismatch: {model_name}, {dataset_name}"
        )

        assert np.isfinite(residuals).all(), (
            f"Non-finite residuals: {model_name}, {dataset_name}"
        )

    print("\nAll six residual arrays validated successfully.")

        # Calculate residual summary statistics
    residual_summary_rows = []

    for (model_name, dataset_name), residuals in residual_sets.items():

        residual_summary_rows.append({
            "Model": model_name,
            "Dataset": dataset_name,
            "Samples": len(residuals),
            "Mean Residual": np.mean(residuals),
            "Median Residual": np.median(residuals),
            "Residual Std": np.std(residuals, ddof=0),
            "Minimum Residual": np.min(residuals),
            "Maximum Residual": np.max(residuals),
            "MAE": np.mean(np.abs(residuals)),
            "RMSE": np.sqrt(np.mean(residuals ** 2)),
            "Underprediction (%)": np.mean(residuals > 0) * 100,
            "Overprediction (%)": np.mean(residuals < 0) * 100,
            "Exact Prediction (%)": np.mean(residuals == 0) * 100,
        })

    residual_summary_df = pd.DataFrame(residual_summary_rows)

    print("\nResidual Summary Statistics:")
    print(residual_summary_df.round(6).to_string(index=False))

        # Validate residual summary statistics
    assert residual_summary_df.shape == (6, 13)

    assert not residual_summary_df.isna().any().any()

    assert not residual_summary_df.duplicated(
        subset=["Model", "Dataset"]
    ).any()

    numeric_summary = residual_summary_df.select_dtypes(
        include=[np.number]
    )

    assert np.isfinite(numeric_summary.to_numpy()).all()

    assert (residual_summary_df["MAE"] >= 0).all()

    assert (
        residual_summary_df["RMSE"]
        >= residual_summary_df["MAE"] - 1e-9
    ).all()

    percentage_columns = [
        "Underprediction (%)",
        "Overprediction (%)",
        "Exact Prediction (%)",
    ]

    assert (
        residual_summary_df[percentage_columns] >= 0
    ).all().all()

    assert (
        residual_summary_df[percentage_columns] <= 100
    ).all().all()

    assert np.allclose(
        residual_summary_df[percentage_columns].sum(axis=1),
        100.0,
        rtol=0,
        atol=1e-8,
    )

    print("\nResidual summary statistics validated successfully.")

        # Comparative residual visualization
    figures_dir = ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    testing_model_names = [
        "Mean Baseline",
        "Linear Regression",
        "kNN Regression (K=5)",
    ]

    testing_residuals = [
        residual_sets[(model_name, "Testing")]
        for model_name in testing_model_names
    ]

    plt.figure(figsize=(10, 6))

    plt.boxplot(testing_residuals, showmeans=True)

    plt.xticks(
        [1, 2, 3],
        testing_model_names,
    )

    plt.axhline(
        y=0,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label="Zero residual",
    )

    plt.xlabel("Regression Model")
    plt.ylabel("Residual (minutes)")
    plt.title("Comparison of Testing Residuals")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    residual_plot_path = (
        figures_dir / "eta_residual_comparison.png"
    )

    plt.savefig(
        residual_plot_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    assert residual_plot_path.is_file()
    assert residual_plot_path.stat().st_size > 0

    print("\nComparative residual plot saved successfully.")
    print(f"Figure: {residual_plot_path}")


        # Save residual summary statistics report
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    residual_summary_path = (
        reports_dir / "eta_residual_summary.csv"
    )

    residual_summary_df.to_csv(
        residual_summary_path,
        index=False,
        float_format="%.6f",
    )

    # Validate the saved residual summary report
    assert residual_summary_path.is_file()
    assert residual_summary_path.stat().st_size > 0

    saved_residual_summary = pd.read_csv(
        residual_summary_path
    )

    assert saved_residual_summary.shape == (
        residual_summary_df.shape
    )

    assert saved_residual_summary.columns.tolist() == (
        residual_summary_df.columns.tolist()
    )

    assert len(saved_residual_summary) == 6

    pd.testing.assert_frame_equal(
        saved_residual_summary,
        residual_summary_df.round(6),
        check_dtype=False,
    )

    print("\nResidual summary CSV saved successfully.")
    print(f"Residual summary file: {residual_summary_path}")
