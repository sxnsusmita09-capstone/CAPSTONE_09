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
from scipy import stats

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
    # --------------------------------------------------
    # Linear Regression Assumption Diagnostics
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("LINEAR REGRESSION ASSUMPTION DIAGNOSTICS")
    print("=" * 60)

    # Use training residuals for model assumption diagnostics
    diagnostic_actual = np.asarray(y_train).ravel()
    diagnostic_fitted = np.asarray(linear_train_pred).ravel()

    diagnostic_residuals = (
        diagnostic_actual - diagnostic_fitted
    )

    # Validate diagnostic arrays
    assert len(diagnostic_actual) == len(diagnostic_fitted)
    assert len(diagnostic_residuals) == len(y_train)
    assert np.isfinite(diagnostic_residuals).all()

    print(f"Number of observations: {len(diagnostic_residuals)}")
    print(f"Mean residual: {np.mean(diagnostic_residuals):.6f}")
    print(f"Residual SD: {np.std(diagnostic_residuals, ddof=1):.6f}")
    # Residual normality assessment
    print("\n--- Residual Normality Assessment ---")

    residual_skewness = stats.skew(
        diagnostic_residuals, bias=False
    )

    residual_kurtosis = stats.kurtosis(
        diagnostic_residuals,
        fisher=True,
        bias=False,
    )

    # Limit Shapiro-Wilk sample size to 5000 observations
    rng = np.random.default_rng(RANDOM_STATE)

    if len(diagnostic_residuals) > 5000:
        normality_sample = rng.choice(
            diagnostic_residuals,
            size=5000,
            replace=False,
        )
    else:
        normality_sample = diagnostic_residuals

    shapiro_stat, shapiro_p = stats.shapiro(
        normality_sample
    )

    print(f"Residual skewness: {residual_skewness:.6f}")
    print(f"Residual excess kurtosis: {residual_kurtosis:.6f}")
    print(f"Shapiro-Wilk sample size: {len(normality_sample)}")
    print(f"Shapiro-Wilk statistic: {shapiro_stat:.6f}")
    print(f"Shapiro-Wilk p-value: {shapiro_p:.6e}")

    if shapiro_p < 0.05:
        print("Normality test: Reject the null hypothesis.")
    else:
        print("Normality test: Fail to reject the null hypothesis.")
            # Homoscedasticity assessment
    print("\n--- Homoscedasticity Assessment ---")

    squared_residuals = diagnostic_residuals ** 2

    # Auxiliary regression using fitted values
    auxiliary_X = diagnostic_fitted.reshape(-1, 1)

    auxiliary_model = LinearRegression()
    auxiliary_model.fit(auxiliary_X, squared_residuals)

    auxiliary_r2 = auxiliary_model.score(
        auxiliary_X,
        squared_residuals,
    )

    # Koenker studentized Breusch-Pagan statistic
    bp_statistic = len(diagnostic_residuals) * auxiliary_r2
    bp_df = 1

    bp_p_value = stats.chi2.sf(
        bp_statistic,
        df=bp_df,
    )

    print(f"Auxiliary regression R2: {auxiliary_r2:.6f}")
    print(f"Breusch-Pagan statistic: {bp_statistic:.6f}")
    print(f"Degrees of freedom: {bp_df}")
    print(f"Breusch-Pagan p-value: {bp_p_value:.6e}")

    if bp_p_value < 0.05:
        print("Evidence of heteroscedasticity detected.")
    else:
        print("No significant evidence of heteroscedasticity.")
    # Linearity assessment
    print("\n--- Linearity Assessment ---")

    centered_fitted = (
        diagnostic_fitted - np.mean(diagnostic_fitted)
    )

    squared_fitted = centered_fitted ** 2

    linearity_stat, linearity_p = stats.spearmanr(
        squared_fitted,
        diagnostic_residuals,
    )

    print(
        f"Spearman correlation: {linearity_stat:.6f}"
    )

    print(
        f"Linearity diagnostic p-value: {linearity_p:.6e}"
    )

    if linearity_p < 0.05:
        print("Possible nonlinear residual pattern detected.")
    else:
        print("No significant quadratic residual association detected.")
    # Multicollinearity assessment
    print("\n--- Multicollinearity Assessment ---")

    vif_features = X_train[NUMERIC_FEATURES].copy()

    vif_results = []

    for feature in vif_features.columns:

        vif_target = vif_features[feature]

        vif_predictors = vif_features.drop(
            columns=[feature]
        )

        if vif_target.nunique() <= 1:
            vif_value = np.nan

        elif vif_predictors.shape[1] == 0:
            vif_value = 1.0

        else:
            vif_model = LinearRegression()

            vif_model.fit(
                vif_predictors,
                vif_target,
            )

            vif_r2 = vif_model.score(
                vif_predictors,
                vif_target,
            )

            if np.isclose(vif_r2, 1.0):
                vif_value = np.inf
            else:
                vif_value = 1.0 / (1.0 - vif_r2)

        vif_results.append(
            {
                "feature": feature,
                "VIF": vif_value,
            }
        )

    vif_df = pd.DataFrame(vif_results)

    vif_df = vif_df.sort_values(
        by="VIF",
        ascending=False,
    ).reset_index(drop=True)

    print(vif_df.to_string(index=False))
    # Independence of residuals assessment
    print("\n--- Independence of Residuals Assessment ---")

    residual_differences = np.diff(
        diagnostic_residuals
    )

    dw_numerator = np.sum(
        residual_differences ** 2
    )

    dw_denominator = np.sum(
        diagnostic_residuals ** 2
    )

    if dw_denominator > 0:
        durbin_watson = dw_numerator / dw_denominator
    else:
        durbin_watson = np.nan

    print(f"Durbin-Watson statistic: {durbin_watson:.6f}")

    if np.isnan(durbin_watson):
        print("Durbin-Watson statistic is undefined.")
    elif durbin_watson < 1.5:
        print("Possible positive residual autocorrelation.")
    elif durbin_watson > 2.5:
        print("Possible negative residual autocorrelation.")
    else:
        print("No strong first-order autocorrelation indicated.")

    print(
        "Caution: Durbin-Watson depends on observation order. "
        "Randomly ordered observations cannot establish "
        "temporal independence."
    )

    # Regression assumption diagnostic plots
    print("\n--- Regression Assumption Diagnostic Plots ---")

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
    )

    # Plot 1: Residuals versus fitted values
    axes[0, 0].scatter(
        diagnostic_fitted,
        diagnostic_residuals,
        alpha=0.3,
        s=10,
        color="steelblue",
    )

    axes[0, 0].axhline(
        y=0,
        color="red",
        linestyle="--",
    )

    axes[0, 0].set_title("Residuals vs Fitted Values")
    axes[0, 0].set_xlabel("Fitted delivery time (min)")
    axes[0, 0].set_ylabel("Residuals (min)")

    # Plot 2: Normal Q-Q plot
    stats.probplot(
        diagnostic_residuals,
        dist="norm",
        plot=axes[0, 1],
    )

    axes[0, 1].set_title("Normal Q-Q Plot")

    # Plot 3: Scale-location plot
    diagnostic_sd = np.std(
        diagnostic_residuals,
        ddof=1,
    )

    assert diagnostic_sd > 0

    standardized_residuals = (
        diagnostic_residuals
        / diagnostic_sd
    )

    axes[1, 0].scatter(
        diagnostic_fitted,
        np.sqrt(np.abs(standardized_residuals)),
        alpha=0.3,
        s=10,
        color="darkorange",
    )

    axes[1, 0].set_title("Scale-Location Plot")
    axes[1, 0].set_xlabel("Fitted delivery time (min)")
    axes[1, 0].set_ylabel("Sqrt(|Scaled residuals|)")

    # Plot 4: Residuals versus observation index
    axes[1, 1].scatter(
        np.arange(len(diagnostic_residuals)),
        diagnostic_residuals,
        alpha=0.3,
        s=10,
        color="seagreen",
    )

    axes[1, 1].axhline(
        y=0,
        color="red",
        linestyle="--",
    )

    axes[1, 1].set_title("Residuals vs Observation Index")
    axes[1, 1].set_xlabel("Training observation index")
    axes[1, 1].set_ylabel("Residuals (min)")

    for ax in axes.flat:
        ax.grid(alpha=0.2)

    fig.suptitle(
        "ETA Linear Regression - Assumption Diagnostics",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    assumption_plot_path = (
        residual_summary_path.parent
        / "eta_regression_assumption_diagnostics.png"
    )

    fig.savefig(
        assumption_plot_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    assert assumption_plot_path.is_file()
    assert assumption_plot_path.stat().st_size > 0

    print("Assumption diagnostic plots saved successfully.")
    print(f"Diagnostic plot file: {assumption_plot_path}")

        # Extreme residual and prediction error analysis
    print("\n--- Extreme Residual and Prediction Error Analysis ---")

    extreme_summary_rows = []

    for (model_name, dataset_name), residuals in residual_sets.items():
        absolute_residuals = np.abs(residuals)

        training_absolute_residuals = np.abs(
            residual_sets[(model_name, "Training")]
        )

        threshold_95 = np.percentile(
            training_absolute_residuals, 95
        )

        threshold_99 = np.percentile(
            training_absolute_residuals, 99
        )

        extreme_95_count = int(
            np.sum(absolute_residuals > threshold_95)
        )

        extreme_99_count = int(
            np.sum(absolute_residuals > threshold_99)
        )

        extreme_summary_rows.append({
            "model": model_name,
            "dataset": dataset_name,
            "n_samples": len(residuals),
            "training_p95_threshold": threshold_95,
            "training_p99_threshold": threshold_99,
            "absolute_residual_p95": np.percentile(
                absolute_residuals, 95
            ),
            "absolute_residual_p99": np.percentile(
                absolute_residuals, 99
            ),
            "maximum_absolute_residual": np.max(
                absolute_residuals
            ),
            "maximum_residual": np.max(residuals),
            "minimum_residual": np.min(residuals),
            "extreme_p95_count": extreme_95_count,
            "extreme_p95_percentage": (
                100 * extreme_95_count / len(residuals)
            ),
            "extreme_p99_count": extreme_99_count,
            "extreme_p99_percentage": (
                100 * extreme_99_count / len(residuals)
            ),
        })

    extreme_summary_df = pd.DataFrame(extreme_summary_rows)

    assert len(extreme_summary_df) == 6

    print("\nExtreme residual summary:")
    print(extreme_summary_df.round(6).to_string(index=False))

        # Save extreme residual summary
    extreme_summary_path = (
        residual_summary_path.parent
        / "eta_extreme_residual_summary.csv"
    )

    extreme_summary_df.to_csv(
        extreme_summary_path,
        index=False,
        float_format="%.6f",
    )

    # Validate saved extreme residual summary
    assert extreme_summary_path.is_file()
    assert extreme_summary_path.stat().st_size > 0

    saved_extreme_summary = pd.read_csv(
        extreme_summary_path
    )

    pd.testing.assert_frame_equal(
        saved_extreme_summary,
        extreme_summary_df.round(6),
        check_dtype=False,
    )

    print("\nExtreme residual summary CSV saved successfully.")
    print(f"Extreme residual summary file: {extreme_summary_path}")
    