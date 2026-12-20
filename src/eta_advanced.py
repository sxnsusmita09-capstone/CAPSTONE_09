
"""Advanced ETA regression and model selection."""

import json
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    KFold, GridSearchCV, RandomizedSearchCV
)
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score
)
from xgboost import XGBRegressor

from src.eta_regression import (
    ROOT, DATA_DIR, RANDOM_STATE,
    load_datasets, build_preprocessor
)


from src.features import package_prediction_pipeline

def make_pipeline(model):
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", model),
    ])


def metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),
        "R2": r2_score(y_true, y_pred),
    }


def main():
    X_train, X_test, y_train, y_test = load_datasets()

    reports_dir = ROOT / "reports"
    models_dir = ROOT / "models"

    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    cv = KFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    specifications = [
        (
            "Mean Baseline",
            DummyRegressor(strategy="mean"),
            {},
            "grid",
        ),
        (
            "Linear Regression",
            LinearRegression(),
            {},
            "grid",
        ),
        (
            "kNN Regression",
            KNeighborsRegressor(),
            {"model__n_neighbors": [5, 10, 20]},
            "grid",
        ),
        (
            "Ridge",
            Ridge(),
            {"model__alpha": [0.1, 1.0, 10.0]},
            "grid",
        ),
        (
            "Lasso",
            Lasso(max_iter=20000),
            {"model__alpha": [0.001, 0.01, 0.1]},
            "grid",
        ),
        (
            "ElasticNet",
            ElasticNet(max_iter=20000),
            {
                "model__alpha": [0.01, 0.1],
                "model__l1_ratio": [0.2, 0.5, 0.8],
            },
            "grid",
        ),
        (
            "Random Forest",
            RandomForestRegressor(
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            {
                "model__n_estimators": [80, 120],
                "model__max_depth": [6, 10, 14],
                "model__min_samples_leaf": [2, 5],
            },
            "random",
        ),
        (
            "XGBoost",
            XGBRegressor(
                objective="reg:squarederror",
                random_state=RANDOM_STATE,
                tree_method="hist",
                n_jobs=1,
            ),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [3, 5, 7],
                "model__learning_rate": [0.03, 0.1],
                "model__subsample": [0.8, 1.0],
            },
            "random",
        ),
    ]

    search_rows = []
    comparison_rows = []
    fitted_models = {}
    validation_scores = {}

    for name, estimator, parameters, method in specifications:

        print(f"\nTraining {name}...", flush=True)

        common = {
            "estimator": make_pipeline(estimator),
            "scoring": "neg_mean_absolute_error",
            "cv": cv,
            "n_jobs": 2,
            "refit": True,
            "error_score": "raise",
            "return_train_score": True,
        }

        if method == "grid":
            search = GridSearchCV(
                param_grid=parameters,
                **common,
            )
        else:
            search = RandomizedSearchCV(
                param_distributions=parameters,
                n_iter=6,
                random_state=RANDOM_STATE,
                **common,
            )

        search.fit(X_train, y_train)

        fitted_models[name] = search.best_estimator_
        validation_scores[name] = -search.best_score_

        results = search.cv_results_

        for i, params in enumerate(results["params"]):
            search_rows.append({
                "model": name,
                "search_method": method,
                "parameters": json.dumps(params),
                "cv_train_mae": -results[
                    "mean_train_score"
                ][i],
                "cv_validation_mae": -results[
                    "mean_test_score"
                ][i],
                "cv_validation_mae_std": results[
                    "std_test_score"
                ][i],
                "mean_fit_time_seconds": results[
                    "mean_fit_time"
                ][i],
                "rank": int(
                    results["rank_test_score"][i]
                ),
            })

        print(
            f"Best CV MAE: {-search.best_score_:.4f}",
            flush=True,
        )
        print("Best parameters:", search.best_params_)

    # Select using training cross-validation only.
    # Enforce the model artifact size requirement.
    eligible = sorted(
        (
            name for name in fitted_models
            if name != "Mean Baseline"
        ),
        key=validation_scores.get,
    )

    model_path = models_dir / "eta_pipeline.joblib"
    selected_name = None

    for name in eligible:
        joblib.dump(
            package_prediction_pipeline(fitted_models[name]),
            model_path,
            compress=3,
        )

        if model_path.stat().st_size < 25_000_000:
            selected_name = name
            break

    if selected_name is None:
        model_path.unlink(missing_ok=True)
        raise RuntimeError(
            "No candidate meets the 25 MB size limit."
        )

    selected_model = fitted_models[selected_name]

    # Test evaluation is performed after model selection.
    for name, model in fitted_models.items():
        for dataset, X, y in [
            ("Training", X_train, y_train),
            ("Testing", X_test, y_test),
        ]:
            predictions = model.predict(X)

            assert len(predictions) == len(y)
            assert np.isfinite(predictions).all()

            comparison_rows.append({
                "Model": name,
                "Dataset": dataset,
                "CV_MAE": validation_scores[name],
                **metrics(y, predictions),
            })

    search_df = pd.DataFrame(search_rows)
    comparison_df = pd.DataFrame(comparison_rows)

    assert len(search_df) >= 12
    assert len(comparison_df) == 16

    search_df.to_csv(
        reports_dir / "eta_hyperparameter_runs.csv",
        index=False,
    )

    comparison_df.to_csv(
        reports_dir / "eta_advanced_comparison.csv",
        index=False,
        float_format="%.6f",
    )

    predictions = selected_model.predict(X_test)

    baseline_predictions = fitted_models[
        "Mean Baseline"
    ].predict(X_test)

    baseline_mae = mean_absolute_error(
        y_test, baseline_predictions
    )

    selected_mae = mean_absolute_error(
        y_test, predictions
    )

    improvement = (
        100 * (baseline_mae - selected_mae)
        / baseline_mae
    )

    # Verify serialization.
    reloaded_model = joblib.load(model_path)

    np.testing.assert_allclose(
        predictions,
        reloaded_model.predict(pd.read_csv(DATA_DIR / "orders_test.csv")),
        rtol=1e-6,
        atol=1e-6,
    )

    # Subgroup analysis on the existing test orders.
    test_orders = pd.read_csv(
        DATA_DIR / "orders_test.csv"
    )

    assert len(test_orders) == len(y_test)
    np.testing.assert_allclose(
        test_orders["delivery_time_min"],
        np.asarray(y_test),
    )

    subgroup_data = pd.DataFrame({
        "city": test_orders["city"],
        "distance_km": test_orders["distance_km"],
        "actual": np.asarray(y_test),
        "predicted": predictions,
    })

    subgroup_data["distance_band"] = pd.cut(
        subgroup_data["distance_km"],
        bins=[-np.inf, 3, 6, 10, np.inf],
        labels=["0-3 km", "3-6 km", "6-10 km", "Above 10 km"],
    )

    subgroup_rows = []

    for dimension in ["city", "distance_band"]:
        for group, subset in subgroup_data.groupby(
            dimension, observed=True, dropna=False
        ):
            residuals = (
                subset["actual"] - subset["predicted"]
            )

            subgroup_rows.append({
                "dimension": dimension,
                "group": str(group),
                "n_samples": len(subset),
                "MAE": np.mean(np.abs(residuals)),
                "RMSE": np.sqrt(
                    np.mean(residuals ** 2)
                ),
                "mean_residual": np.mean(residuals),
            })

    subgroup_df = pd.DataFrame(subgroup_rows)

    subgroup_df.to_csv(
        reports_dir / "eta_subgroup_errors.csv",
        index=False,
        float_format="%.6f",
    )

    summary = {
        "selected_model": selected_name,
        "selection_method": (
            "Lowest training CV MAE subject to size limit"
        ),
        "cv_folds": 3,
        "cv_mae": validation_scores[selected_name],
        "baseline_test_mae": baseline_mae,
        "selected_test_mae": selected_mae,
        "mae_improvement_percentage": improvement,
        "meets_30_percent_mae_target": bool(
            improvement >= 30
        ),
        "model_size_bytes": model_path.stat().st_size,
        "logged_configurations": len(search_df),
        "serialization_verified": True,
    }

    with open(
        reports_dir / "eta_final_model_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n--- FINAL MODEL COMPARISON ---")
    print(comparison_df.round(6).to_string(index=False))

    print("\n--- SUBGROUP ERRORS ---")
    print(subgroup_df.round(6).to_string(index=False))

    print("\n--- FINAL ETA MODEL SUMMARY ---")
    print(json.dumps(summary, indent=4))

    print("\nAdvanced ETA regression completed.")


if __name__ == "__main__":
    main()
