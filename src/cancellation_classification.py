"""Part B Stage 2: Cancellation-risk classification."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    cross_val_predict,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

from src.features import (
    build_features,
    package_prediction_pipeline,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

SEED = 42

REPORT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)


def load_datasets():
    train = pd.read_csv(DATA_DIR / "orders_train.csv")
    test = pd.read_csv(DATA_DIR / "orders_test.csv")

    X_train = build_features(train)
    X_test = build_features(test)

    y_train = train["cancelled"].astype(int)
    y_test = test["cancelled"].astype(int)

    assert set(y_train.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}
    assert list(X_train.columns) == list(X_test.columns)

    assert not set(train["order_id"]).intersection(
        test["order_id"]
    )

    return train, test, X_train, X_test, y_train, y_test


def build_preprocessor(extra_numeric=None):

    numeric = NUMERIC_FEATURES + (extra_numeric or [])

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline,
         CATEGORICAL_FEATURES),
    ])


def build_pipeline(model, smote=False, extra_numeric=None):

    steps = [
        ("preprocessor", build_preprocessor(extra_numeric))
    ]

    if smote:
        steps.append((
            "smote",
            SMOTE(
                random_state=SEED,
                sampling_strategy=0.5,
            ),
        ))

    steps.append(("model", model))

    return ImbPipeline(steps)


def evaluate(y, probability, threshold=0.5):

    prediction = (probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, prediction, labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(
            y, prediction, zero_division=0
        )),
        "recall": float(recall_score(
            y, prediction, zero_division=0
        )),
        "f1": float(f1_score(
            y, prediction, zero_division=0
        )),
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(
            average_precision_score(y, probability)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def leakage_experiment(train, X_train, y_train, cv):

    print("\nRunning leakage demonstration...", flush=True)

    clean = build_pipeline(
        LogisticRegression(max_iter=2000)
    )

    leaky = build_pipeline(
        LogisticRegression(max_iter=2000),
        extra_numeric=["refund_issued"],
    )

    X_leaky = X_train.assign(
        refund_issued=train["refund_issued"]
    )

    clean_probability = cross_val_predict(
        clean, X_train, y_train,
        cv=cv, method="predict_proba", n_jobs=1,
    )[:, 1]

    leaky_probability = cross_val_predict(
        leaky, X_leaky, y_train,
        cv=cv, method="predict_proba", n_jobs=1,
    )[:, 1]

    results = pd.DataFrame([
        {
            "experiment": "Leakage-free",
            **evaluate(y_train, clean_probability),
        },
        {
            "experiment": "With refund_issued",
            **evaluate(y_train, leaky_probability),
        },
    ])

    results.to_csv(
        REPORT_DIR / "cancellation_leakage_demo.csv",
        index=False,
    )

    print(results.to_string(index=False))

    return results


def model_configurations():

    return {
        "Dummy": (
            build_pipeline(
                DummyClassifier(strategy="prior")
            ),
            {},
        ),

        "Logistic Regression": (
            build_pipeline(
                LogisticRegression(
                    max_iter=2000,
                    random_state=SEED,
                )
            ),
            {
                "model__C": [0.1, 1, 10],
                "model__class_weight": [None, "balanced"],
            },
        ),

        "kNN": (
            build_pipeline(
                KNeighborsClassifier()
            ),
            {
                "model__n_neighbors": [15, 35, 75],
                "model__weights": ["uniform", "distance"],
            },
        ),

        "Pruned Decision Tree": (
            build_pipeline(
                DecisionTreeClassifier(
                    random_state=SEED,
                    class_weight="balanced",
                )
            ),
            {
                "model__max_depth": [3, 5, 8],
                "model__ccp_alpha": [0, 0.001, 0.005],
            },
        ),

        "Random Forest": (
            build_pipeline(
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=SEED,
                    class_weight="balanced",
                    n_jobs=1,
                )
            ),
            {
                "model__max_depth": [5, 10],
                "model__min_samples_leaf": [5, 15],
            },
        ),

        "XGBoost": (
            build_pipeline(
                XGBClassifier(
                    n_estimators=100,
                    learning_rate=0.05,
                    eval_metric="logloss",
                    random_state=SEED,
                    n_jobs=1,
                )
            ),
            {
                "model__max_depth": [2, 4],
                "model__scale_pos_weight": [1, 14.31],
            },
        ),

        "Logistic Regression + SMOTE": (
            build_pipeline(
                LogisticRegression(
                    max_iter=2000,
                    random_state=SEED,
                ),
                smote=True,
            ),
            {
                "model__C": [0.1, 1, 10],
            },
        ),
    }


def compare_models(X_train, y_train, cv):

    results = []
    runs = []
    fitted_models = {}

    for name, (pipeline, parameters) in (
        model_configurations().items()
    ):

        print(f"\nTraining {name}...", flush=True)

        search = GridSearchCV(
            pipeline,
            param_grid=parameters,
            scoring="average_precision",
            cv=cv,
            n_jobs=1,
            refit=True,
            error_score="raise",
        )

        search.fit(X_train, y_train)

        fitted_models[name] = search.best_estimator_

        results.append({
            "model": name,
            "cv_average_precision": float(search.best_score_),
            "best_parameters": json.dumps(search.best_params_),
        })

        for i, params in enumerate(
            search.cv_results_["params"]
        ):
            runs.append({
                "model": name,
                "parameters": json.dumps(params),
                "mean_cv_average_precision": float(
                    search.cv_results_["mean_test_score"][i]
                ),
                "std_cv_average_precision": float(
                    search.cv_results_["std_test_score"][i]
                ),
            })

        print(
            f"Best CV average precision: "
            f"{search.best_score_:.6f}",
            flush=True,
        )

    comparison = pd.DataFrame(results).sort_values(
        "cv_average_precision",
        ascending=False,
    )

    comparison.to_csv(
        REPORT_DIR / "cancellation_model_comparison.csv",
        index=False,
    )

    pd.DataFrame(runs).to_csv(
        REPORT_DIR / "cancellation_hyperparameter_runs.csv",
        index=False,
    )

    return comparison, fitted_models


def manual_gini(y_train):

    counts = y_train.value_counts()

    p0 = float(counts.get(0, 0) / len(y_train))
    p1 = float(counts.get(1, 0) / len(y_train))

    gini = 1 - p0**2 - p1**2

    report = {
        "class_0_count": int(counts.get(0, 0)),
        "class_1_count": int(counts.get(1, 0)),
        "p0": p0,
        "p1": p1,
        "formula": "1 - p0^2 - p1^2",
        "root_gini": gini,
    }

    print("\nManual Gini calculation:")
    print(json.dumps(report, indent=2))

    return report


def optimize_threshold(y, probability, fp_cost, fn_cost):

    rows = []

    thresholds = np.unique(np.concatenate([
        [0.0, 0.5, 1.0],
        probability,
    ]))

    for threshold in thresholds:

        pred = (probability >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()

        cost = fp * fp_cost + fn * fn_cost

        rows.append({
            "threshold": float(threshold),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "business_cost": float(cost),
        })

    table = pd.DataFrame(rows)

    table.to_csv(
        REPORT_DIR / "cancellation_threshold_analysis.csv",
        index=False,
    )

    best = table.sort_values(
        ["business_cost", "threshold"],
        ascending=[True, False],
    ).iloc[0]

    return float(best["threshold"])


def generate_shap(model, X_train, X_test, test):

    print("\nGenerating SHAP explanations...", flush=True)

    background = X_train.sample(
        n=min(30, len(X_train)),
        random_state=SEED,
    )

    sample = X_test.sample(
        n=min(50, len(X_test)),
        random_state=SEED,
    )

    # Explain the model after preprocessing.
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["model"]

    background_encoded = preprocessor.transform(background)
    sample_encoded = preprocessor.transform(sample)

    names = preprocessor.get_feature_names_out()

    def predict_positive(values):
        return classifier.predict_proba(values)[:, 1]

    explainer = shap.Explainer(
        predict_positive,
        background_encoded,
        algorithm="permutation",
        feature_names=list(names),
        seed=SEED,
    )

    explanations = explainer(sample_encoded)

    values = np.asarray(explanations.values)

    # Aggregate encoded columns into original predictors.
    grouped = {}

    for i, name in enumerate(names):

        original = name.split("__", 1)[-1]

        for categorical in CATEGORICAL_FEATURES:
            if original.startswith(categorical + "_"):
                original = categorical
                break

        if original not in grouped:
            grouped[original] = np.zeros(len(sample))

        grouped[original] += values[:, i]

    grouped_values = pd.DataFrame(
        grouped,
        index=sample.index,
    )

    importance = (
        grouped_values.abs().mean()
        .sort_values(ascending=False)
        .rename("mean_absolute_shap")
        .reset_index()
        .rename(columns={"index": "feature"})
    )

    importance.to_csv(
        REPORT_DIR / "cancellation_shap_global.csv",
        index=False,
    )

    importance.head(5).to_csv(
        REPORT_DIR / "cancellation_shap_top5.csv",
        index=False,
    )

    # Select low-, medium- and high-risk examples.
    probabilities = model.predict_proba(sample)[:, 1]
    ranking = np.argsort(probabilities)

    selected = [
        ranking[0],
        ranking[len(ranking) // 2],
        ranking[-1],
    ]

    individual = []

    for risk, position in zip(
        ["Low", "Medium", "High"], selected
    ):

        idx = sample.index[position]

        for feature in grouped_values.columns:

            individual.append({
                "order_id": int(test.loc[idx, "order_id"]),
                "risk_group": risk,
                "predicted_probability": float(
                    probabilities[position]
                ),
                "actual_cancelled": int(
                    test.loc[idx, "cancelled"]
                ),
                "feature": feature,
                "feature_value": str(
                    sample.loc[idx, feature]
                ),
                "shap_value": float(
                    grouped_values.loc[idx, feature]
                ),
            })

    pd.DataFrame(individual).to_csv(
        REPORT_DIR / "cancellation_shap_individual.csv",
        index=False,
    )

    print("\nGlobal SHAP top five:")
    print(importance.head(5).to_string(index=False))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fp-cost", type=float, default=1.0
    )

    parser.add_argument(
        "--fn-cost", type=float, default=5.0
    )

    args = parser.parse_args()

    assert args.fp_cost > 0
    assert args.fn_cost > 0

    print("CANCELLATION-RISK CLASSIFICATION", flush=True)

    (
        train, test,
        X_train, X_test,
        y_train, y_test,
    ) = load_datasets()

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=SEED,
    )

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)
    print("Training cancellation rate:", y_train.mean())
    print("No-skill PR baseline:", y_train.mean())
    print("No-skill ROC-AUC baseline: 0.5")

    leakage_experiment(
        train, X_train, y_train, cv
    )

    gini = manual_gini(y_train)

    comparison, fitted_models = compare_models(
        X_train, y_train, cv
    )

    eligible = comparison[
        comparison["model"] != "Dummy"
    ]

    best_name = eligible.iloc[0]["model"]

    best_model = fitted_models[best_name]

    print("\nModel comparison:")
    print(comparison.to_string(index=False))

    print("\nSelected model:", best_name)

    # Threshold selection uses training-fold predictions only.
    oof_probability = cross_val_predict(
        clone(best_model),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    threshold = optimize_threshold(
        y_train,
        oof_probability,
        args.fp_cost,
        args.fn_cost,
    )

    test_probability = best_model.predict_proba(
        X_test
    )[:, 1]

    test_default = evaluate(
        y_test, test_probability, 0.5
    )

    test_optimized = evaluate(
        y_test, test_probability, threshold
    )

    for result in [test_default, test_optimized]:

        result["business_cost"] = (
            result["fp"] * args.fp_cost
            + result["fn"] * args.fn_cost
        )

    evaluation = pd.DataFrame([
        {"strategy": "Default threshold", **test_default},
        {"strategy": "Optimized threshold", **test_optimized},
    ])

    evaluation.to_csv(
        REPORT_DIR / "cancellation_final_evaluation.csv",
        index=False,
    )

    print("\nFinal test evaluation:")
    print(evaluation.to_string(index=False))

    precision, recall, pr_thresholds = (
        precision_recall_curve(y_test, test_probability)
    )

    pd.DataFrame({
        "precision": precision,
        "recall": recall,
        "threshold": np.append(pr_thresholds, np.nan),
    }).to_csv(
        REPORT_DIR / "cancellation_pr_curve.csv",
        index=False,
    )

    fpr, tpr, roc_thresholds = roc_curve(
        y_test, test_probability
    )

    pd.DataFrame({
        "false_positive_rate": fpr,
        "true_positive_rate": tpr,
        "threshold": roc_thresholds,
    }).to_csv(
        REPORT_DIR / "cancellation_roc_curve.csv",
        index=False,
    )

    # Save the trained model and verify serialization.
    model_path = MODEL_DIR / "cancellation_pipeline.joblib"

    joblib.dump(package_prediction_pipeline(best_model), model_path, compress=3)

    reloaded = joblib.load(model_path)

    np.testing.assert_allclose(
        test_probability,
        reloaded.predict_proba(test)[:, 1],
        rtol=1e-10,
        atol=1e-12,
    )

    summary = {
        "selected_model": best_name,
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "number_of_predictors": X_train.shape[1],
        "training_cancellation_rate": float(y_train.mean()),
        "no_skill_pr_baseline": float(y_train.mean()),
        "no_skill_roc_auc": 0.5,
        "selected_cv_average_precision": float(
            eligible.iloc[0]["cv_average_precision"]
        ),
        "optimized_threshold": threshold,
        "false_positive_cost": args.fp_cost,
        "false_negative_cost": args.fn_cost,
        "default_threshold_results": test_default,
        "optimized_threshold_results": test_optimized,
        "manual_gini": gini,
        "model_size_bytes": model_path.stat().st_size,
        "serialization_verified": True,
    }

    with open(
        REPORT_DIR / "cancellation_final_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(summary, file, indent=2)

    generate_shap(
        best_model, X_train, X_test, test
    )

    print("\nFinal summary:")
    print(json.dumps(summary, indent=2))

    print("\nCLASSIFICATION EXECUTION COMPLETED.")


if __name__ == "__main__":
    main()
    