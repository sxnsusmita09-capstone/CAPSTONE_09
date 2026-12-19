"""Responsible AI: city-level model performance audit."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    confusion_matrix,
    average_precision_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import build_features

REPORTS = ROOT / "reports"


def main():

    test = pd.read_csv(
        ROOT / "data/processed/orders_test.csv"
    )

    eta_model = joblib.load(
        ROOT / "models/eta_pipeline.joblib"
    )

    cancellation_model = joblib.load(
        ROOT / "models/cancellation_pipeline.joblib"
    )

    with open(
        REPORTS / "cancellation_final_summary.json",
        encoding="utf-8-sig"
    ) as file:
        summary = json.load(file)

    threshold = summary["optimized_threshold"]

    X = build_features(test)

    test["eta_prediction"] = eta_model.predict(X)

    test["cancel_probability"] = (
        cancellation_model.predict_proba(X)[:, 1]
    )

    test["cancel_prediction"] = (
        test["cancel_probability"] >= threshold
    ).astype(int)

    rows = []

    for city, group in test.groupby("city"):

        eta = group.dropna(
            subset=["delivery_time_min"]
        )

        actual = group["cancelled"]
        predicted = group["cancel_prediction"]

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).ravel()

        rows.append({
            "city": city,
            "records": len(group),
            "eta_records": len(eta),
            "eta_mae": mean_absolute_error(
                eta["delivery_time_min"],
                eta["eta_prediction"]
            ),
            "eta_rmse": np.sqrt(
                mean_squared_error(
                    eta["delivery_time_min"],
                    eta["eta_prediction"]
                )
            ),
            "eta_mean_bias": (
                eta["eta_prediction"]
                - eta["delivery_time_min"]
            ).mean(),
            "actual_cancellation_rate": actual.mean(),
            "predicted_positive_rate": predicted.mean(),
            "average_precision": (
                average_precision_score(
                    actual,
                    group["cancel_probability"]
                )
                if actual.nunique() == 2
                else np.nan
            ),
            "true_positive_rate": (
                tp / (tp + fn)
                if tp + fn else np.nan
            ),
            "false_positive_rate": (
                fp / (fp + tn)
                if fp + tn else np.nan
            ),
            "precision": (
                tp / (tp + fp)
                if tp + fp else np.nan
            ),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        })

    results = pd.DataFrame(rows)

    results.to_csv(
        REPORTS / "fairness_by_city.csv",
        index=False
    )

    gaps = {}

    for metric in [
        "eta_mae",
        "eta_rmse",
        "true_positive_rate",
        "false_positive_rate",
        "predicted_positive_rate",
    ]:
        gaps[metric + "_gap"] = float(
            results[metric].max()
            - results[metric].min()
        )

    audit = {
        "records": len(test),
        "cities": len(results),
        "cancellation_threshold": threshold,
        "subgroup_disparities": gaps,
        "limitations": [
            "Synthetic data only",
            "City is a geographic subgroup",
            "Protected demographic attributes unavailable",
            "Observed disparities do not establish discrimination",
            "No causal fairness claims"
        ]
    }

    with open(
        REPORTS / "fairness_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(audit, file, indent=2)

    print("\n--- FAIRNESS BY CITY ---")
    print(results.round(4).to_string(index=False))

    print("\n--- SUBGROUP DISPARITIES ---")
    print(json.dumps(audit, indent=2))

    assert results["records"].sum() == len(test)
    assert len(results) == 5
    assert test["cancel_probability"].between(0, 1).all()

    print("\nFAIRNESS AUDIT COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
