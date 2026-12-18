import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

SEED = 42
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)

FEATURES = [
    "items",
    "order_value_inr"
]


def evaluate(name, truth, predictions):

    tn, fp, fn, tp = confusion_matrix(
        truth, predictions, labels=[0, 1]
    ).ravel()

    return {
        "method": name,
        "flagged_orders": int(predictions.sum()),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "precision": float(
            precision_score(
                truth, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                truth, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                truth, predictions, zero_division=0
            )
        )
    }


def main():

    orders = pd.read_csv("data/orders.csv")
    truth = pd.read_csv("data/anomaly_truth.csv")

    original_count = len(orders)

    orders = orders.drop_duplicates()

    assert orders.order_id.is_unique

    orders["items"] = pd.to_numeric(
        orders["items"], errors="coerce"
    )

    orders["order_value_inr"] = pd.to_numeric(
        orders["order_value_inr"]
        .astype(str)
        .str.replace(
            r"(?i)INR|Rs\.?|,|\s|₹",
            "",
            regex=True
        ),
        errors="coerce"
    )

    orders.loc[
        orders["items"] <= 0, "items"
    ] = np.nan

    orders.loc[
        orders["order_value_inr"] <= 0,
        "order_value_inr"
    ] = np.nan

    orders = orders.reset_index(drop=True)

    truth_ids = set(truth.order_id)

    assert truth_ids.issubset(
        set(orders.order_id)
    )

    y_true = orders.order_id.isin(
        truth_ids
    ).astype(int).to_numpy()

    missing_counts = (
        orders[FEATURES].isna().sum().to_dict()
    )

    X = orders[FEATURES].copy()

    X = X.fillna(X.median())

    assert X.notna().all().all()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Z-score anomaly detection.
    z_predictions = (
        np.abs(X_scaled) > 3
    ).any(axis=1).astype(int)

    # IQR anomaly detection.
    q1 = X.quantile(0.25)
    q3 = X.quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    iqr_predictions = (
        (X < lower) | (X > upper)
    ).any(axis=1).astype(int).to_numpy()

    results = [
        evaluate(
            "Z-score", y_true, z_predictions
        ),
        evaluate(
            "IQR", y_true, iqr_predictions
        )
    ]

    predictions_df = pd.DataFrame({
        "order_id": orders.order_id,
        "items": X["items"],
        "order_value_inr": X["order_value_inr"],
        "actual_anomaly": y_true,
        "zscore_anomaly": z_predictions,
        "iqr_anomaly": iqr_predictions
    })

    sensitivity = []

    for contamination in [0.005, 0.01, 0.02]:

        model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=SEED,
            n_jobs=-1
        )

        predictions = (
            model.fit_predict(X_scaled) == -1
        ).astype(int)

        name = (
            f"Isolation Forest "
            f"({contamination * 100:g}%)"
        )

        metrics = evaluate(
            name, y_true, predictions
        )

        metrics["contamination"] = contamination

        sensitivity.append(metrics)

        predictions_df[
            f"isolation_{contamination}"
        ] = predictions

        predictions_df[
            f"anomaly_score_{contamination}"
        ] = -model.score_samples(X_scaled)

        if contamination == 0.01:
            results.append(metrics)

    comparison = pd.DataFrame(results)

    sensitivity_df = pd.DataFrame(sensitivity)

    comparison.to_csv(
        REPORTS / "anomaly_method_comparison.csv",
        index=False
    )

    sensitivity_df.to_csv(
        REPORTS / "anomaly_contamination_sensitivity.csv",
        index=False
    )

    predictions_df.to_csv(
        REPORTS / "anomaly_order_predictions.csv",
        index=False
    )

    thresholds = pd.DataFrame({
        "feature": FEATURES,
        "mean": X.mean().values,
        "std": X.std(ddof=0).values,
        "q1": q1.values,
        "q3": q3.values,
        "iqr": iqr.values,
        "lower_iqr": lower.values,
        "upper_iqr": upper.values
    })

    thresholds.to_csv(
        REPORTS / "anomaly_detection_thresholds.csv",
        index=False
    )

    all_candidates = pd.concat([
        comparison[
            comparison.method.isin(["Z-score", "IQR"])
        ],
        sensitivity_df
    ], ignore_index=True)

    best = all_candidates.sort_values(
        ["f1", "recall", "precision"],
        ascending=False
    ).iloc[0]

    summary = {
        "original_order_count": original_count,
        "unique_order_count": len(orders),
        "ground_truth_anomalies": int(y_true.sum()),
        "ground_truth_prevalence": float(y_true.mean()),
        "features": FEATURES,
        "missing_or_invalid_values": {
            k: int(v)
            for k, v in missing_counts.items()
        },
        "contamination_levels": [
            0.005, 0.01, 0.02
        ],
        "recommended_candidate": str(best["method"]),
        "candidate_precision": float(best["precision"]),
        "candidate_recall": float(best["recall"]),
        "candidate_f1": float(best["f1"]),
        "selection_criterion": "Highest F1",
        "evaluation_scope": "Retrospective full dataset",
        "random_seed": SEED
    }

    (
        REPORTS / "anomaly_detection_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n--- ANOMALY METHOD COMPARISON ---")
    print(comparison.round(6).to_string(index=False))

    print("\n--- CONTAMINATION SENSITIVITY ---")
    print(sensitivity_df.round(6).to_string(index=False))

    print("\n--- FINAL SUMMARY ---")
    print(json.dumps(summary, indent=2))

    print("\nANOMALY DETECTION COMPLETED")


if __name__ == "__main__":
    main()
