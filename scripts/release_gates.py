"""Automated data, model and output release gates."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from features import build_features

REPORTS = ROOT / "reports"


def run_gates(data):
    gates = {}

    gates["data_nonempty"] = len(data) > 0
    gates["data_unique_orders"] = bool(
        data.order_id.is_unique
    )
    gates["data_valid_distance"] = bool(
        data.distance_km.gt(0).all()
    )
    gates["data_valid_items"] = bool(
        data["items"].gt(0).all()
    )
    gates["data_valid_target"] = bool(
        data.cancelled.isin([0, 1]).all()
    )

    X = build_features(data)

    gates["data_no_leakage"] = not bool(
        {"cancelled", "refund_issued",
         "delivery_time_min"}.intersection(X.columns)
    )

    eta = joblib.load(
        ROOT / "models/eta_pipeline.joblib"
    )
    cancellation = joblib.load(
        ROOT / "models/cancellation_pipeline.joblib"
    )

    gates["model_feature_schema"] = bool(
        list(X.columns) == list(eta.named_steps["preprocessor"].feature_names_in_)
        and list(X.columns) ==
        list(cancellation.named_steps["preprocessor"].feature_names_in_)
    )

    eta_pred = eta.predict(data)
    risk = cancellation.predict_proba(data)[:, 1]

    valid_eta = (
        data.delivery_time_min.notna()
        & data.cancelled.eq(0)
    )

    mae = float(mean_absolute_error(
        data.loc[valid_eta, "delivery_time_min"],
        eta_pred[valid_eta.to_numpy()]
    ))

    ap = float(average_precision_score(
        data.cancelled, risk
    ))

    gates["model_eta_mae"] = mae <= 6.0
    gates["model_cancellation_ap"] = ap >= 0.20

    gates["output_eta_finite"] = bool(
        np.isfinite(eta_pred).all()
    )
    gates["output_eta_positive"] = bool(
        (eta_pred > 0).all()
    )
    gates["output_probability_valid"] = bool(
        np.isfinite(risk).all()
        and ((risk >= 0) & (risk <= 1)).all()
    )
    gates["output_count"] = bool(
        len(eta_pred) == len(risk) == len(data)
    )

    return {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "gates": gates,
        "failed_gates": [
            name for name, passed in gates.items()
            if not passed
        ],
        "metrics": {
            "eta_mae": mae,
            "cancellation_average_precision": ap
        }
    }


def main():
    REPORTS.mkdir(exist_ok=True)

    test = pd.read_csv(
        ROOT / "data/processed/orders_test.csv"
    )

    passing = run_gates(test)

    corrupted = test.copy()
    corrupted.loc[corrupted.index[0], "distance_km"] = -10

    failing = run_gates(corrupted)

    results = {
        "normal_run": passing,
        "deliberately_corrupted_run": failing
    }

    path = REPORTS / "release_gate_results.json"

    path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(results, indent=2))

    assert passing["status"] == "PASS"
    assert failing["status"] == "FAIL"
    assert "data_valid_distance" in failing["failed_gates"]

    print("\nRELEASE GATE VERIFICATION SUCCESSFUL")


if __name__ == "__main__":
    main()
