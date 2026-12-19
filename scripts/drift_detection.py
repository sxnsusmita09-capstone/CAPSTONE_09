"""Feature drift monitoring using KS and PSI."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

FEATURES = [
    "distance_km",
    "order_value_inr",
    "prep_time_min",
    "rider_load",
    "items",
]


def calculate_psi(reference, current, bins=10):
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    edges = np.unique(
        np.quantile(reference, np.linspace(0, 1, bins + 1))
    )

    edges = np.concatenate(
        ([-np.inf], edges[1:-1], [np.inf])
    )

    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]

    epsilon = 1e-6

    ref_pct = ref_counts / ref_counts.sum()
    cur_pct = cur_counts / cur_counts.sum()

    ref_pct = np.maximum(ref_pct, epsilon)
    cur_pct = np.maximum(cur_pct, epsilon)

    ref_pct /= ref_pct.sum()
    cur_pct /= cur_pct.sum()

    return float(np.sum(
        (cur_pct - ref_pct)
        * np.log(cur_pct / ref_pct)
    ))


def psi_status(value):
    if value >= 0.25:
        return "SIGNIFICANT_DRIFT"
    if value >= 0.10:
        return "MODERATE_DRIFT"
    return "STABLE"


def compare(reference, current, scenario):
    rows = []

    for feature in FEATURES:
        ref = reference[feature].dropna()
        cur = current[feature].dropna()

        ks = ks_2samp(ref, cur)
        psi = calculate_psi(ref, cur)

        rows.append({
            "scenario": scenario,
            "feature": feature,
            "reference_mean": float(ref.mean()),
            "current_mean": float(cur.mean()),
            "ks_statistic": float(ks.statistic),
            "ks_p_value": float(ks.pvalue),
            "ks_drift": bool(ks.pvalue < 0.05),
            "psi": psi,
            "psi_status": psi_status(psi),
            "drift_alert": bool(
                ks.pvalue < 0.05 or psi >= 0.25
            ),
        })

    return pd.DataFrame(rows)


def main():
    REPORTS.mkdir(exist_ok=True)

    train = pd.read_csv(
        ROOT / "data/processed/orders_train.csv"
    )

    test = pd.read_csv(
        ROOT / "data/processed/orders_test.csv"
    )

    shifted = test.copy()

    shifted["distance_km"] *= 1.75
    shifted["order_value_inr"] *= 1.50
    shifted["prep_time_min"] += 10
    shifted["rider_load"] += 3

    normal_results = compare(
        train, test, "normal_test"
    )

    shifted_results = compare(
        train, shifted, "shifted_test"
    )

    results = pd.concat(
        [normal_results, shifted_results],
        ignore_index=True
    )

    results.to_csv(
        REPORTS / "drift_detection_results.csv",
        index=False
    )

    print("\n--- DRIFT DETECTION RESULTS ---")

    print(results[
        [
            "scenario",
            "feature",
            "ks_statistic",
            "ks_p_value",
            "psi",
            "psi_status",
            "drift_alert",
        ]
    ].to_string(index=False))

    chart = results.pivot(
        index="feature",
        columns="scenario",
        values="psi"
    )

    ax = chart.plot(
        kind="bar",
        figsize=(10, 6)
    )

    ax.axhline(
        0.10,
        linestyle="--",
        label="Moderate drift"
    )

    ax.axhline(
        0.25,
        linestyle=":",
        label="Significant drift"
    )

    ax.set_title("Feature Drift: Normal vs Shifted Data")
    ax.set_ylabel("Population Stability Index")
    ax.set_xlabel("Feature")
    ax.legend()

    plt.xticks(rotation=25)
    plt.tight_layout()

    plt.savefig(
        REPORTS / "drift_psi_comparison.png",
        dpi=150
    )

    plt.close()

    assert np.isfinite(results["psi"]).all()

    assert shifted_results["drift_alert"].sum() > (
        normal_results["drift_alert"].sum()
    )

    print("\nNormal data alerts:",
          normal_results["drift_alert"].sum())

    print("Shifted data alerts:",
          shifted_results["drift_alert"].sum())

    print("\nDRIFT DETECTION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
