"""Final diagnostics for Part B Stage 2."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
)

from src.cancellation_classification import (
    load_datasets,
    build_pipeline,
    build_preprocessor,
    SEED,
)


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"


def tree_diagnostics():

    _, _, X_train, _, y_train, _ = load_datasets()

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=SEED,
    )

    rows = []

    for alpha in [0, 0.0001, 0.0005, 0.001, 0.005]:

        pipeline = build_pipeline(
            DecisionTreeClassifier(
                random_state=SEED,
                ccp_alpha=alpha,
            )
        )

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="average_precision",
            n_jobs=1,
        )

        pipeline.fit(X_train, y_train)

        tree = pipeline.named_steps["model"]

        rows.append({
            "ccp_alpha": alpha,
            "tree_depth": tree.get_depth(),
            "leaf_nodes": tree.get_n_leaves(),
            "total_nodes": tree.tree_.node_count,
            "cv_average_precision": scores.mean(),
        })

    results = pd.DataFrame(rows)

    results.to_csv(
        REPORT_DIR / "cancellation_tree_pruning.csv",
        index=False,
    )

    print("\nTREE PRUNING COMPARISON")
    print(results.to_string(index=False))

    # Manual Gini calculation for an actual root split.
    preprocessor = build_preprocessor()

    encoded = preprocessor.fit_transform(X_train)

    tree = DecisionTreeClassifier(
        max_depth=1,
        random_state=SEED,
    )

    tree.fit(encoded, y_train)

    feature_index = tree.tree_.feature[0]
    threshold = tree.tree_.threshold[0]

    feature_name = (
        preprocessor.get_feature_names_out()[feature_index]
    )

    left_mask = encoded[:, feature_index] <= threshold

    right_mask = ~left_mask

    def calculate_gini(target):

        counts = np.bincount(
            np.asarray(target, dtype=int),
            minlength=2,
        )

        probabilities = counts / counts.sum()

        return {
            "class_0": int(counts[0]),
            "class_1": int(counts[1]),
            "records": int(counts.sum()),
            "gini": float(
                1 - np.sum(probabilities ** 2)
            ),
        }

    parent = calculate_gini(y_train)

    left = calculate_gini(y_train[left_mask])

    right = calculate_gini(y_train[right_mask])

    weighted_gini = (
        left["records"] * left["gini"]
        + right["records"] * right["gini"]
    ) / parent["records"]

    gain = parent["gini"] - weighted_gini

    result = {
        "split_feature": str(feature_name),
        "split_threshold_transformed": float(threshold),
        "parent": parent,
        "left_child": left,
        "right_child": right,
        "weighted_child_gini": weighted_gini,
        "gini_reduction": gain,
    }

    np.testing.assert_allclose(
        parent["gini"],
        tree.tree_.impurity[0],
        atol=1e-10,
    )

    with open(
        REPORT_DIR / "cancellation_manual_split_gini.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(result, file, indent=2)

    print("\nMANUAL SPLIT GINI")
    print(json.dumps(result, indent=2))


def generate_plots():

    with open(
        REPORT_DIR / "cancellation_final_summary.json",
        encoding="utf-8",
    ) as file:

        summary = json.load(file)

    roc = pd.read_csv(
        REPORT_DIR / "cancellation_roc_curve.csv"
    )

    pr = pd.read_csv(
        REPORT_DIR / "cancellation_pr_curve.csv"
    )

    importance = pd.read_csv(
        REPORT_DIR / "cancellation_shap_top5.csv"
    )

    comparison = pd.read_csv(
        REPORT_DIR / "cancellation_model_comparison.csv"
    )

    thresholds = pd.read_csv(
        REPORT_DIR / "cancellation_threshold_analysis.csv"
    )

    # ROC curve
    plt.figure(figsize=(8, 6))

    plt.plot(
        roc["false_positive_rate"],
        roc["true_positive_rate"],
        label="XGBoost",
    )

    plt.plot(
        [0, 1], [0, 1],
        linestyle="--",
        label="No skill",
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Cancellation Risk: ROC Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "cancellation_roc_curve.png",
        dpi=150,
    )

    plt.close()

    # Precision-recall curve
    plt.figure(figsize=(8, 6))

    plt.plot(
        pr["recall"],
        pr["precision"],
        label="XGBoost",
    )

    plt.axhline(
        summary["no_skill_pr_baseline"],
        linestyle="--",
        label="Training prevalence baseline",
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Cancellation Risk: Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "cancellation_pr_curve.png",
        dpi=150,
    )

    plt.close()

    # SHAP importance
    plt.figure(figsize=(8, 5))

    importance = importance.sort_values(
        "mean_absolute_shap"
    )

    plt.barh(
        importance["feature"],
        importance["mean_absolute_shap"],
    )

    plt.xlabel("Mean Absolute SHAP Value")
    plt.title("Cancellation Risk: Top Five Features")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "cancellation_shap_top5.png",
        dpi=150,
    )

    plt.close()

    # Model comparison
    plt.figure(figsize=(9, 6))

    comparison = comparison.sort_values(
        "cv_average_precision"
    )

    plt.barh(
        comparison["model"],
        comparison["cv_average_precision"],
    )

    plt.xlabel("CV Average Precision")
    plt.title("Cancellation Model Comparison")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "cancellation_model_comparison.png",
        dpi=150,
    )

    plt.close()

    # Business cost threshold
    plt.figure(figsize=(8, 6))

    plt.plot(
        thresholds["threshold"],
        thresholds["business_cost"],
    )

    plt.axvline(
        summary["optimized_threshold"],
        linestyle="--",
        label="Optimized threshold",
    )

    plt.axvline(
        0.5,
        linestyle=":",
        label="Default threshold",
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Training OOF Business Cost")
    plt.title("Business Cost Threshold Optimization")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "cancellation_business_cost.png",
        dpi=150,
    )

    plt.close()

    # Confusion matrices
    for name, key in [
        ("default", "default_threshold_results"),
        ("optimized", "optimized_threshold_results"),
    ]:

        result = summary[key]

        matrix = np.array([
            [result["tn"], result["fp"]],
            [result["fn"], result["tp"]],
        ])

        plt.figure(figsize=(6, 5))

        plt.imshow(matrix, cmap="Blues")
        plt.colorbar()

        for i in range(2):
            for j in range(2):

                plt.text(
                    j, i, matrix[i, j],
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if matrix[i, j] > matrix.max() / 2
                        else "black"
                    ),
                )

        plt.xticks([0, 1], ["Not cancelled", "Cancelled"])
        plt.yticks([0, 1], ["Not cancelled", "Cancelled"])

        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(f"Confusion Matrix: {name.title()}")
        plt.tight_layout()

        plt.savefig(
            REPORT_DIR / f"cancellation_confusion_{name}.png",
            dpi=150,
        )

        plt.close()

    print("\nAll classification plots generated.")


if __name__ == "__main__":

    tree_diagnostics()
    generate_plots()

    print("\nCLASSIFICATION DIAGNOSTICS COMPLETED.")
    