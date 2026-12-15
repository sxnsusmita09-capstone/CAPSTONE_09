"""
Part A - Task 7: Statistical Analysis

Perform descriptive statistical analysis on the training
dataset, including distribution characteristics,
missing values and IQR-based outlier detection.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# File paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "processed" / "orders_train_merged.csv"
)

REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Numerical columns
# --------------------------------------------------

NUMERIC_COLUMNS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "delivery_time_min",
    "value_per_item",
]


# --------------------------------------------------
# Load and validate training dataset
# --------------------------------------------------

def load_data():

    df = pd.read_csv(DATA_PATH)

    assert len(df) == 9600, "Unexpected training row count."

    assert df["order_id"].is_unique, "Duplicate order IDs."

    # Reconstruct the original engineered feature.
    df["value_per_item"] = (
        df["order_value_inr"] /
        df["items"].where(df["items"] > 0)
    )

    missing_columns = [
        col for col in NUMERIC_COLUMNS
        if col not in df.columns
    ]

    assert not missing_columns, (
        f"Missing required columns: {missing_columns}"
    )

    assert df["value_per_item"].notna().all(), (
        "Missing values detected in value_per_item."
    )

    return df


# --------------------------------------------------
# Descriptive statistics
# --------------------------------------------------

def descriptive_statistics(df):

    numeric = df[NUMERIC_COLUMNS]

    summary = numeric.describe().T

    summary["median"] = numeric.median()

    summary["variance"] = numeric.var(ddof=1)

    summary["range"] = numeric.max() - numeric.min()

    summary["iqr"] = (
        numeric.quantile(0.75) -
        numeric.quantile(0.25)
    )

    summary["skewness"] = numeric.skew()

    summary["kurtosis"] = numeric.kurtosis()

    summary["missing_count"] = numeric.isna().sum()

    summary["missing_pct"] = (
        numeric.isna().mean() * 100
    )

    summary.index.name = "feature"

    return summary


# --------------------------------------------------
# Missing-value analysis
# --------------------------------------------------

def missing_value_analysis(df):

    summary = pd.DataFrame({
        "data_type": df.dtypes.astype(str),
        "total_rows": len(df),
        "missing_count": df.isna().sum(),
        "missing_pct": df.isna().mean() * 100,
        "non_missing_count": df.notna().sum(),
    })

    summary.index.name = "feature"

    return summary


# --------------------------------------------------
# IQR-based outlier analysis
# --------------------------------------------------

def outlier_analysis(df):

    results = []

    for col in NUMERIC_COLUMNS:

        values = df[col].dropna()

        q1 = values.quantile(0.25)

        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr

        upper = q3 + 1.5 * iqr

        lower_mask = values < lower

        upper_mask = values > upper

        outlier_mask = lower_mask | upper_mask

        outlier_count = int(outlier_mask.sum())

        results.append({
            "feature": col,
            "valid_observations": len(values),
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_fence": lower,
            "upper_fence": upper,
            "lower_outliers": int(lower_mask.sum()),
            "upper_outliers": int(upper_mask.sum()),
            "total_outliers": outlier_count,
            "outlier_pct": (
                outlier_count / len(values) * 100
                if len(values) > 0 else np.nan
            ),
            "treatment": "flag_only",
        })

    return pd.DataFrame(results)


# --------------------------------------------------
# Distribution interpretation
# --------------------------------------------------

def distribution_analysis(df):

    results = []

    for col in NUMERIC_COLUMNS:

        values = df[col].dropna()

        skewness = values.skew()

        kurtosis = values.kurtosis()

        if pd.isna(skewness):
            shape = "Undefined"

        elif skewness > 1:
            shape = "Strongly right-skewed"

        elif skewness > 0.5:
            shape = "Moderately right-skewed"

        elif skewness < -1:
            shape = "Strongly left-skewed"

        elif skewness < -0.5:
            shape = "Moderately left-skewed"

        else:
            shape = "Approximately symmetric"

        if pd.isna(kurtosis):
            tail_type = "Undefined"

        elif kurtosis > 0.5:
            tail_type = "Leptokurtic"

        elif kurtosis < -0.5:
            tail_type = "Platykurtic"

        else:
            tail_type = "Approximately mesokurtic"

        results.append({
            "feature": col,
            "mean": values.mean(),
            "median": values.median(),
            "skewness": skewness,
            "excess_kurtosis": kurtosis,
            "distribution_shape": shape,
            "kurtosis_type": tail_type,
        })

    return pd.DataFrame(results)


# --------------------------------------------------
# Validate statistical results
# --------------------------------------------------

def validate_results(df, descriptive, missing, outliers,
                     distributions):

    assert len(df) == 9600

    assert df["order_id"].is_unique

    assert len(descriptive) == len(NUMERIC_COLUMNS)

    assert len(outliers) == len(NUMERIC_COLUMNS)

    assert len(distributions) == len(NUMERIC_COLUMNS)

    assert len(missing) == df.shape[1]

    assert np.isfinite(
        df[NUMERIC_COLUMNS].to_numpy(dtype=float)
    ).all(), "Missing or infinite numerical values."

    assert (outliers["total_outliers"] >= 0).all()

    assert (
        outliers["total_outliers"] <=
        outliers["valid_observations"]
    ).all()

    assert (
        outliers["lower_outliers"] +
        outliers["upper_outliers"] ==
        outliers["total_outliers"]
    ).all()

    assert (
        outliers["outlier_pct"].between(0, 100)
    ).all()

    assert (
        missing["missing_count"] +
        missing["non_missing_count"] == len(df)
    ).all()

    assert (
        descriptive["count"] +
        descriptive["missing_count"] == len(df)
    ).all()

    print("\nAll statistical validation assertions passed.")


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():

    print("=" * 70)

    print("TASK 7: STATISTICAL ANALYSIS")

    print("=" * 70)

    df = load_data()

    print("\nTraining dataset shape:", df.shape)

    print("Numerical features:", len(NUMERIC_COLUMNS))

    descriptive = descriptive_statistics(df)

    missing = missing_value_analysis(df)

    outliers = outlier_analysis(df)

    distributions = distribution_analysis(df)

    validate_results(
        df,
        descriptive,
        missing,
        outliers,
        distributions,
    )

    # Save statistical reports.

    descriptive.to_csv(
        REPORT_DIR / "statistical_descriptive_summary.csv"
    )

    missing.to_csv(
        REPORT_DIR / "statistical_missing_values.csv"
    )

    outliers.to_csv(
        REPORT_DIR / "statistical_outlier_summary.csv",
        index=False,
    )

    distributions.to_csv(
        REPORT_DIR / "statistical_distribution_summary.csv",
        index=False,
    )

    print("\nDESCRIPTIVE STATISTICS")

    print(descriptive.round(4).to_string())

    print("\nMISSING-VALUE ANALYSIS")

    print(missing.round(4).to_string())

    print("\nIQR-BASED OUTLIER ANALYSIS")

    print(outliers.round(4).to_string(index=False))

    print("\nDISTRIBUTION ANALYSIS")

    print(distributions.round(4).to_string(index=False))

    print("\n" + "=" * 70)

    print("VALIDATION SUMMARY")

    print("=" * 70)

    print("Training observations:", len(df))

    print("Total columns:", df.shape[1])

    print("Numerical features analysed:", len(NUMERIC_COLUMNS))

    print("Missing values:", df.isna().sum().sum())

    print("Duplicate order IDs:", df["order_id"].duplicated().sum())

    print("Reports generated: 4")

    print("Outlier treatment: Flag only")

    print("Rows removed: 0")

    print("Testing dataset used: No")

    print("\nTask 7 statistical analysis completed successfully.")


if __name__ == "__main__":
    main()
    