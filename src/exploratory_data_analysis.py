
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Define project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "orders_train.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Create output directories
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Set visualization style
sns.set_theme(style="whitegrid")

# Load feature-engineered dataset
df = pd.read_csv(DATA_PATH)

# Convert timestamp
df["order_ts"] = pd.to_datetime(
    df["order_ts"], errors="raise"
)
# Verify training-only EDA
assert len(df) == 9600
assert df["order_id"].is_unique

# Generate features for training-only analysis
df["order_hour"] = df["order_ts"].dt.hour
df["order_day"] = df["order_ts"].dt.day
df["day_of_week"] = df["order_ts"].dt.day_of_week
df["order_month"] = df["order_ts"].dt.month

df["is_weekend"] = (
    df["day_of_week"].isin([5, 6])
).astype(int)

df["is_peak_hour"] = (
    df["order_hour"].isin([12, 13, 14, 19, 20, 21, 22])
).astype(int)

df["is_late_night"] = (
    (df["order_hour"] >= 23) |
    (df["order_hour"] <= 4)
).astype(int)

df["value_per_item"] = (
    df["order_value_inr"] /
    df["items"].where(df["items"] > 0)
)

df["is_long_distance"] = (
    df["distance_km"] > 5
).where(df["distance_km"].notna()).astype("Int64")

print("TRAINING-ONLY EDA VERIFIED:", len(df), "orders")

# Display basic dataset information
print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nDataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head().to_string())

print("\nData types:")
print(df.dtypes.to_string())

print("\nDescriptive statistics:")
print(df.describe().to_string())

print("\nMissing values:")
print(df.isna().sum().to_string())

print("\nMissing value percentages:")
print((df.isna().mean() * 100).round(2).to_string())

print("\nUnique order IDs:", df["order_id"].nunique())
print("Duplicate rows:", df.duplicated().sum())

print("\nInitial EDA completed successfully.")


# --------------------------------------------------
# Descriptive Statistical Analysis
# --------------------------------------------------

print("\n" + "=" * 60)
print("DESCRIPTIVE STATISTICAL ANALYSIS")
print("=" * 60)

numerical_columns = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "delivery_time_min",
    "value_per_item"
]

# Numerical summary
numerical_summary = df[numerical_columns].describe().T

numerical_summary["median"] = df[numerical_columns].median()
numerical_summary["skewness"] = df[numerical_columns].skew()
numerical_summary["kurtosis"] = df[numerical_columns].kurtosis()
numerical_summary["missing_count"] = df[numerical_columns].isna().sum()
numerical_summary["missing_pct"] = (
    df[numerical_columns].isna().mean() * 100
)

numerical_summary = numerical_summary.round(2)

print("\nNumerical statistical summary:")
print(numerical_summary.to_string())

# Save numerical summary
numerical_summary.to_csv(
    REPORTS_DIR / "eda_numerical_summary.csv"
)

# Categorical analysis
categorical_columns = [
    "city",
    "weather",
    "payment_mode",
    "promo_used",
    "cancelled"
]

categorical_summary = []

for col in categorical_columns:
    counts = df[col].value_counts(dropna=False)
    percentages = df[col].value_counts(
        normalize=True, dropna=False
    ) * 100

    print(f"\nDistribution of {col}:")
    print(counts.to_string())

    for category, count in counts.items():
        categorical_summary.append({
            "variable": col,
            "category": category,
            "count": count,
            "percentage": round(
                percentages.loc[category], 2
            )
        })

pd.DataFrame(categorical_summary).to_csv(
    REPORTS_DIR / "eda_categorical_summary.csv",
    index=False
)

print("\nStatistical summaries saved successfully.")
print("Descriptive statistical analysis completed.")


# --------------------------------------------------
# Univariate Analysis
# --------------------------------------------------

print("\n" + "=" * 60)
print("UNIVARIATE ANALYSIS")
print("=" * 60)

# Numerical distributions
for col in numerical_columns:

    values = df[col].dropna()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Histogram
    sns.histplot(
        values,
        bins=30,
        kde=True,
        ax=axes[0],
        color="steelblue"
    )

    axes[0].set_title(f"Distribution of {col}")
    axes[0].set_xlabel(col)
    axes[0].set_ylabel("Frequency")

    # Box plot
    sns.boxplot(
        x=values,
        ax=axes[1],
        color="lightblue"
    )

    axes[1].set_title(f"Box Plot of {col}")
    axes[1].set_xlabel(col)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"univariate_{col}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Numerical plot saved: {col}")

# Categorical distributions
for col in categorical_columns:

    counts = df[col].fillna("Missing").astype(str).value_counts()

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        x=counts.index,
        y=counts.values,
        color="steelblue",
        ax=ax
    )

    ax.set_title(f"Distribution of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Number of Orders")

    plt.xticks(rotation=30, ha="right")

    for container in ax.containers:
        ax.bar_label(container, padding=3)

    ax.margins(y=0.12)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"univariate_{col}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Categorical plot saved: {col}")

print("\nAll univariate visualizations saved.")
print("Univariate analysis completed successfully.")

# --------------------------------------------------
# Bivariate Analysis
# --------------------------------------------------

print("\n" + "=" * 60)
print("BIVARIATE ANALYSIS")
print("=" * 60)

# Numerical relationships with delivery time
predictor_columns = [
    "distance_km",
    "prep_time_min",
    "rider_load"
]

for col in predictor_columns:

    plot_data = df[
        [col, "delivery_time_min"]
    ].dropna()

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.regplot(
        data=plot_data,
        x=col,
        y="delivery_time_min",
        scatter_kws={"alpha": 0.2, "s": 12},
        line_kws={"color": "red"},
        ci=None,
        ax=ax
    )

    ax.set_title(f"{col} vs Delivery Time")
    ax.set_xlabel(col)
    ax.set_ylabel("Delivery Time (minutes)")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"bivariate_{col}_delivery_time.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    correlation = plot_data[col].corr(
        plot_data["delivery_time_min"]
    )

    print(f"\n{col} vs delivery time:")
    print("Valid observations:", len(plot_data))
    print("Pearson correlation:", round(correlation, 4))

# Weather vs delivery time
fig, ax = plt.subplots(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="weather",
    y="delivery_time_min",
    ax=ax
)

ax.set_title("Delivery Time by Weather")
ax.set_xlabel("Weather")
ax.set_ylabel("Delivery Time (minutes)")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "bivariate_weather_delivery_time.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

weather_summary = df.groupby(
    "weather", dropna=False
)["delivery_time_min"].agg(
    ["count", "mean", "median", "std"]
).round(2)

print("\nDelivery time by weather:")
print(weather_summary.to_string())

weather_summary.to_csv(
    REPORTS_DIR / "eda_weather_delivery_summary.csv"
)

# Cancellation rate by category
for col in ["promo_used", "weather"]:

    cancellation_summary = df.groupby(
        col, dropna=False
    )["cancelled"].agg(
        total_orders="size",
        valid_outcomes="count",
        cancelled_orders="sum",
        cancellation_rate="mean"
    )

    cancellation_summary["cancellation_rate"] *= 100
    cancellation_summary = cancellation_summary.round(2)

    print(f"\nCancellation rate by {col}:")
    print(cancellation_summary.to_string())

    cancellation_summary.to_csv(
        REPORTS_DIR / f"eda_cancellation_by_{col}.csv"
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        x=cancellation_summary.index.astype(str),
        y=cancellation_summary["cancellation_rate"],
        color="steelblue",
        ax=ax
    )

    ax.set_title(f"Cancellation Rate by {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Cancellation Rate (%)")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f%%", padding=3)

    ax.margins(y=0.15)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"bivariate_{col}_cancellation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

print("\nAll bivariate visualizations saved.")
print("Bivariate analysis completed successfully.")

# --------------------------------------------------
# Temporal Analysis
# --------------------------------------------------

print("\n" + "=" * 60)
print("TEMPORAL ANALYSIS")
print("=" * 60)

# Ensure timestamp is in datetime format
df["order_ts"] = pd.to_datetime(
    df["order_ts"],
    errors="raise"
)

temporal_df = df.copy()

temporal_df["analysis_hour"] = (
    temporal_df["order_ts"].dt.hour
)

temporal_df["analysis_day"] = (
    temporal_df["order_ts"].dt.day_name()
)

temporal_df["analysis_month"] = (
    temporal_df["order_ts"]
    .dt.to_period("M")
    .astype(str)
)

day_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

# Generate temporal statistical summaries
temporal_groups = {
    "hourly": "analysis_hour",
    "daily": "analysis_day",
    "monthly": "analysis_month"
}

for period, col in temporal_groups.items():

    summary = temporal_df.groupby(col).agg(
        total_orders=("order_id", "count"),
        average_delivery_time=("delivery_time_min", "mean"),
        cancelled_orders=("cancelled", "sum"),
        cancellation_rate=("cancelled", "mean")
    )

    summary["cancellation_rate"] *= 100

    if period == "daily":
        summary = summary.reindex(day_order)
    else:
        summary = summary.sort_index()

    summary = summary.round(2)

    print(f"\n{period.title()} order summary:")
    print(summary.to_string())

    summary.to_csv(
        REPORTS_DIR / f"eda_{period}_summary.csv"
    )

    metrics = {
        "total_orders": "Total Orders",
        "average_delivery_time": "Average Delivery Time (minutes)",
        "cancellation_rate": "Cancellation Rate (%)"
    }

    for metric, ylabel in metrics.items():

        fig, ax = plt.subplots(figsize=(11, 6))

        if period == "daily":

            ax.bar(
                summary.index.astype(str),
                summary[metric],
                color="steelblue"
            )

        else:

            ax.plot(
                summary.index,
                summary[metric],
                marker="o",
                linewidth=2,
                color="steelblue"
            )

        ax.set_title(
            f"{period.title()} {ylabel}"
        )

        ax.set_xlabel(period.title())
        ax.set_ylabel(ylabel)

        if period == "hourly":
            ax.set_xticks(range(24))

        if period == "daily":
            ax.tick_params(axis="x", rotation=30)

        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / f"temporal_{period}_{metric}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Temporal plot saved: {period}_{metric}")

print("\nAll temporal summaries saved.")
print("All temporal visualizations saved.")
print("Temporal analysis completed successfully.")


# --------------------------------------------------
# City-wise Analysis
# --------------------------------------------------

print("\n" + "=" * 60)
print("CITY-WISE ANALYSIS")
print("=" * 60)

city_df = df.copy()

# Calculate non-cancelled order value
city_df["non_cancelled_order_value"] = (
    city_df["order_value_inr"].where(
        city_df["cancelled"] == 0
    )
)

# Generate city-wise statistical summary
city_summary = city_df.groupby(
    "city",
    dropna=False
).agg(
    total_orders=("order_id", "count"),
    average_order_value=("order_value_inr", "mean"),
    average_delivery_time=("delivery_time_min", "mean"),
    average_distance=("distance_km", "mean"),
    cancelled_orders=("cancelled", "sum"),
    cancellation_rate=("cancelled", "mean"),
    total_non_cancelled_order_value=(
        "non_cancelled_order_value", "sum"
    )
)

# Convert cancellation rate into percentage
city_summary["cancellation_rate"] *= 100

# Calculate percentage contribution to total orders
city_summary["order_share_percentage"] = (
    city_summary["total_orders"]
    / city_summary["total_orders"].sum()
    * 100
)

# Sort cities by order volume
city_summary = city_summary.sort_values(
    "total_orders",
    ascending=False
).round(2)

print("\nCity-wise performance summary:")
print(city_summary.to_string())

# Validate total order count
assert (
    city_summary["total_orders"].sum() == len(df)
), "City-wise order count mismatch"

# Save city-wise summary
city_summary.to_csv(
    REPORTS_DIR / "eda_city_summary.csv"
)

# Metrics for visualization
city_metrics = {
    "total_orders": "Total Orders",
    "average_order_value": "Average Order Value (INR)",
    "average_delivery_time": "Average Delivery Time (minutes)",
    "average_distance": "Average Delivery Distance (km)",
    "cancellation_rate": "Cancellation Rate (%)",
    "total_non_cancelled_order_value": (
        "Total Non-cancelled Order Value (INR)"
    )
}

# Generate city-wise visualizations
for metric, ylabel in city_metrics.items():

    plot_data = city_summary.sort_values(
        metric,
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(
        plot_data.index.astype(str),
        plot_data[metric],
        color="steelblue",
        edgecolor="black",
        alpha=0.85
    )

    ax.set_title(f"City-wise {ylabel}")
    ax.set_xlabel("City")
    ax.set_ylabel(ylabel)

    ax.tick_params(axis="x", rotation=30)

    ax.grid(axis="y", alpha=0.3)

    ax.ticklabel_format(
        style="plain",
        axis="y"
    )

    ax.margins(y=0.15)

    ax.bar_label(
        bars,
        fmt="%.2f" if metric != "total_orders" else "%.0f",
        padding=3,
        fontsize=8
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"city_{metric}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"City-wise plot saved: {metric}")

print("\nCity-wise summary saved successfully.")
print("All city-wise visualizations saved.")
print("City-wise analysis completed successfully.")

# ============================================================
# CORRELATION ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("CORRELATION ANALYSIS")
print("=" * 60)

correlation_columns = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "delivery_time_min",
    "promo_used",
    "cancelled",
    "order_hour",
    "is_weekend",
    "is_peak_hour",
    "is_late_night",
    "value_per_item",
    "is_long_distance"
]

# Retain available columns
correlation_columns = [
    col for col in correlation_columns
    if col in df.columns
]

correlation_data = df[correlation_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

# Calculate Pearson correlation matrix
correlation_matrix = correlation_data.corr(
    method="pearson"
)

# Save correlation matrix
correlation_matrix.to_csv(
    REPORTS_DIR / "eda_correlation_matrix.csv"
)

print("\nCorrelation matrix:")
print(correlation_matrix.round(3).to_string())

# Generate correlation heatmap
fig, ax = plt.subplots(figsize=(15, 12))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    square=True,
    ax=ax
)

ax.set_title(
    "Pearson Correlation Heatmap",
    fontsize=16,
    fontweight="bold"
)

plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Correlation with delivery time
print("\nCorrelation with delivery time:")
print(
    correlation_matrix["delivery_time_min"]
    .drop("delivery_time_min")
    .sort_values(ascending=False)
    .round(3)
    .to_string()
)

# Correlation with cancellation
print("\nCorrelation with cancellation:")
print(
    correlation_matrix["cancelled"]
    .drop("cancelled")
    .sort_values(ascending=False)
    .round(3)
    .to_string()
)

print("\nCorrelation matrix saved successfully.")
print("Correlation heatmap saved successfully.")
print("Correlation analysis completed successfully.")
