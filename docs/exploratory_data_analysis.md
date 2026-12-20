# Exploratory Data Analysis (EDA)

## 1. Introduction

Exploratory Data Analysis was performed as part of the
Zomato Order Intelligence Platform to understand data
distributions, operational patterns, relationships
between variables and potential predictive features.

The analysis uses a synthetically generated food
delivery dataset and does not represent actual
Zomato operational data.

## 2. Objectives

- Understand the structure of the processed dataset.
- Examine numerical and categorical distributions.
- Identify relationships between operational variables.
- Analyse delivery time and cancellation patterns.
- Evaluate temporal and geographical trends.
- Identify data quality inconsistencies.
- Support subsequent machine learning development.
- Generate reproducible statistical reports and plots.

## 3. Dataset Overview

| Attribute | Description |
|---|---|
| Dataset | orders_features.csv |
| Total records | 12,000 |
| Unique orders | 12,000 |
| Total columns | 33 |
| Unique cities | 5 |
| Analysis period | January-April 2026 |
| Cancelled orders | 784 |
| Non-cancelled orders | 11,216 |

### Input Dataset

`data/processed/orders_features.csv`

### Analysis Script

`src/exploratory_data_analysis.py`

## 4. Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- VS Code
- Git and GitHub

## 5. Descriptive Statistical Analysis

Descriptive statistics were generated to understand
the central tendency, dispersion and distribution
of numerical variables.

The analysis includes:

- Count
- Mean
- Standard deviation
- Minimum and maximum
- Quartiles
- Categorical frequencies
- Percentage distributions

### Generated Reports

- `reports/eda_numerical_summary.csv`
- `reports/eda_categorical_summary.csv`

## 6. Univariate Analysis

Univariate analysis was conducted to examine
individual numerical and categorical variables.

### 6.1 Numerical Variables

- Number of items
- Order value
- Delivery distance
- Preparation time
- Rider load
- Delivery time
- Value per item

### 6.2 Categorical Variables

- City
- Weather
- Payment mode
- Promotion usage
- Cancellation status

### 6.3 Generated Visualizations

| Visualization | File |
|---|---|
| Items | univariate_items.png |
| Order value | univariate_order_value_inr.png |
| Distance | univariate_distance_km.png |
| Preparation time | univariate_prep_time_min.png |
| Rider load | univariate_rider_load.png |
| Delivery time | univariate_delivery_time_min.png |
| Value per item | univariate_value_per_item.png |
| City | univariate_city.png |
| Weather | univariate_weather.png |
| Payment mode | univariate_payment_mode.png |
| Promotion usage | univariate_promo_used.png |
| Cancellation | univariate_cancelled.png |

All visualizations are stored in `reports/figures/`.

## 7. Bivariate Analysis

Bivariate analysis was performed to examine
relationships between selected operational variables
and business outcomes.

### 7.1 Delivery Time Relationships

- Delivery distance versus delivery time
- Preparation time versus delivery time
- Rider load versus delivery time
- Weather versus delivery time

### 7.2 Cancellation Relationships

- Promotion usage versus cancellation
- Weather versus cancellation

### 7.3 Generated Reports

- `reports/eda_weather_delivery_summary.csv`
- `reports/eda_cancellation_by_promo_used.csv`
- `reports/eda_cancellation_by_weather.csv`

### 7.4 Major Findings

- Delivery distance has a strong positive association
  with recorded delivery time.
- Preparation time is positively associated with
  recorded delivery time.
- Heavy rain has the highest observed cancellation rate.
- Promotional orders have a lower observed
  cancellation rate than non-promotional orders.

These relationships do not establish causation.

## 8. Temporal Analysis

Temporal analysis was conducted using order timestamps
to identify changes in demand and operational outcomes.

### 8.1 Analysis Granularity

- Hourly analysis
- Daily analysis
- Monthly analysis

### 8.2 Evaluated Metrics

- Total orders
- Average recorded delivery time
- Cancellation rate

### 8.3 Generated Reports

- `reports/eda_hourly_summary.csv`
- `reports/eda_daily_summary.csv`
- `reports/eda_monthly_summary.csv`

### 8.4 Monthly Summary

| Month | Orders | Average Delivery Time (min) | Cancellation Rate |
|---|---:|---:|---:|
| January 2026 | 3,176 | 53.76 | 6.36% |
| February 2026 | 2,763 | 54.09 | 6.44% |
| March 2026 | 3,066 | 53.40 | 6.29% |
| April 2026 | 2,995 | 54.26 | 7.05% |

## 9. City-wise Analysis

City-wise analysis was performed to compare
operational performance across geographical regions.

### 9.1 Data Quality Issue Identified

During exploratory analysis, inconsistent city names
were identified.

Examples included:

- Bangalore and Bengaluru
- Hyderabad and hyderabad
- Inconsistent capitalization
- Unnecessary whitespace

These inconsistencies resulted in fragmented
city-level aggregations.

### 9.2 Corrective Action

City name standardization was implemented in:

`src/data_cleaning.py`

The standardization procedure included:

- Removing unnecessary whitespace.
- Converting names to lowercase.
- Normalizing internal whitespace.
- Mapping Bangalore to Bengaluru.
- Applying consistent title capitalization.

The cleaned dataset was regenerated, followed by
feature engineering and exploratory data analysis.

### 9.3 Validation Results

| Validation Metric | Result |
|---|---:|
| Total orders after cleaning | 12,000 |
| Unique cities | 5 |
| Missing city values | 0 |
| Orders represented in city summary | 12,000 |

### 9.4 Corrected City Distribution

| City | Total Orders |
|---|---:|
| Mumbai | 2,652 |
| Pune | 2,443 |
| Bengaluru | 2,416 |
| Delhi | 2,319 |
| Hyderabad | 2,170 |
| Total | 12,000 |

### 9.5 Evaluated City Metrics

- Total orders
- Average order value
- Average recorded delivery time
- Average delivery distance
- Cancellation rate
- Total non-cancelled order value

### Generated Report

`reports/eda_city_summary.csv`

## 10. Correlation Analysis

Pearson correlation analysis was performed to
evaluate linear relationships between selected
numerical variables.

### 10.1 Delivery Time Correlations

| Feature | Pearson Correlation |
|---|---:|
| distance_km | 0.800 |
| is_long_distance | 0.648 |
| prep_time_min | 0.371 |
| rider_load | 0.190 |
| cancelled | 0.172 |
| is_peak_hour | 0.097 |
| order_hour | 0.080 |

### 10.2 Cancellation Correlations

| Feature | Pearson Correlation |
|---|---:|
| delivery_time_min | 0.172 |
| distance_km | 0.159 |
| rider_load | 0.158 |
| is_long_distance | 0.122 |
| promo_used | -0.061 |
| items | 0.040 |
| value_per_item | 0.032 |

### 10.3 Interpretation

Delivery distance demonstrates the strongest observed
linear association with recorded delivery time.

Cancellation has relatively weak individual linear
associations with the examined numerical variables.

Multivariate and nonlinear modelling approaches
should therefore be evaluated.

Correlation does not establish causation.

### 10.4 Generated Outputs

- `reports/eda_correlation_matrix.csv`
- `reports/figures/correlation_heatmap.png`

### 10.5 Correlation Heatmap

**Figure: Pearson Correlation Heatmap** (generated locally; not included in the repository)

## 11. Business Performance Summary

| Metric | Value |
|---|---:|
| Total orders | 12,000 |
| Cancelled orders | 784 |
| Cancellation rate | 6.53% |
| Average order value | INR 1,018.38 |
| Average recorded delivery time | 53.87 minutes |
| Average delivery distance | 4.17 km |
| Average preparation time | 18.21 minutes |
| Non-cancelled order value | INR 11,371,987 |

Numerical averages are calculated using available
non-missing observations.

Non-cancelled order value is not equivalent to
verified revenue or profit.

Detailed business findings and recommendations
are available in:

[Business Insights and Recommendations](business_insights.md)

## 12. Data Leakage Considerations

Features must be selected according to their
availability at the defined prediction time.

For predictions made at order placement:

- Actual delivery time must not be used to predict
  cancellation.
- Final cancellation status must not be used to
  predict delivery time.
- Actual preparation time must be excluded unless
  available at prediction time.
- Future information must not be used as input.
- Data transformations must be fitted on training
  data only.

Recorded delivery times for cancelled orders must
be validated before constructing the regression
training dataset.

## 13. Remaining Data Quality Considerations

Feature engineering retained missing values in
some derived variables.

Observed missing values include:

| Feature | Missing Values |
|---|---:|
| value_per_item | 25 |
| is_long_distance | 495 |

These values require appropriate handling during
model-specific preprocessing.

Missing values must not automatically be replaced
with zero without considering their meaning.

## 14. Generated Deliverables

### Statistical Reports

- eda_numerical_summary.csv
- eda_categorical_summary.csv
- eda_weather_delivery_summary.csv
- eda_cancellation_by_promo_used.csv
- eda_cancellation_by_weather.csv
- eda_hourly_summary.csv
- eda_daily_summary.csv
- eda_monthly_summary.csv
- eda_city_summary.csv
- eda_correlation_matrix.csv

### Visualizations

| Analysis Category | Number of Figures |
|---|---:|
| Univariate analysis | 12 |
| Bivariate analysis | 6 |
| Temporal analysis | 9 |
| City-wise analysis | 6 |
| Correlation heatmap | 1 |
| Total | 34 |

Figures are stored in `reports/figures/`.

## 15. Reproducibility

Execute the following commands from the
repository root with the project environment
activated.

```bash
python src/data_cleaning.py
python src/feature_engineering.py
python src/exploratory_data_analysis.py
```

The scripts regenerate the cleaned dataset,
engineered features, statistical summaries
and exploratory visualizations.

## 16. Limitations

- The dataset is synthetically generated.
- The analysis covers only four months.
- Some numerical and engineered features contain
  missing values.
- Correlation does not establish causation.
- Business findings require real-world validation.
- Predictive usefulness must be evaluated using
  appropriate validation datasets.

## 17. Conclusion

Exploratory Data Analysis established a detailed
understanding of the dataset, operational patterns,
data quality issues and relationships between
selected variables.

The analysis provides a foundation for subsequent
machine learning development, including delivery
time prediction and cancellation risk prediction.
