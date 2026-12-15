
# Part A - Task 7: Statistical Analysis

## 1. Objective

The objective of this task is to perform descriptive
statistical analysis, examine numerical distributions,
evaluate missing values, and identify potential outliers
in the Zomato order dataset.

The analysis is performed on the training dataset to
support subsequent machine learning activities while
avoiding the use of testing data for statistical
threshold estimation.

## 2. Dataset Used

Input dataset:

`data/processed/orders_train_merged.csv`

| Parameter | Value |
|---|---:|
| Training observations | 9600 |
| Original columns | 39 |
| Derived numerical features added | 1 |
| Total columns after feature derivation | 40 |
| Numerical features analysed | 7 |
| Duplicate order IDs | 0 |
| Missing values after preprocessing | 0 |
| Testing dataset used in Task 7 | No |

The testing dataset was excluded from the Task 7
statistical analysis.

## 3. Numerical Features Analysed

The following seven numerical features were selected:

1. `items`
2. `order_value_inr`
3. `distance_km`
4. `prep_time_min`
5. `rider_load`
6. `delivery_time_min`
7. `value_per_item`

### 3.1 Derived Feature

The `value_per_item` feature was calculated using:

    value_per_item = order_value_inr / items

Division was restricted to positive item counts to
prevent division by zero.

The feature was derived within the statistical analysis
workflow without modifying the original input CSV.

## 4. Descriptive Statistical Analysis

The following descriptive statistics were calculated:

- Count
- Mean
- Median
- Standard deviation
- Variance
- Minimum
- Maximum
- Range
- First quartile (Q1)
- Second quartile (Q2)
- Third quartile (Q3)
- Interquartile range (IQR)
- Skewness
- Excess kurtosis
- Missing value count
- Missing value percentage

### 4.1 Descriptive Statistics Summary

| Feature | Mean | Median | Std. Dev. | Minimum | Maximum |
|---|---:|---:|---:|---:|---:|
| items | 3.80 | 4.00 | 3.36 | 1.00 | 39.00 |
| order_value_inr | 1028.37 | 713.00 | 2750.01 | 60.00 | 39937.00 |
| distance_km | 4.12 | 3.54 | 2.69 | 0.40 | 18.00 |
| prep_time_min | 18.17 | 18.20 | 5.92 | 4.00 | 40.40 |
| rider_load | 2.00 | 2.00 | 1.40 | 0.00 | 9.00 |
| delivery_time_min | 53.75 | 52.00 | 14.42 | 15.60 | 124.70 |
| value_per_item | 223.24 | 215.67 | 89.36 | 41.75 | 1536.04 |

Each numerical feature contains 9600 valid observations.

The complete descriptive statistics are available in:

`reports/statistical_descriptive_summary.csv`

## 5. Distribution Analysis

Skewness and excess kurtosis were calculated to
evaluate the asymmetry and tail characteristics
of numerical distributions.

### 5.1 Skewness and Kurtosis Results

| Feature | Skewness | Excess Kurtosis | Distribution Shape | Kurtosis Type |
|---|---:|---:|---|---|
| items | 6.2904 | 53.0893 | Strongly right-skewed | Leptokurtic |
| order_value_inr | 10.2496 | 111.3347 | Strongly right-skewed | Leptokurtic |
| distance_km | 1.3337 | 2.4303 | Strongly right-skewed | Leptokurtic |
| prep_time_min | 0.1187 | -0.0307 | Approximately symmetric | Approximately mesokurtic |
| rider_load | 0.6976 | 0.4561 | Moderately right-skewed | Approximately mesokurtic |
| delivery_time_min | 0.7266 | 0.8197 | Moderately right-skewed | Leptokurtic |
| value_per_item | 5.4721 | 53.3399 | Strongly right-skewed | Leptokurtic |

The distribution classifications follow the thresholds
implemented in the statistical analysis script.

### 5.2 Interpretation

- Order value exhibits the highest positive skewness
  and excess kurtosis among the analysed features.
- Items and value per item also exhibit substantial
  positive skewness and heavy-tail characteristics.
- Preparation time is approximately symmetric.
- Delivery time and rider load are moderately
  right-skewed.
- Distance exhibits a positively skewed distribution.

These findings suggest that extreme observations
may influence mean-based statistical summaries.

The complete distribution analysis is available in:

`reports/statistical_distribution_summary.csv`

## 6. Missing Value Analysis

Missing values were evaluated across all 40 columns
of the training analysis dataset.

| Parameter | Result |
|---|---:|
| Training observations | 9600 |
| Columns evaluated | 40 |
| Remaining missing values | 0 |
| Missing value percentage | 0.00% |

The results confirm that no missing values remain
in the dataset used for Task 7.

Previously generated missing-value indicator columns
are retained to preserve information about missingness
before imputation.

The complete missing value report is available in:

`reports/statistical_missing_values.csv`

## 7. Outlier Detection Using the IQR Method

Potential numerical outliers were identified using
the interquartile range method.

### 7.1 Methodology

The interquartile range was calculated as:

    IQR = Q3 - Q1

The lower and upper outlier fences were calculated as:

    Lower fence = Q1 - 1.5 * IQR

    Upper fence = Q3 + 1.5 * IQR

An observation was identified as a potential outlier
when its value was below the lower fence or above
the upper fence.

All thresholds were calculated using the training
dataset.

### 7.2 IQR Thresholds

| Feature | Q1 | Q3 | IQR | Lower Fence | Upper Fence |
|---|---:|---:|---:|---:|---:|
| items | 2.00 | 5.00 | 3.00 | -2.50 | 9.50 |
| order_value_inr | 408.00 | 1064.00 | 656.00 | -576.00 | 2048.00 |
| distance_km | 2.20 | 5.42 | 3.22 | -2.63 | 10.25 |
| prep_time_min | 14.10 | 22.10 | 8.00 | 2.10 | 34.10 |
| rider_load | 1.00 | 3.00 | 2.00 | -2.00 | 6.00 |
| delivery_time_min | 43.60 | 62.20 | 18.60 | 15.70 | 90.10 |
| value_per_item | 177.83 | 255.04 | 77.22 | 62.00 | 370.87 |

The displayed thresholds are rounded for readability.
Outlier calculations use the original numerical
precision.

Negative lower fences are valid mathematical results
of the IQR method and do not represent negative
observed values.

### 7.3 Outlier Counts and Percentages

| Feature | Lower Outliers | Upper Outliers | Total Outliers | Outlier Percentage |
|---|---:|---:|---:|---:|
| items | 0 | 101 | 101 | 1.05% |
| order_value_inr | 0 | 130 | 130 | 1.35% |
| distance_km | 0 | 327 | 327 | 3.41% |
| prep_time_min | 0 | 58 | 58 | 0.60% |
| rider_load | 0 | 46 | 46 | 0.48% |
| delivery_time_min | 1 | 178 | 179 | 1.86% |
| value_per_item | 14 | 139 | 153 | 1.59% |
| Total occurrences | 15 | 979 | 994 | - |

The outlier percentage was calculated as:

    Outlier percentage =
        (Total outliers / Valid observations) * 100

A total of 994 feature-level outlier occurrences
were identified.

This does not represent 994 unique orders because
an individual order may contain outliers across
multiple numerical features.

### 7.4 Outlier Treatment Strategy

The selected treatment strategy is:

`flag_only`

Potential outliers were identified and reported
without deleting, clipping, or replacing observations
during Task 7.

This strategy preserves potentially meaningful
extreme observations for subsequent analysis,
including anomaly detection.

Statistical outliers should not automatically be
considered confirmed anomalies or fraudulent orders.

### 7.5 Outlier Interpretation

- Distance has the highest outlier percentage
  at approximately 3.41%.
- Rider load has the lowest outlier percentage
  at approximately 0.48%.
- Upper outlier occurrences substantially exceed
  lower outlier occurrences.
- Extreme order values may influence the mean
  and variance of order value.
- All 9600 training observations were retained.

The complete outlier analysis is available in:

`reports/statistical_outlier_summary.csv`

## 8. Data Leakage Prevention

The Task 7 statistical analysis uses only the
training dataset.

Descriptive statistics, distribution characteristics,
and IQR thresholds were calculated without using
testing observations.

The testing dataset was not used for threshold
estimation or statistical treatment decisions
within this task.

The original train-test separation was preserved.

## 9. Generated Deliverables

### 9.1 Python Implementation

`src/statistical_analysis.py`

### 9.2 Statistical Reports

1. `reports/statistical_descriptive_summary.csv`
2. `reports/statistical_distribution_summary.csv`
3. `reports/statistical_missing_values.csv`
4. `reports/statistical_outlier_summary.csv`

### 9.3 Documentation

`reports/statistical_analysis.md`

## 10. Reproducibility

Execute the following command from the repository root:

    python src/statistical_analysis.py

The script generates the four statistical analysis
CSV reports in the `reports/` directory.

## 11. Final Validation Summary

| Validation Check | Result |
|---|---|
| Training observations | 9600 |
| Total analysis columns | 40 |
| Numerical features analysed | 7 |
| Remaining missing values | 0 |
| Duplicate order IDs | 0 |
| CSV reports generated | 4 |
| Descriptive statistics verified | Passed |
| Skewness and kurtosis verified | Passed |
| Missing value analysis verified | Passed |
| IQR thresholds verified | Passed |
| Outlier counts verified | Passed |
| Outlier treatment | Flag only |
| Rows removed | 0 |
| Testing dataset used in Task 7 | No |
| Script execution | Successful |

## 12. Conclusion

Task 7 successfully performed descriptive statistical
analysis, distribution analysis, missing value
assessment, and IQR-based outlier identification.

Several numerical features exhibit positive skewness
and heavy-tail characteristics, particularly order
value, items, and value per item.

The IQR method identified 994 feature-level outlier
occurrences across the seven numerical features.

All 9600 training observations were retained, and
no remaining missing values or duplicate order IDs
were identified in the analysis dataset.

The generated statistical reports provide a foundation
for subsequent machine learning and anomaly detection
activities.

Task 7 statistical analysis and numerical verification
have been successfully completed.

