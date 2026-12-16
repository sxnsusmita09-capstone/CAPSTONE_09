
# Data Preprocessing and Feature Engineering

## 1. Objective

The objective of this stage is to transform the raw
synthetic Zomato order dataset into a structured,
validated dataset suitable for exploratory data
analysis and machine learning.

## 2. Raw Data Overview

- Raw dataset: `data/orders.csv`
- Total records: 12,400
- Total columns: 16
- Duplicate records: 400
- Missing values: 1,491
- Data period: January to April 2026

The dataset contains intentionally introduced data
quality issues to simulate real-world business data.

## 3. Data Quality Assessment

Script: `src/data_quality.py`

Report: `reports/data_quality_report.txt`

The assessment included:

- Dataset dimensions
- Column names and data types
- Missing value identification
- Duplicate record identification
- Statistical summaries
- Categorical variable inspection

## 4. Data Preprocessing

Script: `src/data_preprocessing.py`

The preprocessing stage included:

- Removal of 400 duplicate records
- Verification of unique order identifiers
- Standardization of order timestamps
- Identification of missing values
- Inspection of numerical and categorical variables

Two timestamp formats were handled explicitly:

- YYYY-MM-DD HH:MM
- DD/MM/YYYY HH:MM

Explicit format-based parsing prevented incorrect
interpretation of ambiguous day and month values.

Output:
`data/processed/orders_deduplicated.csv`

## 5. Data Cleaning

Script: `src/data_cleaning.py`

The cleaning stage addressed:

- Inconsistent numerical data types
- Currency-formatted order values
- Inconsistent city representations
- Invalid negative distance values
- Invalid zero-item orders
- Missing categorical values
- Missing numerical value indicators

Identified invalid records included:

- Negative distance values: 15
- Zero-item orders: 25

Invalid numerical values were represented as missing
values, with indicators retained for subsequent analysis.

Zero rider load was retained as a potentially valid
operational condition.

Output:
`data/processed/orders_cleaned.csv`

## 6. Feature Engineering

Script: `src/feature_engineering.py`

The following features were created:

| Feature | Description |
|---|---|
| order_hour | Hour of order placement |
| order_day | Day of the month |
| day_of_week | Day of the week |
| order_month | Month of order placement |
| is_weekend | Weekend indicator |
| is_peak_hour | Peak-hour indicator |
| is_late_night | Late-night indicator |
| value_per_item | Order value divided by item count |
| is_long_distance | Long-distance order indicator |

Additional missing-value and invalid-value indicators
were retained from the cleaning stage.

Output:
`data/processed/orders_features.csv`

## 7. Final Dataset Validation

| Validation metric | Result |
|---|---:|
| Total records | 12,000 |
| Total columns | 33 |
| Unique order IDs | 12,000 |
| Duplicate records | 0 |
| Missing timestamps | 0 |
| Infinite numerical values | 0 |

### Remaining Missing Values

| Column | Missing values |
|---|---:|
| items | 25 |
| distance_km | 495 |
| prep_time_min | 360 |
| rider_load | 360 |
| value_per_item | 25 |
| is_long_distance | 495 |

Missing numerical values are retained at this stage
to avoid premature imputation and potential data leakage.

Model-specific imputation will be fitted using training
data only.

## 8. Monthly Order Distribution

| Month | Number of orders |
|---|---:|
| January 2026 | 3,176 |
| February 2026 | 2,763 |
| March 2026 | 3,066 |
| April 2026 | 2,995 |
| Total | 12,000 |

## 9. Reproducibility

Run the following commands from the repository root:

```bash
python src/data_quality.py
python src/data_preprocessing.py
python src/data_cleaning.py
python src/feature_engineering.py
```

The original raw datasets are preserved separately
from the processed datasets.

## 10. Conclusion

The preprocessing and feature engineering pipeline
produced a validated dataset containing 12,000 unique
orders and 33 columns.

The dataset is suitable for exploratory data analysis
and subsequent model-specific preprocessing.

Remaining missing values will be handled according
to the requirements of individual machine learning
tasks.
## Reusable Data Cleaning Function

A reusable data cleaning module was implemented in
`src/cleaning.py` using the function `clean_orders(df)`.

### Purpose

- Improve code modularity and reusability.
- Separate data cleaning logic from file input and output.
- Support consistent preprocessing across future workflows.
- Preserve the existing data cleaning results.

### Functional Equivalence Validation

The reusable cleaning function was tested against the
existing cleaned dataset.

| Validation criterion | Result |
|---|---|
| Original dataset shape | (12000, 24) |
| Reusable function output shape | (12000, 24) |
| Column names and order | Matched |
| Data values | Matched |
| Missing values | Matched |
| Functional equivalence test | PASS |

Validation was performed using
`pandas.testing.assert_frame_equal()` with
`check_dtype=False` after timestamp normalization.

The reusable cleaning function successfully reproduced
the existing cleaned dataset under these comparison
settings without modifying the original data files.


## Feature Engineering Validation

Explicit validation assertions were added to
`src/feature_engineering.py` to improve data
integrity and pipeline reliability.

### Validation Results

| Validation criterion | Result |
|---|---|
| Input dataset validation | PASS |
| Timestamp validation | PASS |
| Output feature validation | PASS |
| Total output records | 12,000 |
| Total output columns | 33 |
| Engineered features | 9 |
| Script execution | Successful |

### Missing Values in Engineered Features

- Time-based features: 0 missing values.
- `value_per_item`: 25 missing values.
- `is_long_distance`: 495 missing values.

Missing values were retained where the derived
features could not be reliably calculated.

### Pandas Compatibility

The deprecated `.dt.dayofweek` accessor was
replaced with `.dt.day_of_week` to improve
compatibility with future pandas versions.

The feature engineering script was successfully
executed after the validation and compatibility
updates, preserving the expected dataset dimensions.
