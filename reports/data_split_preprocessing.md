# Part A – Task 4: Split, Outliers and Imputation

## Objective

Prepare reproducible training and testing datasets using
training-only preprocessing statistics to prevent test-set
information leakage.

## Methodology

- Input: `data/processed/orders_cleaned.csv`
- Train-test split: 80:20
- Random seed: 42
- Stratification variable: `cancelled`
- Outlier detection: 1.5 × IQR rule
- Numerical imputation: training-only median
- Weather imputation: training-only mode
- Outlier treatment: flagging without deletion or clipping

## Training-only imputation parameters

| Feature | Imputation value |
|---|---:|
| items | 4.00 |
| distance_km | 3.54 |
| prep_time_min | 18.20 |
| rider_load | 2.00 |
| order_value_inr | 713.00 |
| weather | clear |

## Outlier assessment

| Feature | Training | Testing |
|---|---:|---:|
| items | 101 | 19 |
| distance_km | 284 | 74 |
| prep_time_min | 50 | 10 |
| rider_load | 46 | 9 |
| order_value_inr | 130 | 27 |
| Total feature-level flags | 611 | 139 |

## Validation results

| Metric | Training | Testing |
|---|---:|---:|
| Number of orders | 9600 | 2400 |
| Number of columns | 29 | 29 |
| Missing values | 0 | 0 |
| Cancellation rate | 6.531% | 6.542% |
| Unique order IDs | True | True |

- Total orders retained: 12,000
- Overlapping order IDs: 0
- All validation assertions passed.

## Generated files

- `src/data_split.py`
- `data/processed/orders_train.csv`
- `data/processed/orders_test.csv`
- `data/processed/preprocessing_parameters.json`

## Reproducibility

Execute from the repository root:

`python src/data_split.py`

## Conclusion

The stratified train-test split, outlier flagging and
missing-value imputation were completed successfully.

Preprocessing parameters were calculated exclusively
from training data and applied consistently to both
partitions.

Outliers were retained to preserve potentially useful
information for subsequent anomaly detection.

For subsequent cross-validation, preprocessing parameters
must be fitted independently within each training fold.

Features unavailable at prediction time must be excluded
from predictive models.