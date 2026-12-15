# Part A - Task 6: NumPy Masks and Numerical Validation

## 1. Objective

The objective of this task is to perform numerical
analysis using NumPy Boolean masks and independently
validate the results against equivalent pandas operations.

The analysis is performed separately on the training
and testing datasets generated in Task 5.

## 2. Input datasets

| Dataset | Rows | Columns |
|---|---:|---:|
| Training dataset | 9600 | 39 |
| Testing dataset | 2400 | 39 |
| Total | 12000 | 39 |

Input files:

- `data/processed/orders_train_merged.csv`
- `data/processed/orders_test_merged.csv`

## 3. Methodology

The numerical validation workflow consists of:

1. Loading the merged training and testing datasets.
2. Extracting relevant columns as NumPy arrays.
3. Constructing Boolean masks for conditional analysis.
4. Calculating numerical metrics using NumPy.
5. Independently calculating equivalent metrics using pandas.
6. Comparing the results using an absolute tolerance.
7. Exporting the comparison results to a CSV report.

## 4. Boolean masks

Boolean masks enable conditional selection of records
without requiring explicit row-by-row iteration.

Relevant variables include:

- Order cancellation status
- Promotional usage
- Weather conditions
- City

Cancellation and promotional usage are represented
using binary values of 0 and 1.

Weather categories:

- clear
- rain
- heavy_rain

City categories:

- Bengaluru
- Delhi
- Hyderabad
- Mumbai
- Pune

## 5. Numerical validation

Equivalent NumPy and pandas calculations are compared
using the absolute difference between their results.

Absolute difference:

`abs(numpy_result - pandas_result)`

The numerical tolerance is:

`1e-6`

A comparison passes when its absolute difference
is within the specified tolerance.

## 6. Validation results

| Validation parameter | Result |
|---|---:|
| Training records | 9600 |
| Testing records | 2400 |
| Total comparisons | 28 |
| Passed comparisons | 28 |
| Failed comparisons | 0 |
| Maximum absolute difference | 0.0 |
| Numerical tolerance | 0.000001 |
| Success rate | 100% |

All 28 numerical comparisons passed successfully.

The maximum absolute difference was 0.0, indicating
exact numerical agreement between the reported
NumPy and pandas results.

## 7. City-wise cancellation rates

The testing dataset produced the following
city-wise cancellation rates:

| City | Cancellation rate |
|---|---:|
| Bengaluru | 5.4585% |
| Delhi | 6.0475% |
| Hyderabad | 6.1702% |
| Mumbai | 7.5330% |
| Pune | 7.3222% |

The corresponding NumPy and pandas calculations
produced identical reported results for all five cities.

These results are descriptive statistics for the
synthetic testing dataset.

## 8. Generated files

- `src/numpy_masks.py`
- `reports/numpy_pandas_comparison.csv`
- `reports/numpy_masks.md`

The CSV report contains the detailed numerical
comparison results.

## 9. Reproducibility

Run the following command from the repository root:

```bash
python src/numpy_masks.py
```

Expected validation summary:

- Total comparisons: 28
- Passed comparisons: 28
- Failed comparisons: 0
- Maximum absolute difference: 0.0
- Tolerance: 1e-06

## 10. Conclusion

NumPy Boolean masks were successfully used for
conditional numerical analysis.

All 28 comparisons between NumPy and pandas passed
within the specified numerical tolerance.

The results demonstrate numerical consistency
between the two implementations for the evaluated
metrics.

Task 6 numerical validation has been successfully
completed.