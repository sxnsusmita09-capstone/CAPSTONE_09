
# Part A - Task 5: Merge with Named Indicators

## 1. Objective

Integrate restaurant-level and customer-level information
into the preprocessed training and testing datasets while
preserving order-level integrity and the existing
train-test separation.

## 2. Input datasets

| Dataset | Rows | Columns |
|---|---:|---:|
| orders_train.csv | 9600 | 29 |
| orders_test.csv | 2400 | 29 |
| restaurants.csv | 240 | 5 |
| customers.csv | 1800 | 6 |

## 3. Merge methodology

The training and testing datasets were processed separately.

Restaurant information was integrated using restaurant_id
as the merge key.

Customer information was integrated using customer_id
as the merge key.

The merge methodology included:

- Left joins to preserve all order records.
- Many-to-one relationship validation.
- Named merge indicators to assess matching completeness.
- Validation of restaurant and customer identifiers.
- Validation of customer city consistency.
- Removal of redundant customer city information.
- Preservation of the existing train-test separation.

## 4. Additional information

Restaurant-level features:

- cuisine
- rating
- avg_prep_min
- price_tier

Customer-level features:

- monthly_orders
- avg_order_value_inr
- promo_share
- late_night_share

Named merge indicators provide additional information
about the matching status of records during integration.

The total number of columns increased from 29 to 39.

## 5. Merge results

| Dataset | Original shape | Merged shape |
|---|---|---|
| Training | (9600, 29) | (9600, 39) |
| Testing | (2400, 29) | (2400, 39) |

Total orders before merging: 12000

Total orders after merging: 12000

Order retention: 100%

Additional columns: 10

## 6. Independent validation results

| Validation check | Result |
|---|---|
| Training rows | 9600 |
| Testing rows | 2400 |
| Total orders | 12000 |
| Overlapping order IDs | 0 |
| Training missing values | 0 |
| Testing missing values | 0 |
| Training unique order IDs | True |
| Testing unique order IDs | True |
| Identical column structure | True |

All merge validation assertions passed.

## 7. Data leakage considerations

Training and testing datasets were merged independently
to preserve the original train-test separation.

The customer-level and restaurant-level attributes were
generated separately in the synthetic data generation
script.

No order IDs overlap between the training and testing
datasets.

However, the absence of overlapping order IDs does not
guarantee the absence of all forms of data leakage.

For subsequent predictive modelling:

- Exclude the target variable from input features.
- Exclude identifiers from predictive features where appropriate.
- Exclude merge indicators from predictive features.
- Exclude features unavailable at prediction time.
- Verify the temporal availability of customer and
  restaurant attributes.
- Fit learned preprocessing parameters exclusively
  on training data.
- Fit preprocessing independently within each
  cross-validation training fold.

## 8. Generated files

- `src/data_merge.py`
- `data/processed/orders_train_merged.csv`
- `data/processed/orders_test_merged.csv`
- `reports/data_merge.md`

## 9. Reproducibility

Execute the following command from the repository root:

`python src/data_merge.py`

## 10. Conclusion

Restaurant-level and customer-level information was
successfully integrated into the training and testing
datasets using validated merge operations and named
merge indicators.

All 12000 orders were preserved, with no missing values,
duplicate order IDs within either partition, or overlapping
order IDs between the two partitions.

Both merged datasets contain 39 columns and have an
identical column structure.

The datasets are ready for subsequent feature engineering
and predictive modelling, subject to appropriate
feature selection and data leakage checks.
