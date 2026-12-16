
# Data Leakage Register

## 1. Objective

This register documents potential data leakage in
the Zomato Order Intelligence Platform and the
preventive measures adopted during Part B.

The objective is to ensure that predictive models
use only information available at prediction time.

## 2. Prediction Targets

| Model | Target variable |
|---|---|
| Delivery-time regression | delivery_time_min |
| Cancellation-risk classification | cancelled |

## 3. Leakage Register

| Variable | Leakage risk | Decision | Reason |
|---|---|---|---|
| delivery_time_min | Target or future outcome | Exclude | Actual delivery duration is unavailable before delivery. |
| cancelled | Target or future outcome | Exclude | Final cancellation status is unavailable at prediction time. |
| refund_issued | Direct outcome leakage | Exclude | Refund status is generated after the order outcome and is deliberately leaky in the synthetic dataset. |
| delivery_time_min_missing | Target-derived information | Exclude | Missingness of the delivery outcome may reveal future information. |
| order_id | Identifier | Exclude | Unique identifier without intended predictive meaning. |
| customer_id | Identifier | Exclude | Avoid direct identifier memorisation. |
| restaurant_id | Identifier | Exclude | Avoid direct identifier memorisation. |
| order_ts | Raw timestamp | Transform | Extract prediction-time temporal features. |
| prep_time_min | Conditional leakage risk | Retain with assumption | Must represent an estimated preparation time available at prediction time. |
| rider_load | Conditional leakage risk | Retain with assumption | Must represent rider workload at prediction time. |

## 4. Approved Numerical Features

- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load
- promo_used
- order_hour
- day_of_week
- is_weekend
- is_peak_hour
- value_per_item

## 5. Approved Categorical Features

- city
- weather
- payment_mode

## 6. Leakage Prevention Strategy

- Reuse the original Part A training and testing split.
- Preserve identical test orders across Part B stages.
- Use explicit feature selection in build_features().
- Exclude target variables and post-outcome information.
- Fit learned preprocessing transformations using
  training data only.
- Perform model selection and hyperparameter tuning
  using training data and cross-validation.
- Reserve the test dataset for final evaluation.
- Keep any deliberate leakage demonstration separate
  from the final production model.

## 7. Feature Validation Results

| Validation criterion | Result |
|---|---|
| Training records | 9600 |
| Testing records | 2400 |
| Numerical features | 11 |
| Categorical features | 3 |
| Total predictors | 14 |
| Identical feature columns | PASS |
| Identical feature data types | PASS |
| Training missing values | 0 |
| Testing missing values | 0 |
| Feature consistency assertions | PASS |

## 8. Assumptions and Limitations

The dataset is synthetic.

Preparation time is provisionally treated as an
estimate available at prediction time, rather than
an observed duration after food preparation.

Rider workload and weather are assumed to be
available at prediction time.

If these assumptions are not satisfied in a real
deployment, the affected features must be replaced
or excluded.

The feature validation checks confirm structural
consistency but do not independently establish
the absence of every possible leakage source.

## 9. Implementation

Reusable feature engineering module:

`src/features.py`

Function:

`build_features(df)`
