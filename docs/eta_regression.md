
# ETA Prediction — Regression Modelling

## 1. Objective

The objective of this component of Part B is to develop
and evaluate regression models for predicting food
delivery time in the Zomato Order Intelligence Platform.

A mean baseline model is established as a reference
against which subsequent regression models will be
evaluated.

## 2. Prediction Target

- Target variable: `delivery_time_min`
- Problem type: Supervised regression
- Unit of prediction: Minutes

## 3. Dataset

The regression workflow uses the processed datasets
generated during Part A.

| Dataset | File | Samples |
|---|---|---:|
| Training | `data/processed/orders_train.csv` | 9600 |
| Testing | `data/processed/orders_test.csv` | 2400 |
| Total | | 12000 |

The existing 80:20 training-testing split is preserved
for consistent model evaluation.

## 4. Feature Engineering

The reusable feature engineering module is:

`src/features.py`

Function:

`build_features(df)`

The feature matrix contains 14 predictors.

### Numerical Features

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

### Categorical Features

- city
- weather
- payment_mode

### Feature Validation

- Training feature shape: (9600, 14)
- Testing feature shape: (2400, 14)
- Identical feature columns: True
- Identical feature data types: True
- Training missing values: 0
- Testing missing values: 0

## 5. Data Leakage Prevention

The regression feature matrix excludes target variables
and identified post-outcome leakage variables.

The leakage prevention strategy is documented in:

`docs/leakage_register.md`

The baseline is fitted exclusively on the training target.
Testing target values are used only for evaluation.

The availability of predictors at the intended prediction
time must also be considered before real-world deployment.

## 6. Mean Baseline Model

The baseline model uses the Scikit-learn DummyRegressor
with the mean strategy.

Every observation receives the same prediction,
calculated as the mean delivery time of the training
dataset.

Training target mean:

**53.751417 minutes**

The same constant prediction is applied to both
training and testing datasets.

## 7. Evaluation Metrics

### Mean Absolute Error (MAE)

Measures the average absolute difference between
actual and predicted delivery times.

Lower values indicate better predictive performance.

### Root Mean Squared Error (RMSE)

Measures the square root of the average squared
prediction error.

RMSE penalizes larger prediction errors more heavily.

### Coefficient of Determination (R²)

Measures model performance relative to predicting
the mean of the evaluated target values.

Higher values generally indicate better performance.

## 8. Baseline Results

| Dataset | Samples | MAE (min) | RMSE (min) | R² |
|---|---:|---:|---:|---:|
| Training | 9600 | 11.319681 | 14.417368 | 0.000000 |
| Testing | 2400 | 11.779823 | 15.279584 | -0.001476 |

## 9. Interpretation

The mean baseline predicts approximately 53.75 minutes
for every order, regardless of individual order
characteristics.

The testing MAE indicates an average absolute
prediction error of approximately 11.78 minutes.

The testing RMSE is approximately 15.28 minutes.

The training R² is zero because the model predicts
the training target mean.

The slightly negative testing R² indicates that the
training mean performs marginally worse than using
the testing target mean as a constant prediction.

These results establish a reference benchmark for
subsequent regression models.

## 10. Independent Validation

The baseline evaluation metrics were independently
calculated using NumPy and compared with the
Scikit-learn results.

Validation confirmed agreement for:

- MAE
- RMSE
- R²
- Prediction dimensions
- Constant baseline prediction

All independent baseline validation assertions passed.

## 11. Modelling Assumptions and Limitations

All 12000 synthetic order records are retained,
including cancelled orders, because the supplied
data generation process assigns delivery-time
targets to both cancelled and non-cancelled orders.

In a real-world delivery system, cancelled orders
may not have an observed delivery completion time.

Therefore, the current evaluation reflects the
synthetic dataset design and should not be
interpreted as real-world operational performance.

The mean baseline does not account for distance,
weather, preparation time, rider load or other
individual order characteristics.

## 12. Reproducibility

Regression script:

`src/eta_regression.py`

Execute from the repository root:

```bash
python -m src.eta_regression
```

Generated evaluation report:

`reports/eta_baseline_metrics.csv`

The report contains training and testing baseline
metrics recorded to six decimal places.

## 13. Next Steps

- Develop feature-based regression models.
- Implement appropriate categorical encoding.
- Fit preprocessing transformations on training data.
- Evaluate candidate models using consistent metrics.
- Compare model performance against the mean baseline.
- Analyse residuals and prediction errors.
- Select models using training-set validation rather
  than repeatedly tuning against the held-out test set.

