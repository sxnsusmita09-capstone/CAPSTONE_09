
# ETA Prediction â€” Regression Modelling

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

### Coefficient of Determination (RÂ²)

Measures model performance relative to predicting
the mean of the evaluated target values.

Higher values generally indicate better performance.

## 8. Baseline Results

| Dataset | Samples | MAE (min) | RMSE (min) | RÂ² |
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

The training RÂ² is zero because the model predicts
the training target mean.

The slightly negative testing RÂ² indicates that the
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
- RÂ²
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

## 13. Regression Model Performance Comparison

Three regression approaches were evaluated:

- Mean Baseline
- Linear Regression
- k-Nearest Neighbours Regression (K=5)

Model performance was evaluated on the training and testing
datasets using MAE, RMSE and RÂ².

### 13.1 Performance Results

| Model | Dataset | MAE | RMSE | RÂ² |
|---|---|---:|---:|---:|
| Mean Baseline | Training | 11.319681 | 14.417368 | 0.000000 |
| Mean Baseline | Testing | 11.779823 | 15.279584 | -0.001476 |
| Linear Regression | Training | 3.553897 | 4.812249 | 0.888590 |
| Linear Regression | Testing | 3.586095 | 4.934962 | 0.895532 |
| kNN Regression (K=5) | Training | 4.695440 | 6.092210 | 0.821443 |
| kNN Regression (K=5) | Testing | 5.828417 | 7.639307 | 0.749663 |

### 13.2 Interpretation

Linear Regression achieved the lowest testing MAE and RMSE
and the highest testing RÂ² among the evaluated models.

Its testing MAE of approximately 3.59 minutes indicates
substantially better predictive performance than the
mean baseline.

The training and testing metrics for Linear Regression
are comparable, suggesting no substantial generalisation
gap on the current data split.

The kNN model also improved upon the mean baseline but
performed less effectively than Linear Regression.

These results represent observed performance on the
current data split and do not establish performance
on unseen real-world datasets.

### 13.3 Comparison Report

The regression comparison results are saved in:

`reports/eta_regression_comparison.csv`

The generated report contains:

- Six rows and five columns.
- Training and testing metrics for all three models.
- MAE, RMSE and RÂ² recorded to six decimal places.
- No missing values.
- No duplicate rows.

The comparison table and saved CSV were successfully
validated.


## 14. Residual Analysis and Prediction Error Diagnostics

### 14.1 Objective

Residual analysis was performed to examine prediction errors,
systematic prediction bias, residual dispersion, and extreme
prediction errors across the three ETA regression models:

- Mean Baseline Regression
- Linear Regression
- k-Nearest Neighbours Regression (K=5)

The analysis was conducted separately for the training dataset
(9,600 observations) and testing dataset (2,400 observations).

### 14.2 Residual Definition

Residuals were calculated as:

Residual = Actual ETA - Predicted ETA

Interpretation:

- Positive residual: the model underpredicts delivery time.
- Negative residual: the model overpredicts delivery time.
- Zero residual: the predicted and actual delivery times match.

All residual values are expressed in minutes.

### 14.3 Residual Validation

Six residual arrays were generated, corresponding to the three
regression models evaluated on the training and testing datasets.

The following validation checks were performed:

- Correct residual array dimensions.
- Residual counts matching the corresponding dataset sizes.
- Absence of non-finite residual values.
- Valid residual summary statistics.
- Prediction error percentages within the range of 0 to 100.
- Underprediction, overprediction, and exact prediction
  percentages summing to 100%.

All implemented residual validation checks passed successfully.

### 14.4 Residual Summary Statistics

The following statistics were calculated for each model and
dataset combination:

- Number of observations
- Mean residual
- Median residual
- Residual standard deviation
- Minimum residual
- Maximum residual
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Underprediction percentage
- Overprediction percentage
- Exact prediction percentage

#### Training Dataset Results

| Model | Mean Residual | Median Residual | Residual SD | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Mean Baseline | 0.000000 | -1.751417 | 14.417368 | 11.319681 | 14.417368 |
| Linear Regression | 0.000000 | -0.091621 | 4.812249 | 3.553897 | 4.812249 |
| kNN Regression (K=5) | 1.017931 | 0.700000 | 6.006567 | 4.695440 | 6.092210 |

#### Testing Dataset Results

| Model | Mean Residual | Median Residual | Residual SD | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Mean Baseline | 0.586667 | -1.501417 | 15.268317 | 11.779823 | 15.279584 |
| Linear Regression | 0.020203 | -0.253658 | 4.934921 | 3.586095 | 4.934962 |
| kNN Regression (K=5) | 1.388783 | 0.950000 | 7.512010 | 5.828417 | 7.639307 |

### 14.5 Prediction Error Direction

The percentages of underprediction, overprediction, and exact
prediction were calculated using the sign of each residual.

#### Testing Dataset

| Model | Underprediction (%) | Overprediction (%) | Exact Prediction (%) |
|---|---:|---:|---:|
| Mean Baseline | 45.958333 | 54.041667 | 0.000000 |
| Linear Regression | 47.458333 | 52.541667 | 0.000000 |
| kNN Regression (K=5) | 55.500000 | 44.416667 | 0.083333 |

Linear Regression exhibited a mean testing residual close to
zero, indicating limited aggregate prediction bias.

The positive mean and median testing residuals of kNN Regression
indicate a tendency to underestimate actual delivery times.

Exact predictions were identified using strict numerical
equality. Therefore, exact prediction percentages should not
be interpreted as a standalone measure of model quality.

### 14.6 Comparative Residual Visualization

A comparative box plot was generated using the testing residuals
of all three regression models.

The visualization includes a horizontal zero-residual reference
line and displays residual distributions, central tendency,
dispersion, and potential outliers.

**Figure: Comparison of Testing Residuals** (generated locally; not included in the repository)

The figure is saved at:

`reports/figures/eta_residual_comparison.png`

### 14.7 Interpretation of Residual Distributions

#### Mean Baseline Regression

- Exhibited the widest residual distribution.
- Produced the highest testing MAE and RMSE.
- Demonstrated substantial prediction variability.
- Recorded a maximum positive testing residual of 92.248583
  minutes, indicating a substantial underprediction.

#### Linear Regression

- Exhibited the narrowest residual distribution among the
  evaluated models.
- Produced the lowest training and testing MAE and RMSE.
- Recorded a mean testing residual of 0.020203 minutes.
- Reduced testing MAE by approximately 69.56% relative to
  the mean baseline.
- Reduced testing RMSE by approximately 67.70% relative to
  the mean baseline.
- Demonstrated limited aggregate prediction bias, although
  individual observations still exhibited substantial errors.

#### kNN Regression (K=5)

- Improved prediction accuracy relative to the mean baseline.
- Exhibited greater residual dispersion than Linear Regression.
- Recorded a positive mean testing residual of 1.388783 minutes.
- Underpredicted delivery time for 55.50% of testing observations.
- Exhibited a larger training-to-testing error increase than
  Linear Regression.

### 14.8 Extreme Prediction Errors

| Model | Minimum Testing Residual | Maximum Testing Residual |
|---|---:|---:|
| Mean Baseline | -38.551417 | 92.248583 |
| Linear Regression | -24.908061 | 54.048629 |
| kNN Regression (K=5) | -26.700000 | 45.660000 |

All three models exhibited extreme prediction errors.

Although Linear Regression achieved the lowest overall testing
MAE and RMSE, its maximum positive residual exceeded that of
kNN Regression.

This demonstrates that improved average prediction accuracy
does not necessarily eliminate extreme individual errors.

Further investigation of extreme residuals and relevant
operational subgroups is warranted.

### 14.9 Limitations and Model Selection Considerations

- A residual mean close to zero does not guarantee accurate
  predictions for every observation.
- Residual box plots alone cannot establish normality,
  homoscedasticity, or independence.
- Extreme residuals should be investigated before considering
  their exclusion.
- Aggregate performance metrics may conceal differences in
  prediction accuracy across operational subgroups.
- Training-to-testing performance differences provide
  descriptive evidence of generalization but do not establish
  overfitting on their own.
- Testing results are reported for comparative evaluation,
  not for repeated hyperparameter tuning.
- Final model selection should be supported by validation
  performed exclusively within the training dataset.

Linear Regression demonstrated the strongest observed aggregate
performance among the three evaluated regression models.
However, final model selection remains subject to appropriate
training-set validation.

### 14.10 Residual Analysis Report and Reproducibility

The complete residual summary statistics were exported to:

[Residual Summary CSV](../reports/eta_residual_summary.csv)

The report contains six rows, representing the three regression
models evaluated on both training and testing datasets.

The saved CSV was validated for:

- Successful file creation.
- Non-zero file size.
- Correct dimensions.
- Correct column names and ordering.
- Six model-dataset combinations.
- Agreement with the calculated summary statistics rounded
  to six decimal places.

The comparative residual figure was also validated for
successful file creation and non-zero file size.

The residual analysis and associated reports can be reproduced
from the repository root using:

```bash
python -m src.eta_regression
```

The regression script executed successfully, and both residual
analysis output files were generated and verified.


## 15. Linear Regression Assumption Diagnostics

### 15.1 Objective

Linear regression assumption diagnostics were performed
to assess the statistical properties, reliability,
and limitations of the ETA linear regression model.

The assessment was conducted using 9,600 training
observations to examine the following assumptions:

- Linearity
- Normality of residuals
- Homoscedasticity
- Absence of severe multicollinearity
- Independence of residuals

### 15.2 Residual Summary

Residuals were calculated as the difference between
actual and predicted delivery times.

| Statistic | Value |
|---|---:|
| Training observations | 9600 |
| Mean residual | 0.000000 |
| Residual standard deviation | 4.812500 |
| Residual skewness | 0.929288 |
| Residual excess kurtosis | 6.979829 |

The approximately zero mean residual indicates that
the fitted model has no overall systematic prediction
bias on the training dataset.

However, positive skewness and elevated excess
kurtosis indicate an asymmetric, heavy-tailed
residual distribution.

### 15.3 Normality Assessment

Residual normality was assessed using the
Shapiro-Wilk test and a normal Q-Q plot.

| Statistic | Value |
|---|---:|
| Sample size | 5000 |
| Shapiro-Wilk statistic | 0.943619 |
| p-value | 4.678241e-40 |
| Significance level | 0.05 |

The null hypothesis of residual normality was rejected.

The Q-Q plot also demonstrated substantial departures
from theoretical normal quantiles, particularly in
the upper tail.

Therefore, the normality assumption was not satisfied.

This limitation primarily affects conventional
statistical inference and prediction intervals.
It does not automatically invalidate the predictive
usefulness of the regression model.

### 15.4 Homoscedasticity Assessment

A Breusch-Pagan-type diagnostic using fitted values
was performed to investigate whether residual
variance remained constant.

| Statistic | Value |
|---|---:|
| Auxiliary regression R-squared | 0.002845 |
| Test statistic | 27.315692 |
| Degrees of freedom | 1 |
| p-value | 1.728034e-07 |

The statistically significant p-value indicates
evidence of heteroscedasticity.

However, the low auxiliary R-squared suggests that
the fitted values explain only a small proportion
of the variation in squared residuals.

Prediction uncertainty may therefore vary across
different delivery-time ranges.

### 15.5 Linearity Assessment

Linearity was investigated using residual plots
and a Spearman correlation diagnostic for
quadratic residual association.

| Statistic | Value |
|---|---:|
| Spearman correlation | -0.002212 |
| p-value | 0.8284053 |

No statistically significant quadratic residual
association was detected.

The residual-versus-fitted plot also showed no
obvious strong systematic curvature.

These findings support the approximate adequacy
of the linear specification, although they do
not establish the absence of all nonlinear
relationships.

### 15.6 Multicollinearity Assessment

Variance Inflation Factors (VIFs) were calculated
for the numerical predictor variables.

| Feature | VIF |
|---|---:|
| order_value_inr | 9.164208 |
| items | 5.177292 |
| value_per_item | 3.205470 |
| is_weekend | 2.702933 |
| day_of_week | 2.701941 |
| order_hour | 1.421199 |
| is_peak_hour | 1.421013 |
| prep_time_min | 1.001911 |
| rider_load | 1.001801 |
| promo_used | 1.001312 |
| distance_km | 1.000367 |

The highest VIF was observed for order_value_inr,
followed by items and value_per_item.

These findings are consistent with the relationships
between order value, item count, and the derived
value-per-item feature.

Elevated multicollinearity may reduce the stability
and interpretability of individual regression
coefficients.

No assessed numerical predictor exceeded the
commonly used VIF threshold of 10. However,
order_value_inr and items warrant further attention.

### 15.7 Independence of Residuals

Residual independence was investigated using
the Durbin-Watson statistic.

| Statistic | Value |
|---|---:|
| Durbin-Watson statistic | 1.995564 |

The statistic was approximately 2, indicating
no strong first-order residual autocorrelation
in the evaluated observation order.

However, Durbin-Watson is sensitive to observation
ordering. Randomly ordered training observations
cannot establish temporal independence.

A chronological residual assessment would be
required to evaluate time-dependent autocorrelation.

### 15.8 Regression Assumption Diagnostic Plots

The following four diagnostic plots were generated:

- Residuals versus fitted values
- Normal Q-Q plot
- Scale-location plot
- Residuals versus observation index

**Figure: Linear Regression Assumption Diagnostics** (generated locally; not included in the repository)

The diagnostic figure provides visual evidence
supporting the statistical assumption assessments.

### 15.9 Summary of Assumption Assessments

| Assumption | Assessment |
|---|---|
| Linearity | Approximately supported by available diagnostics |
| Residual normality | Violated |
| Homoscedasticity | Violated |
| Multicollinearity | Elevated for selected numerical predictors |
| Residual independence | No strong autocorrelation in evaluated order; temporal independence unconfirmed |

### 15.10 Model Limitations and Implications

The linear regression model remains a useful and
interpretable candidate for ETA prediction.

Nevertheless, the diagnostic findings highlight
several limitations:

- Non-normal and heavy-tailed residuals.
- Evidence of non-constant residual variance.
- Elevated multicollinearity among selected predictors.
- Potential sensitivity to extreme delivery delays.
- Unconfirmed temporal independence.

Future improvements may include robust regression,
heteroscedasticity-aware uncertainty estimation,
feature refinement, and nonlinear modelling.

Any model refinement and selection should be
performed using training-set validation rather
than repeated tuning against the held-out test set.

### 15.11 Reproducibility

The assumption diagnostics were implemented in:

`src/eta_regression.py`

The generated diagnostic figure was saved to:

`reports/eta_regression_assumption_diagnostics.png`

The complete regression analysis and diagnostic
figure can be reproduced from the repository
root using:

```bash
python -m src.eta_regression
```

The script executed successfully, and the diagnostic
figure was verified for successful file creation
and non-zero file size.


## 16. Next Steps

- Investigate extreme residuals and prediction errors.
- Evaluate model performance across relevant subgroups.
- Perform model selection using training-set validation.
- Avoid repeatedly tuning against the held-out test set.
- Document final model selection and reproducibility.



## 17. Extreme Residual and Prediction Error Analysis

Absolute residual thresholds were calculated using the
95th and 99th percentiles of training residuals for each
model. The same model-specific thresholds were applied
to the corresponding testing residuals.

The analysis includes the Mean Baseline, Linear
Regression and kNN Regression on both training and
testing datasets.

The generated report is:

- `reports/eta_extreme_residual_summary.csv`

Linear Regression demonstrated lower testing P95 and
P99 absolute residuals than the baseline and kNN models.
However, kNN demonstrated a lower maximum absolute
testing residual.

These results are descriptive and were not used for
hyperparameter selection.

## 18. Advanced Regression Models

The following eight regression approaches were evaluated:

1. Mean Baseline
2. Linear Regression
3. kNN Regression
4. Ridge Regression
5. Lasso Regression
6. ElasticNet Regression
7. Random Forest Regression
8. XGBoost Regression

The advanced implementation is available in:

`src/eta_advanced.py`

## 19. Hyperparameter Optimization

GridSearchCV and RandomizedSearchCV were implemented
using three-fold shuffled cross-validation on training
data.

Preprocessing was included within each model pipeline
to prevent leakage between cross-validation folds.

A total of 29 model and hyperparameter configurations
were evaluated and recorded.

Model selection was based on the lowest cross-validation
MAE, subject to the serialized model size requirement.

The test dataset was excluded from hyperparameter
optimization and final model selection.

Experiment report:

- `reports/eta_hyperparameter_runs.csv`

## 20. Final Model Selection

Lasso Regression was selected as the final ETA model.

| Metric | Result |
|---|---:|
| Training cross-validation MAE | 3.563062 minutes |
| Mean baseline test MAE | 11.779823 minutes |
| Selected model test MAE | 3.582514 minutes |
| MAE improvement | 69.587709% |
| Required MAE improvement | 30% |
| Hyperparameter configurations | 29 |
| Serialized pipeline size | 2059 bytes |
| Maximum permitted size | 25 MB |
| Serialization verification | Passed |

The selected model exceeded the required MAE
improvement target and satisfied the model size limit.

## 21. Subgroup Error Analysis

Prediction performance was evaluated across cities
and delivery distance bands using the test dataset.

| Distance band | Samples | MAE | RMSE |
|---|---:|---:|---:|
| 0-3 km | 944 | 2.856113 | 3.687887 |
| 3-6 km | 918 | 4.113723 | 5.883508 |
| 6-10 km | 431 | 3.696141 | 4.686413 |
| Above 10 km | 107 | 4.975971 | 6.307793 |

The lowest MAE was observed for deliveries within
3 km. Deliveries above 10 km demonstrated the highest
MAE and an average underprediction of 1.375213 minutes.

The smaller sample size of long-distance deliveries
should be considered when interpreting these results.

City-wise and distance-wise results are available in:

- `reports/eta_subgroup_errors.csv`

## 22. Model Serialization and Reproducibility

The final preprocessing and regression pipeline was
serialized using Joblib.

Model artifact:

- `models/eta_pipeline.joblib`

The serialized pipeline was reloaded and its predictions
were compared against the original fitted pipeline.

Prediction equivalence was successfully verified.

Python dependencies are recorded in `requirements.txt`.

To reproduce the ETA regression experiments, execute
the following commands from the repository root:

```bash
python -m pip install -r requirements.txt
python -m src.eta_regression
python -m src.eta_advanced
```

## 23. Generated Deliverables

- `src/eta_regression.py`
- `src/eta_advanced.py`
- `reports/eta_extreme_residual_summary.csv`
- `reports/eta_hyperparameter_runs.csv`
- `reports/eta_advanced_comparison.csv`
- `reports/eta_subgroup_errors.csv`
- `reports/eta_final_model_summary.json`
- `models/eta_pipeline.joblib`
- `requirements.txt`

## 24. Conclusion

Lasso Regression achieved a test MAE of approximately
3.58 minutes, representing a 69.59% improvement over
the mean baseline.

The model provides a compact, reproducible ETA
prediction pipeline suitable for subsequent integration
into the application serving layer.

Subgroup performance differences and previously
identified regression assumption violations should
be considered when interpreting predictions.
