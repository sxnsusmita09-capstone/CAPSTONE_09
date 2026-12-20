# Part B Stage 2: Cancellation Risk Classification

## 1. Objective

Predict the probability of order cancellation using only
information available at prediction time.

## 2. Dataset and Class Imbalance

- Training records: 9,600
- Testing records: 2,400
- Training cancellations: 627
- Testing cancellations: 157
- Training cancellation rate: 6.53125%
- Majority-to-minority ratio: approximately 14.31:1
- Approved predictors: 14

The original Part A train-test split was preserved.

## 3. Leakage Prevention

The reusable build_features() function excludes target
variables, refund status, delivery outcomes and identifiers.

The deliberate leakage experiment demonstrated:

| Metric | Leakage-free | With refund leakage |
|---|---:|---:|
| ROC-AUC | 0.796430 | 0.997280 |
| Average precision | 0.261082 | 0.942390 |
| Recall | 0.044657 | 0.969697 |
| F1-score | 0.081395 | 0.917044 |

The refund_issued variable was excluded from all final
model candidates.

## 4. Baselines

- Dummy classifier: prior strategy
- No-skill ROC-AUC: 0.5
- Training prevalence baseline: 0.0653125

Accuracy alone is unsuitable because cancellation is rare.

## 5. Model Comparison

Three-fold stratified cross-validation with seed 42
was used for model selection.

| Model | CV Average Precision |
|---|---:|
| XGBoost | 0.270303 |
| Logistic Regression | 0.266627 |
| Logistic Regression + SMOTE | 0.259792 |
| Random Forest | 0.253383 |
| kNN | 0.213225 |
| Decision Tree | 0.167104 |
| Dummy | 0.065313 |

Preprocessing and SMOTE were fitted within training folds.

SMOTE did not improve average precision over the original
Logistic Regression model. Applying SMOTE to one-hot
encoded features can produce fractional category indicators.

XGBoost was selected using training cross-validation,
not test performance.

**Figure: Model comparison** (generated locally; not included in the repository)

## 6. Decision Tree Pruning

| CCP alpha | Depth | Leaves | CV Average Precision |
|---|---:|---:|---:|
| 0 | 22 | 800 | 0.083051 |
| 0.0001 | 22 | 572 | 0.083300 |
| 0.0005 | 6 | 13 | 0.169621 |
| 0.001 | 3 | 4 | 0.142317 |
| 0.005 | 0 | 1 | 0.065312 |

The best diagnostic pruning parameter was 0.0005.

Leaf count decreased by approximately 98.38%, while
cross-validation average precision improved.

## 7. Manual Gini Calculation

Parent node:

- Class 0: 8973
- Class 1: 627
- Gini = 1 - (8973/9600)^2 - (627/9600)^2
- Parent Gini = 0.12209355

The selected root split used standardized distance_km
with threshold 1.538839996.

Left child:

- Class 0: 8355
- Class 1: 481
- Gini = 0.10294615

Right child:

- Class 0: 618
- Class 1: 146
- Gini = 0.30916093

Weighted child Gini = 0.11935741

Gini reduction = 0.00273614

The manual parent calculation matched scikit-learn.

## 8. Final Model

Selected model: XGBoost

- Number of estimators: 100
- Learning rate: 0.05
- Maximum depth: 2
- Scale positive weight: 1
- CV average precision: 0.270303
- Test ROC-AUC: 0.790367
- Test average precision: 0.345035

**Figure: ROC curve** (generated locally; not included in the repository)

**Figure: Precision-recall curve** (generated locally; not included in the repository)

## 9. Business Cost Optimization

Assumed illustrative business costs:

- False positive: 1 cost unit
- False negative: 5 cost units

These are provisional assumptions rather than verified
monetary costs.

Cost = FP * 1 + FN * 5

Threshold selection used out-of-fold training predictions.

Optimized threshold: 0.1487926394

| Metric | Default | Optimized |
|---|---:|---:|
| Threshold | 0.5 | 0.148793 |
| Accuracy | 0.936667 | 0.890000 |
| Precision | 1.000000 | 0.278008 |
| Recall | 0.031847 | 0.426752 |
| F1-score | 0.061728 | 0.336683 |
| True negatives | 2243 | 2069 |
| False positives | 0 | 174 |
| False negatives | 152 | 90 |
| True positives | 5 | 67 |
| Business cost | 760 | 624 |

Business cost reduction: 17.89%.

The optimized threshold detects 67 cancellations
compared with only 5 at the default threshold.

**Figure: Business cost** (generated locally; not included in the repository)

**Figure: Default confusion matrix** (generated locally; not included in the repository)

**Figure: Optimized confusion matrix** (generated locally; not included in the repository)

## 10. SHAP Global Feature Importance

Permutation SHAP was calculated using 30 training
background records and 50 sampled test records.

Encoded feature contributions were aggregated into
their original predictors.

| Feature | Mean Absolute SHAP |
|---|---:|
| distance_km | 0.024498 |
| rider_load | 0.021064 |
| order_value_inr | 0.020424 |
| payment_mode | 0.019935 |
| promo_used | 0.008613 |

**Figure: SHAP importance** (generated locally; not included in the repository)

## 11. Individual SHAP Explanations

### Order 104680: Low risk

Predicted cancellation probability: 1.38%.

Actual outcome: not cancelled.

Low rider load, shorter distance and order value
contributed to lower predicted cancellation risk.

### Order 106761: Medium relative risk

Predicted cancellation probability: 4.93%.

Actual outcome: not cancelled.

Distance, rider load and absence of a promotion
increased risk, while order value and payment mode
reduced predicted risk.

### Order 108498: High risk

Predicted cancellation probability: 41.29%.

Actual outcome: cancelled.

Major positive contributions:

- Distance of 15.01 km: +0.160918
- Heavy rain: +0.111404
- Cash on delivery: +0.099110
- Rider load: +0.032779

All three examples were correctly classified using
the optimized threshold.

SHAP explanations describe model behavior and do not
establish causal relationships.

## 12. Model Serialization

Saved artifact:

models/cancellation_pipeline.joblib

Model size: 18,208 bytes.

Reloaded prediction consistency: PASS.

The serving layer must apply the same build_features()
function and optimized classification threshold.

## 13. Reproducibility

Run from the repository root:

    python -m src.cancellation_classification
    python -m src.cancellation_diagnostics

## 14. Limitations and Recommendation

- The dataset is synthetic.
- Business costs are illustrative assumptions.
- Preparation time and rider workload are assumed
  available at prediction time.
- Predicted probabilities have not been independently
  calibrated.
- Hyperparameter and threshold selection use the same
  training dataset; the test split is held out.
- SHAP global importance is based on a sample.
- The optimized threshold still misses 90 of 157
  cancelled test orders.

Recommend XGBoost as the current cancellation-risk
model under the assumed cost structure. Validate
business costs, calibration and operational performance
before real-world deployment.
