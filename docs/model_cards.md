# Model Cards

## 1. ETA Prediction Model

### Model Information
- Selected algorithm: Lasso Regression.
- Artifact: models/eta_pipeline.joblib.
- Purpose: Estimate food delivery time in minutes.
- Training data: Synthetic food delivery records.
- Input: 10 raw order fields; the pipeline derives 14 prediction-time features internally.

### Performance
- Baseline test MAE: 11.7798 minutes.
- Selected model test MAE: 3.5825 minutes.
- Improvement over baseline: 69.59%.

### Intended Use
Delivery time estimation and operational planning.

### Limitations
- Trained on synthetic data.
- Performance may deteriorate under distribution shift.
- Predictions are estimates, not delivery guarantees.
- Prediction uncertainty is not formally calibrated.

## 2. Cancellation Risk Model

### Model Information
- Selected algorithm: XGBoost.
- Artifact: models/cancellation_pipeline.joblib.
- Training records: 9600.
- Testing records: 2400.
- Input: 10 raw order fields; the pipeline derives 14 prediction-time features internally.

### Performance
- ROC AUC: 0.7904.
- Average precision: 0.3450.
- Optimized threshold: 0.148793.
- Optimized precision: 0.2780.
- Optimized recall: 0.4268.
- Optimized F1 score: 0.3367.
- Default business cost: 760.
- Optimized business cost: 624.
- Business cost reduction: 17.89%.

The cost calculation assumes false-positive cost of 1
and false-negative cost of 5.

### Explainability
SHAP identifies the following important predictors:
- Distance.
- Rider load.
- Order value.
- Payment mode.
- Promotion usage.

Feature importance does not establish causation.

### Intended Use
Prioritize potentially risky orders for operational review.

### Prohibited Use
Automatically cancel orders, penalize customers or
deny services solely based on model predictions.

### Limitations
- Imbalanced synthetic training data.
- Probability calibration is not established.
- False positives and false negatives remain possible.
- Business cost assumptions require stakeholder approval.

## 3. Restaurant Recommendation Model

### Model Information
Item-based collaborative filtering using mean-centered
cosine similarity.

### Intended Use
Recommend restaurants based on historical user ratings.

### Limitations
- Cold-start users and restaurants.
- Sparse interaction histories.
- Potential popularity bias.
- Recommendations do not guarantee satisfaction.

## 4. Customer Support Assistant

### Model Information
Retrieval-based support assistant with dense retrieval,
reranking, policy citations and safety guardrails.

The answer-generation component is a deterministic
extractive stub rather than a live generative LLM.

### Intended Use
Answer questions supported by the help-center policies.

### Limitations
- Restricted to available policy documents.
- May refuse legitimate questions.
- Guardrails are not guaranteed to detect every attack.
- Sensitive or ambiguous cases require human escalation.

## 5. Fairness Assessment

City-level evaluation covers Bengaluru, Delhi,
Hyderabad, Mumbai and Pune.

Observed subgroup disparities:
- ETA MAE gap: 0.5227 minutes.
- ETA RMSE gap: 1.4346 minutes.
- True positive rate gap: 0.2743.
- False positive rate gap: 0.0246.
- Predicted positive rate gap: 0.0226.

The true positive rate disparity requires investigation
before production deployment.

Protected demographic attributes are unavailable.
Geographic fairness results do not establish
demographic fairness or discrimination.

## 6. Monitoring and Maintenance

- Monitor prediction errors and business costs.
- Monitor API latency and error rates.
- Monitor feature distribution drift.
- Reassess subgroup performance periodically.
- Validate candidate models before release.
- Retain previous validated model versions.
- Require human approval for production promotion.

## 7. Deployment Status

Educational prototype using synthetic data.

Production readiness requires independent validation,
security controls, operational approval and monitoring.
