# CAPSTONE_09
Zomato order intelligence platform

# CAPSTONE_09: Zomato Order Intelligence Platform

## Project Overview

This project develops an order intelligence platform using
synthetic food delivery data inspired by Zomato.

## Project Objectives

- Data quality assessment and preprocessing
- Order anomaly detection
- Order cancellation prediction
- Recommendation system development
- Customer support ticket classification
- Help centre information retrieval

## Technology Stack

- Python 3.12
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Joblib
- Git and GitHub
- Visual Studio Code

## Dataset Summary

| Dataset | Records |
|---|---:|
| Orders | 12,400 |
| Unique orders | 12,000 |
| Duplicate orders | 400 |
| Restaurants | 240 |
| Customers | 1,800 |
| Interactions | 19,694 |
| Support tickets | 600 |
| Help centre documents | 18 |
| Golden set questions | 16 |

## Data Generation

The synthetic datasets are generated using a deterministic
Python script with random seed 2026.

Run from the repository root:

`python data/generate_data.py`

## Data Dictionary

### 1. orders.csv

| Column | Description |
|---|---|
| order_id | Order identifier |
| customer_id | Customer identifier |
| restaurant_id | Restaurant identifier |
| order_ts | Order timestamp |
| city | Order city |
| items | Number of items ordered |
| order_value_inr | Order value in Indian rupees |
| distance_km | Delivery distance in kilometres |
| prep_time_min | Food preparation time in minutes |
| rider_load | Delivery rider workload |
| weather | Weather conditions |
| payment_mode | Payment method |
| promo_used | Promotion usage indicator |
| delivery_time_min | Delivery time in minutes |
| cancelled | Order cancellation indicator |
| refund_issued | Refund indicator |

### 2. customers.csv

| Column | Description |
|---|---|
| customer_id | Customer identifier |
| city | Customer city |
| monthly_orders | Monthly order frequency |
| avg_order_value_inr | Average order value in INR |
| promo_share | Proportion of promotional orders |
| late_night_share | Proportion of late-night orders |

### 3. restaurants.csv

| Column | Description |
|---|---|
| restaurant_id | Restaurant identifier |
| cuisine | Cuisine type |
| rating | Restaurant rating |
| avg_prep_min | Average preparation time |
| price_tier | Restaurant price category |

### 4. interactions.csv

| Column | Description |
|---|---|
| user_id | User identifier |
| restaurant_id | Restaurant identifier |
| rating | User rating |

### 5. anomaly_truth.csv

| Column | Description |
|---|---|
| order_id | Identifier of an anomalous order |

### 6. tickets.csv

| Column | Description |
|---|---|
| ticket_id | Support ticket identifier |
| text | Customer support ticket text |
| category | Support ticket category |

### 7. help_center.json

| Field | Description |
|---|---|
| doc_id | Policy document identifier |
| text | Help centre policy content |

### 8. golden_set.json

| Field | Description |
|---|---|
| question | Evaluation question |
| expected_doc_id | Expected relevant policy document |

## Data Source

All datasets are synthetically generated using
`data/generate_data.py` with random seed 2026.

The datasets do not contain actual customer information.

## Data Preprocessing and Feature Engineering

The raw synthetic order dataset was processed through
a reproducible data preprocessing pipeline.

### Preprocessing Summary

| Metric | Result |
|---|---:|
| Raw order records | 12,400 |
| Duplicate records removed | 400 |
| Final unique orders | 12,000 |
| Original columns | 16 |
| Final columns | 33 |
| Missing timestamps | 0 |
| Duplicate records remaining | 0 |
| Infinite numerical values | 0 |

### Preprocessing Pipeline

1. Data quality assessment
2. Duplicate removal
3. Timestamp standardization
4. Data type correction
5. Data cleaning
6. Missing-value and invalid-value indicators
7. Feature engineering
8. Final dataset validation

### Reproduce the Pipeline

Run the following commands from the repository root:

```bash
python src/data_quality.py
python src/data_preprocessing.py
python src/data_cleaning.py
python src/feature_engineering.py
```

### Processed Datasets

- `data/processed/orders_deduplicated.csv`
- `data/processed/orders_cleaned.csv`
- `data/processed/orders_features.csv`

The original raw datasets are preserved separately.

Missing numerical values are retained for model-specific
preprocessing. Imputation will be fitted on training
data only to prevent data leakage.

### Documentation and Reports

- [Data Preprocessing Documentation](docs/data_preprocessing.md)
- [Data Quality Report](reports/data_quality_report.txt)- [Exploratory Data Analysis](docs/exploratory_data_analysis.md)
- [Business Insights and Recommendations](docs/business_insights.md)

## Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed on 9,600 synthetic food delivery orders from the training split across five Indian
cities from January to April 2026. The 2,400 test orders are excluded.

### Analysis Performed

- Numerical and categorical data analysis
- Univariate analysis
- Bivariate analysis
- Daily, hourly and monthly trend analysis
- City-wise performance analysis
- Delivery time analysis
- Cancellation risk analysis
- Pearson correlation analysis
- Business insights and recommendations

### Key Findings

| Metric | Value |
|---|---:|
| Total orders | 9,600 |
| Unique cities | 5 |
| Cancelled orders | 627 |
| Cancellation rate | 6.53% |
| Average order value | INR 1,028.37 |
| Average delivery time | 53.75 minutes |
| Average delivery distance | 4.12 km |
| Average preparation time | 18.17 minutes |
| Non-cancelled order value | INR 9,179,228 |

Delivery distance showed the strongest observed
correlation with delivery time (r = 0.780).

### EDA Deliverables

- Analysis script: `src/exploratory_data_analysis.py`
- Summary reports: `reports/`
- Visualizations: `reports/figures/`
- EDA documentation: `docs/exploratory_data_analysis.md`
- Business insights: `docs/business_insights.md`

### Reproduce the Analysis

Run the following command from the repository root:

    python src/data_split.py
    python src/exploratory_data_analysis.py

### Correlation Heatmap

**Figure: Correlation Heatmap** (generated locally; not included in the repository)

All findings are based on synthetic data and do not
represent actual Zomato operational performance.


## Task 8: Hypothesis Testing and Statistical Inference

Statistical hypothesis testing was performed on the merged
training dataset containing 9,600 observations, using a
significance level of 0.05 and a confidence level of 95%.

### Statistical Methods

- Shapiro-Wilk normality test
- Levene's test for equality of variances
- Welch's independent samples t-test
- One-way ANOVA
- Tukey HSD post-hoc comparisons
- Chi-square test of independence
- Mann-Whitney U test
- Effect size estimation and confidence intervals

### Hypothesis Testing Results

| Statistical Test | Comparison | P-value | Decision |
|---|---|---:|---|
| Welch's t-test | Heavy rain vs clear weather delivery time | 8.508136e-114 | Reject H0 |
| One-way ANOVA | Delivery time across weather groups | 1.406268e-173 | Reject H0 |
| Chi-square test | Weather vs order cancellation | 3.634711e-17 | Reject H0 |
| Mann-Whitney U | Promotional vs non-promotional order value | 0.314142 | Fail to reject H0 |

### Key Statistical Findings

- Heavy rain was associated with an average delivery delay
  of 13.64 minutes compared with clear weather.
- Cohen's d of 0.9874 indicated a large standardized
  difference in delivery time.
- Weather groups accounted for approximately 7.96% of the
  observed variance in delivery time.
- Tukey HSD identified significant differences between
  all three weather groups.
- Order cancellation rates were 5.87% during clear weather,
  5.98% during rain and 14.09% during heavy rain.
- Cramer's V of 0.0888 indicated a weak association between
  weather and order cancellation.
- Promotional orders had a median order value of INR 719.50,
  compared with INR 709.00 for non-promotional orders.
- The Mann-Whitney U test did not identify a statistically
  significant difference between the order value distributions.

### Generated Reports

| File | Description |
|---|---|
| `reports/hypothesis_assumption_checks.csv` | Statistical assumption checks |
| `reports/hypothesis_cancellation_summary.csv` | Weather-wise cancellation rates |
| `reports/hypothesis_chi_square_expected.csv` | Expected frequencies |
| `reports/hypothesis_effect_sizes.csv` | Effect sizes and confidence intervals |
| `reports/hypothesis_promotion_summary.csv` | Promotion-wise order value statistics |
| `reports/hypothesis_test_results.csv` | Hypothesis testing results |
| `reports/hypothesis_tukey_posthoc.csv` | Pairwise post-hoc comparisons |
| `reports/hypothesis_weather_summary.csv` | Weather-wise delivery statistics |

### Execution

Run from the repository root:

```bash
python src/hypothesis_testing.py
```

### Detailed Documentation

- [Hypothesis Testing Python Script](src/hypothesis_testing.py)
- [Hypothesis Testing and Statistical Inference Report](reports/hypothesis_testing.md)

### Business Implications

- Incorporate weather conditions into delivery time prediction.
- Improve delivery resource allocation during heavy rain.
- Develop weather-aware cancellation risk monitoring.
- Evaluate promotional effectiveness using additional business metrics.

The findings provide a statistical foundation for subsequent
feature selection, predictive modelling and operational planning.
The results are based on synthetic training data and represent
statistical associations rather than established causal effects.


## Project Status

- [x] Environment setup
- [x] Data generation
- [x] Initial dataset inspection
- [x] Data quality assessment
- [x] Data preprocessing
- [x] Data cleaning
- [x] Feature engineering
- [x] Final dataset validation
- [x] Preprocessing documentation
- [x] Exploratory data analysis
- [x] EDA visualizations and reports
- [x] EDA documentation
- [x] Business insights and recommendations
- [x] Statistical analysis
- [x] Hypothesis testing and statistical inference
- [x] Statistical assumption checks
- [x] Effect size estimation and confidence intervals
- [x] Post-hoc pairwise comparisons
- [x] Hypothesis testing reports and documentation
- [x] Machine learning model development
- [x] Model evaluation
- [x] Application development
- [ ] Deployment (Docker configuration completed; runtime verification pending)
- [ ] Final documentation


---

## Capstone Implementation Summary

### Part A - Data Preparation and Statistical Analysis

- Synthetic dataset generation and validation.
- Data cleaning and feature engineering.
- Exploratory data analysis and visualizations.
- Hypothesis testing and business insights.

### Part B - Predictive Machine Learning

- Delivery ETA regression and model optimization.
- Cancellation risk classification.
- Data leakage and business-cost analysis.
- SHAP model explainability.
- PyTorch neural network challenger.

### Part C - Customer Intelligence

- K-Means customer segmentation.
- PCA visualization and customer profiling.
- Anomaly detection and evaluation.
- Restaurant recommendation system.

### Part D - Intelligent Support Assistant

- Automated support ticket classification.
- Knowledge-base retrieval.
- Retrieval-augmented support assistant.
- Golden-set evaluation and judge assessment.
- Failure analysis and documentation.

### Part E - Deployment and Responsible AI

- FastAPI application and automated tests.
- API benchmarking and monitoring.
- Docker configuration.
- Automated release gates.
- KS and PSI drift detection.
- City-level fairness assessment.
- Privacy assessment, model cards and human oversight.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Application health |
| POST | /predict/eta | Delivery ETA prediction |
| POST | /predict/cancellation | Cancellation risk |
| POST | /recommend | Restaurant recommendations |
| POST | /support | Customer support |
| GET | /metrics | Application monitoring |

## Run the API Locally

Activate the Python environment and run:

    python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

Interactive API documentation:

http://127.0.0.1:8000/docs

## API Benchmark Results

| Endpoint | Requests | Errors | P95 latency |
|---|---:|---:|---:|
| /health | 100 | 0 | 6.90 ms |
| /predict/eta | 100 | 0 | 30.24 ms |
| /predict/cancellation | 100 | 0 | 18.31 ms |
| /recommend | 30 | 0 | 77.01 ms |
| /support | 30 | 0 | 185.80 ms |
| /metrics | 30 | 0 | 7.72 ms |

Total benchmark requests: 390.
Total recorded errors: 0.

First-request latency is recorded separately.
Local results are not production performance guarantees.

## Documentation and Evidence

- reports/: Evaluation results, reports and visualizations.
- docs/: Technical documentation and responsible AI.
- models/: Trained model artifacts.
- src/: Machine learning implementation.
- api/: FastAPI application.
- tests/: Automated tests.
- scripts/: Benchmarking and validation scripts.

## Limitations

- All datasets are synthetic.
- Docker runtime health verification completed successfully. All 29 API tests passed in a fresh repository clone.
- Local benchmark results may not generalize to production.
- Geographic fairness disparities require further investigation.
- Human oversight is required for consequential decisions.
- Production readiness requires additional validation.

## Final Project Verification

Verification completed on 20 December 2026.

| Verification | Result |
|---|---|
| Local API regression tests | 29/29 passed |
| Fresh-clone Docker tests | 39/39 passed |
| Dependency verification | PASS |
| Normal release gate | PASS |
| Corrupted release gate | Expected FAIL |
| Saved model artifacts | 4 |
| Prediction monitoring requests | 208 |
| Prediction monitoring errors | 0 |
| RAG retrieval Hit@3 | 87.5% |
| RAG successful cases | 13/16 |
| Fairness audit | 5 cities |

### Final Evaluation Reports

- [Verification log](docs/verification_log.md)
- [Support assistant report](reports/partD_support_assistant.md)
- [Component failure analysis](reports/rag_component_failure_analysis.csv)
- [Judge evaluation](reports/rag_official_judge_scores.csv)
- [Judge agreement](reports/rag_official_judge_agreement.csv)
- [Release gate results](reports/release_gate_results.json)
- [Docker verification](reports/docker_api_verification.json)
- [Monitoring metrics](reports/api_monitoring_metrics.json)
- [Fairness summary](reports/fairness_summary.json)

### Final Limitations

The project uses synthetic data and deterministic RAG and
judge implementations. Independent human accuracy grading was completed for cases 9-16, with a mean human score of 5.00/5, mean judge score of 5.00/5, mean absolute difference of 0.00 and 100% agreement within one point. Final verification passed all 29 local API tests and 39 Docker checks from the fresh checkout. Full model retraining from scratch was not independently verified.

The project is an educational prototype and requires further
validation before production deployment.


## Fresh-Clone Reproduction

Use Python 3.12 and a new virtual environment.
Install the CPU PyTorch dependency first.

    python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt
    python -m pip check
    python tests/api_checks.py

[Final fresh-clone verification evidence](reports/fresh_clone_verification.json)
