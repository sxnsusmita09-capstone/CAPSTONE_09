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

## Project Status

- [x] Repository setup
- [x] Environment setup
- [x] Synthetic data generation
- [x] Initial dataset inspection
- [ ] Data preprocessing
- [ ] Model development
- [ ] Model evaluation
- [ ] Application development
- [ ] Final documentation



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
- [Data Quality Report](reports/data_quality_report.txt)

### Project Status

- [x] Data generation
- [x] Data quality assessment
- [x] Data preprocessing
- [x] Data cleaning
- [x] Feature engineering
- [x] Final dataset validation
- [x] Preprocessing documentation
- [ ] Exploratory data analysis
- [ ] Machine learning model development
- [ ] Model evaluation
- [ ] Deployment
