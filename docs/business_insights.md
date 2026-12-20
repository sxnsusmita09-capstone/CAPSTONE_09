
# Business Insights and Recommendations

## 1. Overview

This document presents the key business insights derived
from exploratory data analysis of the synthetic Zomato
Order Intelligence Platform dataset.

The analysis covers 9,600 training orders across five
Indian cities from January to April 2026. The 2,400 test orders are excluded.

All findings are based on synthetic data and do not
represent actual Zomato operational performance.

## 2. Key Performance Indicators

| Metric | Value |
|---|---:|
| Total orders | 9,600 |
| Unique orders | 9,600 |
| Total cities | 5 |
| Cancelled orders | 627 |
| Non-cancelled orders | 8,973 |
| Cancellation rate | 6.53% |
| Non-cancellation rate | 93.47% |
| Average order value | INR 1,028.37 |
| Average recorded delivery time | 53.75 minutes |
| Average delivery distance | 4.12 km |
| Average preparation time | 18.17 minutes |
| Non-cancelled order value | INR 9,179,228 |

Numerical averages are calculated using available
non-missing observations. Non-cancelled order value
represents recorded order value, not verified revenue
or profit.

## 3. City-wise Business Insights

| City | Total Orders | Order Share | Cancellation Rate |
|---|---:|---:|---:|
| Mumbai | 2,121 | 22.09% | 7.36% |
| Pune | 1,965 | 20.47% | 6.46% |
| Bengaluru | 1,958 | 20.40% | 6.74% |
| Delhi | 1,856 | 19.33% | 5.60% |
| Hyderabad | 1,700 | 17.71% | 6.35% |

### Key Findings

- Mumbai has the highest order volume and cancellation rate.
- Delhi has the lowest cancellation rate.
- Hyderabad has the lowest order volume.
- City name standardization ensures accurate aggregation
  across five unique cities.

### Recommendations

- Investigate cancellation patterns in Mumbai.
- Evaluate operational practices associated with the
  lower cancellation rate in Delhi.
- Allocate delivery resources according to city-wise demand.

## 4. Delivery Time Insights

Pearson correlation analysis identified the following
relationships with delivery time:

| Feature | Correlation |
|---|---:|
| Delivery distance | 0.780 |
| Long-distance indicator | 0.630 |
| Preparation time | 0.368 |
| Rider load | 0.187 |
| Peak-hour indicator | 0.101 |

### Key Findings

- Delivery distance has the strongest observed linear
  association with delivery time.
- Long-distance orders generally have longer delivery times.
- Preparation time has a moderate positive association
  with delivery time.
- Rider load may contribute to delivery delays.

### Recommendations

- Develop distance-aware delivery time prediction models.
- Evaluate restaurant preparation efficiency.
- Investigate rider workload balancing.
- Provide realistic estimated delivery times.

## 5. Cancellation Insights

The overall cancellation rate is 6.53%.

| Feature | Correlation with Cancellation |
|---|---:|
| Recorded delivery time | 0.169 |
| Delivery distance | 0.155 |
| Rider load | 0.157 |
| Long-distance indicator | 0.122 |
| Promotion used | -0.057 |

No examined numerical feature demonstrates a strong
individual linear association with cancellation.

Cancellation prediction should therefore evaluate
multiple features, categorical variables and potential
nonlinear relationships.

## 6. Weather-related Insights

| Weather | Total Orders | Cancellation Rate |
|---|---:|---:|
| Clear | 6,783 | 5.87% |
| Heavy rain | 745 | 14.09% |
| Rain | 2,072 | 5.98% |

Heavy rain has the highest observed cancellation rate,
approximately 2.40 times the clear-weather rate.

### Recommendations

- Incorporate weather information into prediction models.
- Adjust estimated delivery times during adverse weather.
- Improve customer communication during potential delays.
- Prioritize rider safety during severe weather.

## 7. Promotional Insights

| Promotion Status | Total Orders | Cancellation Rate |
|---|---:|---:|
| Without promotion | 6,732 | 7.46% |
| With promotion | 2,868 | 4.36% |

Promotional orders have an approximately 42% lower
observed cancellation rate.

This relationship is observational and does not
establish a causal effect of promotions.

### Recommendations

- Evaluate targeted promotional strategies.
- Investigate the relationship between promotions,
  customer behaviour and cancellation.
- Assess promotional costs before implementation.

## 8. Temporal Insights

| Month | Total Orders | Average Recorded Delivery Time (min) | Cancellation Rate |
|---|---:|---:|---:|
| January 2026 | 2,520 | 53.50 | 6.35% |
| February 2026 | 2,183 | 54.23 | 6.50% |
| March 2026 | 2,461 | 53.13 | 6.22% |
| April 2026 | 2,436 | 54.20 | 7.06% |

### Key Findings

- January has the highest monthly order volume.
- February has the lowest monthly order volume.
- April has the highest cancellation rate.
- Average recorded delivery time remains relatively
  stable across the four months.

### Recommendations

- Monitor hourly, daily and monthly demand patterns.
- Align rider availability with expected order volumes.
- Investigate periods with elevated cancellation rates.

## 9. Feature Selection and Data Leakage Prevention

The correlation analysis supports evaluating the
following candidate predictors:

- Delivery distance
- Long-distance indicator
- Weather
- Rider load available at prediction time
- Order value
- Number of items
- Promotion status
- City
- Order hour
- Weekend indicator
- Peak-hour indicator

Assuming predictions are made at order placement:

- Actual delivery time must not be used as an input
  for cancellation prediction.
- Final cancellation status must not be used as an
  input for delivery time prediction.
- Actual preparation time must be excluded unless it
  is already available at the defined prediction time.
- Features derived from future outcomes must be excluded.
- Imputation, encoding and scaling must be fitted using
  training data only.

Correlated features should be evaluated during model
development rather than removed automatically.

## 10. Business Recommendations Summary

| Business Area | Recommended Action |
|---|---|
| Delivery efficiency | Distance-aware ETA prediction |
| Cancellation management | Develop cancellation risk models |
| Weather management | Weather-aware operational planning |
| Rider management | Evaluate workload balancing |
| City operations | Investigate city-specific cancellation patterns |
| Promotions | Evaluate targeted promotional strategies |
| Demand planning | Use temporal order patterns |

## 11. Supporting Reports

- [Numerical Summary](../reports/eda_numerical_summary.csv)
- [Categorical Summary](../reports/eda_categorical_summary.csv)
- [City-wise Summary](../reports/eda_city_summary.csv)
- [Hourly Summary](../reports/eda_hourly_summary.csv)
- [Daily Summary](../reports/eda_daily_summary.csv)
- [Monthly Summary](../reports/eda_monthly_summary.csv)
- [Correlation Matrix](../reports/eda_correlation_matrix.csv)
- Correlation Heatmap (generated locally; not included in the repository)
- [Weather Cancellation Summary](../reports/eda_cancellation_by_weather.csv)
- [Promotion Cancellation Summary](../reports/eda_cancellation_by_promo_used.csv)

## 12. Limitations

- The dataset is synthetically generated.
- Correlation does not imply causation.
- Missing numerical values may affect descriptive statistics.
- Recorded delivery times require further validation
  for cancelled orders before regression model training.
- Four months of data are insufficient to establish
  annual seasonality.
- Business recommendations require validation using
  real operational data before implementation.

## 13. Conclusion

Exploratory data analysis identified meaningful
relationships between delivery distance, preparation
time, weather, promotions and operational outcomes.

These findings provide a foundation for delivery time
prediction, cancellation risk prediction and subsequent
development of the Zomato Order Intelligence Platform.

[Full EDA methodology and results](exploratory_data_analysis.md)
