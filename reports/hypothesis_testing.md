
# Task 8: Hypothesis Testing and Statistical Inference

## 1. Objective

The objective of this task is to apply statistical hypothesis testing
to the Zomato Order Intelligence Platform to investigate:

- Differences in delivery time under different weather conditions.
- Association between weather conditions and order cancellation.
- Differences in order value between promotional and non-promotional orders.
- Statistical significance and practical importance of observed differences.

## 2. Dataset

- Input file: `data/processed/orders_train_merged.csv`
- Total observations: 9,600
- Dataset: Training dataset
- Significance level (alpha): 0.05
- Confidence level: 95%

The analysis uses the training dataset to preserve the separation
between training and testing data.

## 3. Libraries Used

- Python
- Pandas
- NumPy
- SciPy

## 4. Statistical Tests

| Test | Purpose |
|---|---|
| Shapiro-Wilk | Assess normality |
| Levene's test | Assess equality of variances |
| Welch's t-test | Compare delivery times during heavy rain and clear weather |
| One-way ANOVA | Compare delivery times across weather conditions |
| Tukey HSD | Perform post-hoc pairwise comparisons |
| Chi-square test | Assess association between weather and cancellation |
| Mann-Whitney U | Compare promotional and non-promotional order values |

## 5. Statistical Assumption Checks

### 5.1 Normality

The Shapiro-Wilk test indicated evidence of non-normality
in delivery time and order value distributions.

For groups exceeding 5,000 observations, a sample of
5,000 observations was used for normality testing.

Given the large group sizes, parametric tests were retained
for delivery time comparisons, with appropriate caution.

The Mann-Whitney U test was selected for order value
because of its strongly non-normal distribution.

### 5.2 Homogeneity of Variance

| Comparison | Levene statistic | P-value | Decision |
|---|---:|---:|---|
| Clear vs heavy rain delivery time | 0.290001 | 0.590236 | Fail to reject H0 |
| Delivery time across weather groups | 0.288462 | 0.749422 | Fail to reject H0 |
| Order value across promotion groups | 1.264238 | 0.260879 | Fail to reject H0 |

The results do not provide sufficient evidence of unequal
variances.

### 5.3 Chi-square Expected Frequencies

| Weather | Expected not cancelled | Expected cancelled |
|---|---:|---:|
| Clear | 6339.985312 | 443.014687 |
| Heavy rain | 696.342188 | 48.657812 |
| Rain | 1936.672500 | 135.327500 |

Minimum expected frequency: 48.657812.

All expected frequencies exceed 5, satisfying the
expected-frequency assumption.

## 6. Welch's Independent Samples t-test

### Research Question

Does mean delivery time differ between heavy rain
and clear weather conditions?

### Hypotheses

- H0: Mean delivery time is equal under both conditions.
- H1: Mean delivery time differs between the two conditions.

### Descriptive Statistics

| Weather | Observations | Mean (min) | SD (min) |
|---|---:|---:|---:|
| Clear | 6783 | 51.414492 | 13.851900 |
| Heavy rain | 745 | 65.051141 | 13.432550 |

### Test Results

| Metric | Value |
|---|---:|
| t-statistic | 26.220441 |
| Degrees of freedom | 926.558634 |
| P-value | 8.508136e-114 |
| Mean difference (minutes) | 13.636649 |
| Cohen's d | 0.987375 |
| Hedges' g | 0.987277 |
| 95% CI lower | 12.615983 |
| 95% CI upper | 14.657314 |

### Decision

Reject H0 at alpha = 0.05.

### Interpretation

Delivery time is significantly higher during heavy rain
than during clear weather.

Heavy rain is associated with an average increase of
approximately 13.64 minutes in delivery time.

Cohen's d indicates a large standardized effect size.

## 7. One-way ANOVA

### Research Question

Does mean delivery time differ across weather conditions?

### Hypotheses

- H0: Mean delivery time is equal across all weather groups.
- H1: At least one weather group has a different mean delivery time.

### Descriptive Statistics

| Weather | Count | Mean (min) | SD (min) | Median (min) |
|---|---:|---:|---:|---:|
| Clear | 6783 | 51.414492 | 13.851900 | 49.70 |
| Rain | 2072 | 57.338803 | 13.916493 | 55.45 |
| Heavy rain | 745 | 65.051141 | 13.432550 | 63.20 |

### Test Results

| Metric | Value |
|---|---:|
| F-statistic | 414.978360 |
| Between-group degrees of freedom | 2 |
| Within-group degrees of freedom | 9597 |
| P-value | 1.406268e-173 |
| Eta squared | 0.079597 |
| Omega squared | 0.079398 |
| Cohen's f | 0.294076 |
| Explained variance (%) | 7.959722 |

### Decision

Reject H0 at alpha = 0.05.

### Interpretation

Mean delivery time differs significantly across
weather conditions.

Weather group membership accounts for approximately
7.96% of the observed variation in delivery time
in the training dataset.

The effect size indicates a moderate association.

## 8. Tukey HSD Post-hoc Analysis

Tukey HSD was performed following the significant
one-way ANOVA result to identify differences between
individual weather groups.

Mean differences are calculated as Group 1 minus Group 2.

| Group 1 | Group 2 | Mean difference (min) | 95% CI lower | 95% CI upper | Decision |
|---|---|---:|---:|---:|---|
| Clear | Rain | -5.924311 | -6.738267 | -5.110355 | Reject H0 |
| Clear | Heavy rain | -13.636649 | -14.888242 | -12.385056 | Reject H0 |
| Rain | Heavy rain | -7.712338 | -9.097603 | -6.327073 | Reject H0 |

All three pairwise comparisons are statistically
significant at alpha = 0.05.

The confidence intervals exclude zero.

Very small adjusted p-values are subject to numerical
precision limitations and should not be interpreted
as exactly zero.

### Interpretation

The observed delivery time follows the pattern:

Clear weather < Rain < Heavy rain

Delivery time increases across progressively
more severe weather conditions.

## 9. Chi-square Test of Independence

### Research Question

Is weather condition associated with order cancellation?

### Hypotheses

- H0: Weather condition and order cancellation are independent.
- H1: Weather condition and order cancellation are associated.

### Observed Frequencies

| Weather | Not cancelled | Cancelled | Total | Cancellation rate (%) |
|---|---:|---:|---:|---:|
| Clear | 6385 | 398 | 6783 | 5.867610 |
| Rain | 1948 | 124 | 2072 | 5.984556 |
| Heavy rain | 640 | 105 | 745 | 14.093960 |
| Total | 8973 | 627 | 9600 | 6.531250 |

### Test Results

| Metric | Value |
|---|---:|
| Chi-square statistic | 75.706834 |
| Degrees of freedom | 2 |
| P-value | 3.634711e-17 |
| Cramer's V | 0.088804 |
| Minimum expected frequency | 48.657812 |

### Decision

Reject H0 at alpha = 0.05.

### Interpretation

Weather condition is significantly associated with
order cancellation.

Heavy rain has the highest cancellation rate (14.09%),
approximately 2.40 times the cancellation rate
during clear weather.

However, Cramer's V indicates a weak overall association.

Other operational factors may also contribute to
order cancellation.

## 10. Mann-Whitney U Test

### Research Question

Does the distribution of order value differ between
promotional and non-promotional orders?

### Hypotheses

- H0: Order value distributions are equal between the groups.
- H1: Order value distributions differ between the groups.

### Descriptive Statistics

| Promotion used | Count | Mean (INR) | SD (INR) | Median (INR) |
|---|---:|---:|---:|---:|
| No | 6732 | 1008.067588 | 2647.677633 | 709.00 |
| Yes | 2868 | 1076.034170 | 2976.372529 | 719.50 |

### Test Results

| Metric | Value |
|---|---:|
| Mann-Whitney U statistic | 9778793 |
| P-value | 0.314142 |
| Median difference (INR) | 10.50 |
| Rank-biserial correlation | 0.012959 |
| Total observations | 9600 |

### Decision

Fail to reject H0 at alpha = 0.05.

### Interpretation

There is insufficient statistical evidence of a difference
in order value distributions between promotional and
non-promotional orders.

The rank-biserial correlation indicates a negligible
effect size.

The observed median difference of INR 10.50 does not
establish a statistically significant promotional effect.

Failure to reject H0 does not prove that the two
distributions are identical.

## 11. Consolidated Hypothesis Testing Results

| Test | Statistic | P-value | Decision |
|---|---:|---:|---|
| Welch's t-test | 26.220441 | 8.508136e-114 | Reject H0 |
| One-way ANOVA | 414.978360 | 1.406268e-173 | Reject H0 |
| Chi-square independence | 75.706834 | 3.634711e-17 | Reject H0 |
| Mann-Whitney U | 9778793 | 0.314142 | Fail to reject H0 |

All three Tukey HSD pairwise comparisons were significant.

## 12. Effect Size Summary

| Statistical test | Effect size measure | Value | Interpretation |
|---|---|---:|---|
| Welch's t-test | Cohen's d | 0.987375 | Large |
| Welch's t-test | Hedges' g | 0.987277 | Large |
| One-way ANOVA | Eta squared | 0.079597 | Moderate |
| One-way ANOVA | Omega squared | 0.079398 | Moderate |
| One-way ANOVA | Cohen's f | 0.294076 | Moderate |
| Chi-square | Cramer's V | 0.088804 | Weak |
| Mann-Whitney U | Rank-biserial correlation | 0.012959 | Negligible |

Effect size interpretations use conventional guidelines
and should be considered alongside business context.

## 13. Business Insights and Recommendations

### Weather-aware Delivery Planning

- Incorporate weather information into delivery time prediction.
- Consider additional delivery time buffers during rainfall.
- Improve estimated delivery time communication during heavy rain.
- Evaluate weather-aware delivery partner allocation.

### Cancellation Risk Management

- Monitor orders placed during heavy rain.
- Provide proactive customer notifications about delays.
- Investigate additional factors associated with cancellation.
- Evaluate weather-aware cancellation prediction models.

### Promotion Strategy

- Do not assume that promotions increase order value.
- Evaluate promotion effectiveness using additional business metrics.
- Investigate customer segmentation and promotion types.
- Consider controlled A/B testing for causal evaluation.

## 14. Limitations

- The dataset is synthetically generated.
- Statistical significance does not establish causality.
- Large sample sizes can produce very small p-values.
- Normality tests indicated departures from normality.
- Independence of observations has not been independently verified.
- Repeated customers or restaurants may introduce dependence.
- Extreme order values may influence descriptive statistics.
- Potential confounding variables were not controlled in these tests.
- No global multiple-testing correction was applied across the
  four primary hypothesis tests.
- Tukey HSD accounts for multiple pairwise weather comparisons.
- Delivery time comparisons use recorded delivery time values;
  the treatment of cancelled orders should be considered when
  interpreting operational delivery performance.
- Findings require validation using real-world operational data.

## 15. Reproducibility

Python script:

`src/hypothesis_testing.py`

Run from the repository root:

```bash
python src/hypothesis_testing.py
```

The script generates eight CSV reports in the `reports/` directory.

## 16. Generated Reports

| Report | Description |
|---|---|
| `hypothesis_assumption_checks.csv` | Statistical assumption checks |
| `hypothesis_cancellation_summary.csv` | Cancellation frequencies and rates |
| `hypothesis_chi_square_expected.csv` | Expected contingency table frequencies |
| `hypothesis_effect_sizes.csv` | Effect sizes and confidence intervals |
| `hypothesis_promotion_summary.csv` | Order value statistics by promotion |
| `hypothesis_test_results.csv` | Consolidated statistical test results |
| `hypothesis_tukey_posthoc.csv` | Pairwise post-hoc comparisons |
| `hypothesis_weather_summary.csv` | Delivery time statistics by weather |

## 17. Conclusion

Hypothesis testing identified statistically significant
differences in delivery time across weather conditions
and a significant association between weather and
order cancellation.

Heavy rain was associated with longer delivery times
and higher cancellation rates.

The comparison of promotional and non-promotional
orders did not provide sufficient evidence of a
difference in order value distributions.

These findings provide a statistical foundation for
subsequent feature selection, predictive modelling,
weather-aware operational planning and business
decision-making.

All eight generated CSV reports were validated
against the manually calculated statistical results.

