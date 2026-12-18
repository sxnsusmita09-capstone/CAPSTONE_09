# Part C: Customer Intelligence

## 1. Objective

Develop customer segmentation, anomaly detection
and personalized restaurant recommendation systems
using the supplied synthetic datasets.

## 2. Customer Segmentation

A total of 1800 customers were clustered using:

- Monthly orders
- Average order value
- Promotion share
- Late-night ordering share

All four features were standardized before clustering.
Customer identifiers and city were excluded from fitting.

K-Means was evaluated for K = 2 through K = 7,
using random seed 42 and 20 initializations.

WCSS was calculated manually and verified against
scikit-learn inertia.

The Dunn index was calculated directly as:

Minimum inter-cluster pairwise distance divided by
maximum intra-cluster pairwise diameter.

## 3. Optimal Number of Clusters

Selected K: 3

- WCSS: 900.642646
- Dunn index: 0.334182
- Silhouette score: 0.705652

Maximum Dunn index was the selection criterion.

Complete results for all six K values are available in
customer_kmeans_comparison.csv.

## 4. Customer Segment Profiles

| Characteristic | Segment 0 | Segment 1 | Segment 2 |
|---|---:|---:|---:|
| Customers | 338 | 842 | 620 |
| Customer share (%) | 18.78 | 46.78 | 34.44 |
| Monthly orders | 5.08 | 3.06 | 9.01 |
| Average order value (INR) | 647.27 | 280.62 | 421.31 |
| Promotion share (%) | 15.01 | 10.08 | 45.08 |
| Late-night share (%) | 40.16 | 5.45 | 9.74 |

### Segment 0: Late-night premium diners

These customers have the highest average spending
and late-night ordering share.

Business action: Recommend premium restaurants
that remain available during late-night hours.

### Segment 1: Low-engagement customers

This is the largest segment, with relatively low
ordering frequency and average spending.

Business action: Test personalized reactivation offers.

### Segment 2: Frequent promotion seekers

These customers order most frequently and have
the highest promotion dependency.

Business action: Offer targeted discounts with
appropriate profitability and margin controls.

## 5. Principal Component Analysis

PCA was fitted on the standardized customer features.

- PC1 explained variance: 53.410529%
- PC2 explained variance: 40.457350%
- Combined explained variance: 93.867879%

| Segment | PC1 centroid | PC2 centroid |
|---|---:|---:|
| 0 | 1.433960 | 2.230463 |
| 1 | -1.510578 | 0.039807 |
| 2 | 1.269723 | -1.270023 |

The first two principal components preserve most
of the original feature variance.

Customer coordinates, centroid coordinates and
PCA loadings are provided as numerical CSV files.

## 6. Anomaly Detection Dataset

- Original orders: 12400
- Duplicate records removed: 400
- Unique orders: 12000
- Ground-truth anomalies: 120
- Anomaly prevalence: 1%

The original uncapped order values were used to
avoid concealing injected anomalies.

Detection features:

- Number of items
- Order value in INR

Twenty-five missing or invalid item values were
median-imputed.

Ground-truth labels were used for evaluation,
not for fitting the detection models.

## 7. Anomaly Detection Methods

### Z-score

Flag an order when the absolute standardized
value of either feature exceeds 3.

### Interquartile range

Flag an order when either feature lies outside
Q1 - 1.5 x IQR or Q3 + 1.5 x IQR.

### Isolation Forest

Use 200 isolation trees with random seed 42.

The main comparison uses contamination of 1%.

## 8. Anomaly Detection Results

| Method | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Z-score | 120 | 0 | 0 | 11880 | 1.0000 | 1.0000 | 1.0000 |
| IQR | 120 | 37 | 0 | 11843 | 0.7643 | 1.0000 | 0.8664 |
| Isolation Forest | 120 | 0 | 0 | 11880 | 1.0000 | 1.0000 | 1.0000 |

Both Z-score and Isolation Forest detected
all injected anomalies at the tested settings.

## 9. Contamination Sensitivity

| Contamination | Flagged | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5% | 60 | 60 | 0 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 1% | 120 | 120 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 2% | 239 | 120 | 119 | 0 | 0.5021 | 1.0000 | 0.6685 |

Lower contamination missed genuine anomalies.
Higher contamination increased false positives.

The observed number of flagged orders can differ
slightly from the nominal contamination fraction
because of score ties and threshold behavior.

## 10. Anomaly Deployment Recommendation

Recommend Z-score as the initial detection method
because it matches the best observed F1-score
with lower complexity and greater interpretability.

Isolation Forest can be considered for more
complex multivariate anomaly patterns.

These results are retrospective and synthetic.
Independent production validation is required.

## 11. Restaurant Recommendation Dataset

- Original interactions: 19694
- Unique user-restaurant pairs: 19694
- Users: 2996
- Restaurants with interactions: 80
- Training interactions: 16366
- Test interactions: 3328
- Training global mean rating: 2.932299

A deterministic user-wise approximately 80:20 split
was used with random seed 42.

There was no overlap between training and testing
user-restaurant pairs.

## 12. Mean-Centred Cosine Similarity

Each observed rating was centred by subtracting
the corresponding user's training mean.

Restaurant similarity was calculated using
the cosine of centred ratings over common users.

For restaurants i and j:

similarity(i,j) =
sum of products of centred common-user ratings
divided by the product of their Euclidean norms.

Pairs with insufficient common users or zero
denominator were assigned zero similarity.

## 13. Exact Implemented Neighbour Rule

- Minimum common training users: 2
- Maximum neighbours: 10
- Include positively similar restaurants only.
- Include restaurants already rated by the user.
- Sort by descending similarity.
- Break similarity ties by ascending restaurant ID.

The prediction equals the user's mean rating plus
the similarity-weighted mean of neighbouring
rating deviations from that user's mean.

Predictions are clipped to the rating range 1 to 5.

Fallback rules:

- Known user without eligible neighbours: user mean.
- Known user with unseen item: user mean.
- Unknown user: item mean, otherwise global mean.

The numerical neighbour settings are implementation
choices because the available assignment overview
does not specify these numerical values.

## 14. Recommendation Model Evaluation

| Model | Test RMSE |
|---|---:|
| Global mean baseline | 1.183128 |
| Item-based collaborative filtering | 0.952665 |

Relative RMSE improvement: 19.479078%.

The collaborative filtering model outperformed
the global-mean baseline.

Fallback predictions: 430 of 3328 (12.92%).

All evaluation similarities and rating means
were calculated from training interactions only.

## 15. Personalized Top-5 Recommendations

After held-out evaluation, the recommender was
refitted on all available interactions to generate
demonstration recommendations.

| User | Rank 1 | Rank 2 | Rank 3 | Rank 4 | Rank 5 |
|---|---:|---:|---:|---:|---:|
| 1 | 71 | 6 | 56 | 30 | 42 |
| 2 | 68 | 31 | 8 | 59 | 42 |
| 3 | 1 | 11 | 12 | 13 | 14 |
| 4 | 4 | 5 | 6 | 8 | 9 |
| 5 | 42 | 8 | 68 | 4 | 71 |

Values represent restaurant IDs.

Previously rated restaurants were excluded.

All 25 recommendations, predicted ratings and
restaurant metadata are saved in recommender_top5.csv.

Users 3 and 4 have tied predicted scores, indicating
limited differentiation in their recommendation lists.

## 16. Limitations

- All datasets are synthetic.
- K-Means assumes Euclidean cluster geometry.
- Customer segment names are descriptive interpretations.
- Anomaly evaluation is retrospective.
- Perfect anomaly scores do not establish real-world
  generalization.
- Recommendation interactions have no timestamps.
- Random user-wise splitting is not temporal validation.
- Sparse interactions can cause fallback predictions.
- RMSE does not directly measure ranking quality.
- Neighbour hyperparameters were not independently tuned.
- Business actions require prospective validation.

## 17. Final Recommendations

Use three customer segments for targeted engagement.

Use Z-score as the initial interpretable anomaly
detection method.

Use item-based collaborative filtering as the preferred
rating prediction method over the global-mean baseline,
subject to further ranking and production validation.

## 18. Reproducibility

Execute from the repository root:

    python -m src.customer_segmentation
    python -m src.anomaly_detection
    python -m src.restaurant_recommender

All scripts use random seed 42.

Supporting numerical results are stored in reports/.
No image files are generated by these Part C scripts.
