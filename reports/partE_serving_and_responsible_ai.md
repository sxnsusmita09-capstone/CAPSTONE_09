# Part E: Deployment, Monitoring and Responsible AI

## 1. Objective

Integrate the predictive models, restaurant recommender
and customer support assistant into a service-oriented
application with testing, monitoring and governance.

## 2. FastAPI Implementation

The API exposes six operational endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Service health |
| POST | /predict/eta | Delivery time prediction |
| POST | /predict/cancellation | Cancellation risk |
| POST | /recommend | Restaurant recommendations |
| POST | /support | Customer support |
| GET | /metrics | Operational monitoring |

Interactive API documentation is available at /docs.

The implementation uses saved model artifacts,
shared feature engineering and input validation.

## 3. Automated Testing

All 29 API tests passed in 27.69 seconds.

Tests cover valid requests, invalid inputs, leakage
field rejection, recommendation behaviour, support
guardrails, monitoring and API documentation.

Evidence:
- tests/test_api.py
- reports/api_test_results.xml

## 4. Latency Benchmarking

A total of 390 benchmark requests were evaluated
with zero recorded errors.

| Endpoint | Requests | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|
| /health | 100 | 5.08 | 6.90 | 8.68 |
| /predict/eta | 100 | 15.35 | 30.24 | 44.15 |
| /predict/cancellation | 100 | 13.66 | 18.31 | 19.37 |
| /recommend | 30 | 65.00 | 77.01 | 79.33 |
| /support | 30 | 165.29 | 185.80 | 188.05 |
| /metrics | 30 | 5.68 | 7.72 | 10.51 |

The support endpoint had the highest measured latency.

Its first-request latency was approximately 5.60 seconds.

These are local benchmark results and do not establish
production throughput or concurrent-load capacity.

Evidence:
- scripts/benchmark_api.py
- reports/api_latency_benchmark.csv

## 5. Operational Monitoring

Monitoring captures:

- Request counts.
- HTTP status codes.
- Error rates.
- Average latency.
- Maximum latency.
- P50, P95 and P99 latency.

Structured logs capture endpoint, request method,
status code and latency.

Evidence:
- api/main.py
- reports/api_monitoring_metrics.json

## 6. Docker Configuration

Container deployment configuration includes:

- Dockerfile.
- .dockerignore.
- requirements-docker.txt.

Docker build and execution remain unverified because
Docker was not available in the local environment
during the initial checks.

No successful container deployment is claimed.

## 7. Release Gates

Release gate verification evaluates data quality,
model performance and prediction validity.

The verification exercise detected an invalid-distance
condition and reported the data_valid_distance gate
as failed.

A failed gate must block production model promotion.

Evidence:
- reports/release_gate_results.json

## 8. Drift Detection

Feature drift is evaluated using the
Kolmogorov-Smirnov test and Population Stability Index.

Five numerical features were monitored:

- Distance.
- Order value.
- Preparation time.
- Rider load.
- Number of items.

Normal test data produced one drift alert.

Artificially shifted data produced four drift alerts.

The normal-data alert illustrates the need to consider
statistical significance alongside practical effect size.

Evidence:
- reports/drift_detection_results.csv
- reports/drift_psi_comparison.png

## 9. Fairness Assessment

Models were evaluated across five cities:
Bengaluru, Delhi, Hyderabad, Mumbai and Pune.

Observed subgroup disparities:

- ETA MAE gap: 0.5227 minutes.
- ETA RMSE gap: 1.4346 minutes.
- True positive rate gap: 0.2743.
- False positive rate gap: 0.0246.
- Predicted positive rate gap: 0.0226.

The true positive rate disparity warrants further review.

Protected demographic attributes are unavailable.
The analysis does not establish demographic fairness.

Evidence:
- reports/fairness_by_city.csv
- reports/fairness_summary.json

## 10. Privacy and Responsible AI

The project uses synthetic data.

Responsible AI documentation addresses:

- Data minimization.
- Personal information risks.
- Target leakage prevention.
- Model limitations.
- Human oversight.
- Risk-based review.
- Support escalation.
- Release governance.
- Incident response.

Evidence:
- docs/privacy_assessment.md
- docs/model_cards.md
- docs/human_oversight.md

## 11. Human Oversight

Cancellation risk predictions are intended to support
human review rather than automatic order cancellation.

ETA predictions are estimates, not guarantees.

Sensitive, ambiguous or unsupported customer queries
should be escalated to human support agents.

## 12. Limitations

- Synthetic datasets.
- Local rather than production benchmarking.
- Docker runtime verification pending.
- Probability calibration not established.
- Geographic rather than demographic fairness analysis.
- Deterministic extractive support answer generation.
- Proposed governance controls are not fully deployed.
- Production security controls require validation.

## 13. Conclusion

The project integrates predictive analytics,
recommendation systems and customer support into
a tested local API prototype.

Monitoring, release validation, drift detection,
fairness evaluation and responsible AI documentation
provide a foundation for controlled deployment.

Further container testing, security validation and
stakeholder approval are required before production use.

## Docker Deployment Verification

Docker Desktop was installed and configured using WSL 2.

The Docker image `zomato-capstone:latest` was successfully built and deployed using the container `zomato-capstone-api`.

The container was healthy and the API was accessible at http://127.0.0.1:8000.

### Verification Results

- Total functional tests: 39
- Passed: 39
- Failed: 0
- Pass rate: 100%
- Health endpoint: HTTP 200
- Required model and data artifacts: Available
- Deployment environment: Local Docker container

### Reproducible Evidence

- `scripts/verify_docker_api.py`
- `reports/docker_api_verification.json`
- `reports/docker_deployment_evidence.txt`

The local containerized deployment was successfully verified. Public cloud deployment was not evaluated.

