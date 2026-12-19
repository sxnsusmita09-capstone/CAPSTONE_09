# Privacy Assessment and Data Protection

## 1. Scope

The Zomato Capstone uses synthetic datasets generated
for educational and model-development purposes.

This assessment covers predictive models, customer
segmentation, recommendations, support retrieval,
ticket triage and API deployment.

## 2. Data Inventory

- anomaly_truth.csv: order identifiers.
- customers.csv: customer identifiers, city and
  purchasing behaviour.
- interactions.csv: user identifiers, restaurant
  identifiers and ratings.
- orders.csv: order identifiers, customer identifiers,
  timestamps, payment mode and operational attributes.
- restaurants.csv: restaurant characteristics.
- tickets.csv: ticket identifiers, free text and category.

## 3. Personally Identifiable Information

The inspected CSV schemas contain no dedicated fields
for names, telephone numbers, email addresses,
residential addresses or bank account details.

Customer and user identifiers are synthetic identifiers.
In a real deployment, equivalent identifiers would be
treated as pseudonymous rather than anonymous.

Free-text support tickets and support queries may
contain personal information. Column inspection alone
does not establish that all text is free of PII.

## 4. Data Minimization

ETA and cancellation models use 14 selected predictors.

Customer IDs, restaurant IDs and order IDs are excluded
from these predictive feature sets.

Identifiers are retained where necessary for
recommendation, evaluation and record linkage.

Payment mode represents a payment category rather
than payment credentials.

## 5. Target Leakage Prevention

Post-outcome information, including cancellation,
refund status and actual delivery time, is excluded
from prediction-time features.

This reduces inappropriate use of unavailable
information during inference.

## 6. Support Assistant Privacy

The support assistant includes output masking and
guardrails for harmful requests and prompt injection.

Low-similarity questions are refused.

Responses are grounded in retrieved support policies.

These controls reduce risk but do not guarantee
complete prevention of personal information disclosure.

## 7. API Logging

Operational monitoring records request method,
endpoint, status code and latency.

Production logging should avoid raw customer queries,
payment credentials and unnecessary identifiers.

## 8. Recommended Production Controls

- Role-based access control.
- Authentication and authorization.
- Encryption in transit and at rest.
- Data retention and deletion policies.
- PII redaction before external model processing.
- Restricted access to model artifacts and datasets.
- Regular privacy and security reviews.
- Human escalation for sensitive customer requests.
- Secrets stored outside the Git repository.

## 9. Retention and Deletion

Production data should be retained only for an
approved business purpose and defined retention period.

Deletion requests should cover relevant records,
derived datasets and downstream systems where applicable.

These are proposed production controls, not verified
features of the educational prototype.

## 10. Residual Risks

- Re-identification through linked behavioural records.
- Personal information embedded in free-text queries.
- Unauthorized access to API endpoints.
- Information disclosure through logs.
- Model and data exposure through repository access.

## 11. Limitations

The assessment is based on synthetic data and inspected
CSV schemas, not a comprehensive production privacy audit.

No formal legal compliance certification is claimed.

Production authentication, encryption, retention
enforcement and access controls require separate
implementation and verification.

## 12. Conclusion

The prototype applies data minimization, explicit
feature selection, leakage prevention and support
assistant guardrails.

Additional privacy and security controls are required
before deployment with real customer information.
