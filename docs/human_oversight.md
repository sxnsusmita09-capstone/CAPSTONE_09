# Human Oversight and Risk Management

## 1. Objective

Ensure that AI predictions support human decisions
rather than replace accountable decision-makers.

## 2. Cancellation Risk Bands

Proposed operational risk bands:

| Risk band | Predicted probability | Action |
|---|---|---|
| Low | Below 0.148793 | Routine monitoring |
| Medium | 0.148793 to below 0.30 | Human review |
| High | 0.30 and above | Priority human review |

The lower boundary approximates the optimized model
threshold. The 0.30 boundary is a proposed operational
rule and has not been independently optimized.

These bands are decision-support recommendations,
not calibrated guarantees of cancellation probability.

## 3. ETA Oversight

- Display predicted delivery time as an estimate.
- Allow operational staff to override predictions.
- Investigate unusually large prediction errors.
- Escalate severe delivery delays.

## 4. Cancellation Oversight

- Never automatically cancel orders based on risk scores.
- Review relevant operational circumstances.
- Avoid punitive decisions based solely on predictions.
- Record the reason for any human override.

## 5. Recommendation Oversight

- Allow customers to ignore recommendations.
- Monitor popularity bias and coverage.
- Provide fallback recommendations for cold-start cases.

## 6. Customer Support Escalation

Escalate to a human agent when:

- No reliable policy context is available.
- The question concerns sensitive personal information.
- A customer disputes a refund or payment.
- A complaint requires discretionary judgment.
- The assistant refuses a legitimate request.
- The customer explicitly requests human assistance.

## 7. Release Governance

Proposed release approval process:

1. Validate data quality.
2. Verify model performance.
3. Check prediction validity.
4. Run API regression tests.
5. Review fairness and privacy findings.
6. Review drift and monitoring results.
7. Obtain accountable human approval.

A failed release gate blocks model promotion until
the underlying issue is investigated and resolved.

## 8. Incident Response

- Identify and document the incident.
- Assess affected users and services.
- Suspend unsafe automated actions.
- Restore a previously validated model if necessary.
- Investigate the root cause.
- Validate corrective actions before redeployment.

## 9. Accountability

Proposed responsibilities:

- ML engineer: Model validation and monitoring.
- Operations team: Review and override predictions.
- Support team: Handle escalated customer queries.
- Privacy reviewer: Review data protection risks.
- Release owner: Approve or reject model promotion.

## 10. Limitations

This document defines proposed governance procedures.

Human review workflows, approval systems and incident
management processes have not been deployed as
production operational services.
