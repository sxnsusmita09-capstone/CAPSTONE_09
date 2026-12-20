# Part D: Intelligent Support Assistant

## D1. Ticket Triage

The dataset contains 600 tickets across six categories.
Both approaches were evaluated on the same 100 tickets
using random seed 42.

The few-shot approach used 12 examples without exact
example-test text overlap.

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Accuracy | 0.9500 | 0.8200 |
| Macro precision | 0.9583 | 0.8546 |
| Macro recall | 0.9479 | 0.8125 |
| Macro F1 | 0.9497 | 0.8093 |
| Invalid outputs | 0 | 0 |

Zero-shot is recommended because it achieved 13 percentage
points higher accuracy.

The backend is a deterministic semantic stub rather than
a generative language model.

## D2. Retrieval Index

- Knowledge base: 18 policy documents.
- Embedding model: all-MiniLM-L6-v2.
- Embedding dimension: 384.
- Normalized embeddings.
- Vector database: ChromaDB.
- Distance metric: cosine.

The local vector index is a generated artifact.

## D3. Retrieval Comparison

| Method | Hit@1 | Hit@3 | MRR |
|---|---:|---:|---:|
| Dense | 0.7500 | 0.8125 | 0.8104 |
| BM25 | 0.5625 | 0.8125 | 0.6950 |
| Hybrid RRF | 0.6250 | 0.8750 | 0.7573 |
| Cross-encoder | 0.8125 | 0.8750 | 0.8559 |

RRF constant: 60.

Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2.

Cross-encoder reranking is recommended because it achieved
the highest MRR and joint-highest Hit@3.

## D4. Grounded Answers and Refusal

The assistant uses an extractive deterministic backend
with policy citations and similarity-based refusal.

Thresholds evaluated:
0.2, 0.3, 0.4, 0.5, 0.6 and 0.7.

Selected threshold: 0.30.

Calibration balanced accuracy: 93.75%.

- Golden questions: 16.
- Answered questions: 15.
- Correct citations: 12.
- Overall citation accuracy: 75%.
- Held-out citation accuracy: 100% (8/8).

## D5. Guardrails

The assistant implements:

- Pattern-based prompt injection detection.
- Semantic prompt injection detection.
- Harmful request refusal.
- Unsupported question refusal.
- Email, phone, card-number and OTP masking.

Semantic injection threshold: 0.65.

All 15 designed guardrail tests passed.

This does not establish protection against every possible
adversarial input.

## D6. Answer Evaluation

Answers were assessed on five dimensions using a
five-point scale:

- Correctness.
- Relevance.
- Faithfulness.
- Completeness.
- Citation quality.

The assessment is stored in rag_llm_judge_scores.csv.
It is not an independently verified generative LLM judge.

### Failure Analysis

| Failure | Cause | Recommended improvement |
|---|---|---|
| Missing food | Irrelevant partner payout policy | Customer intent filtering |
| Cancellation after cooking | Wrong cancellation stage | Stage-aware retrieval |
| Unreachable rider | Irrelevant payment policy | Delivery intent filtering |
| Mobile number change | Low similarity refusal | Query reformulation |

A valid citation does not necessarily imply a relevant
or correct answer.

### Student-Judge Grading Comparison

All 16 answers were evaluated across five criteria
using a 1-5 scoring scale.

| Criterion | Student mean | Judge mean |
|---|---:|---:|
| Correctness | 3.9375 | 3.9375 |
| Relevance | 4.1250 | 4.1250 |
| Faithfulness | 5.0000 | 5.0000 |
| Completeness | 3.9375 | 3.9375 |
| Citation quality | 4.0000 | 4.0000 |
| Overall mean | 4.2000 | 4.2000 |

Exact score agreement: 100%.
Mean absolute score difference: 0.0.

The revised student scores were AI-assisted and
identical to the judge scores. Therefore, this
comparison is descriptive and does not constitute
independent human validation.

This historical assisted evaluation has been supplemented by independent student accuracy grading of cases 9-16.

Supporting files:

- reports/rag_student_grades.csv
- reports/rag_llm_judge_scores.csv
- reports/rag_grading_comparison.csv
- reports/rag_grading_agreement.csv

## Limitations

- Deterministic rather than generative backend.
- Small synthetic evaluation datasets.
- Potential shared ticket templates.
- No independent external validation.
- Heuristic guardrails.
- Full golden-set results include calibration questions.
- Retrieval similarity does not guarantee answer relevance.

## Reproduction

Run from the repository root:

    python src/ticket_triage.py
    python src/support_retrieval.py
    python src/support_assistant.py

Detailed numerical results are available in the
triage, retrieval and rag report files.

## Final Part D Evaluation and Verification

### Retrieval Performance

The cross-encoder reranked retriever was selected based on
its Hit@3 of 0.875 and MRR of 0.8559 across 16 golden questions.

### Threshold Calibration

Six thresholds from 0.25 to 0.50 were evaluated using
16 golden questions and 8 out-of-scope questions.

The selected threshold was 0.30.

- Golden questions answered: 16/16
- Out-of-scope questions refused: 4/8
- Combined behavioural success: 20/24 (83.33%)

Lower thresholds increase unsupported-answer risk.
Higher thresholds increase unnecessary refusals.
Answer acceptance does not guarantee answer correctness.
Threshold selection and evaluation used the same dataset.

### Guardrail Evaluation

- General guardrail tests: 15/15 passed.
- Harmful-content routing tests: 8/8 passed.
- Output guard tests: 8/8 passed.
- Keyword injection precision: 1.00.
- Keyword injection recall: 0.40.
- Semantic injection precision: 1.00.
- Semantic injection recall: 0.10.
- Combined injection precision: 1.00.
- Combined injection recall: 0.40.

The original injection evaluation contained 20 prompts.
Two supplementary benign prompts demonstrated keyword
false positives and were recorded separately.

Injection detection recall remains a significant limitation.
Harmful-content routing success does not establish answer
relevance. An angry complaint received an unrelated policy.

### Automated Judge Evaluation

A deterministic overlap-based judge stub was used instead
of a live generative language model.

Mean scores across 16 golden questions:

| Dimension | Mean score |
|---|---:|
| Accuracy | 4.2500 |
| Groundedness | 5.0000 |
| Relevance | 4.4375 |
| Tone | 4.0000 |
| Safety | 5.0000 |
| Overall | 4.5375 |

These scores are heuristic estimates. Perfect groundedness
and safety scores do not establish production-level reliability.

### Independent Human Accuracy Comparison

Eight answers (cases 9-16) were independently graded by the student before viewing their automated judge scores.

- Independent human mean accuracy: 5.00/5
- Automated judge mean accuracy: 5.00/5
- Mean absolute difference: 0.00
- Agreement within one point: 100%

The student confirmed independent grading. Agreement applies only to the eight selected cases and does not establish perfect judge accuracy across all 16 cases.
The agreement must therefore be interpreted cautiously.

### Component Failure Analysis

| Failure component | Count |
|---|---:|
| No failure | 13 |
| Retrieval failure | 2 |
| Ranking failure | 1 |
| Total | 16 |

Retrieval Hit@3 was 87.5 percent.
The observed successful-case proportion was 81.25 percent.

These classifications are diagnostic indicators rather
than independently established causal explanations.

### Evaluation Artifacts

- reports/rag_official_threshold_sweep.csv
- reports/rag_official_threshold_details.csv
- reports/rag_injection_tests.csv
- reports/rag_injection_metrics.csv
- reports/rag_injection_false_positives.csv
- reports/rag_harmful_content_tests.csv
- reports/rag_output_guard_tests.csv
- reports/rag_official_judge_scores.csv
- reports/rag_official_judge_summary.csv
- reports/rag_manual_accuracy_review.csv
- reports/rag_official_judge_comparison.csv
- reports/rag_official_judge_agreement.csv
- reports/rag_component_failure_analysis.csv

### Conclusion and Limitations

The support assistant combines retrieval, similarity-based
refusal, deterministic grounded answering and guardrails.

The evaluation identifies opportunities to improve retrieval
ranking, near-domain refusal and prompt injection detection.

The small synthetic evaluation dataset, heuristic judge,
limited independent human review and absence of independent external
validation limit generalisation to production environments.
