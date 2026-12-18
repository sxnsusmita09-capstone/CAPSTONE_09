"""Part D1: Zero-shot and few-shot support ticket triage."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

SEED = 42
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CATEGORIES = [
    "account",
    "delivery_delay",
    "food_quality",
    "payment_failure",
    "refund",
    "wrong_item",
]

INVALID = "INVALID"

DESCRIPTIONS = {
    "account": "Account access, login, profile, phone number and address changes.",
    "delivery_delay": "Late delivery, delayed orders and delivery tracking.",
    "food_quality": "Poor food quality, spoiled, cold or unhygienic food.",
    "payment_failure": "Failed payment, duplicate charges or money deducted.",
    "refund": "Refund requests, reimbursement and refund status.",
    "wrong_item": "Incorrect dishes, missing items or wrong orders.",
}

ZERO_SHOT_PROMPT = """
Classify the customer support ticket into exactly one category.

Allowed categories:
account, delivery_delay, food_quality,
payment_failure, refund, wrong_item.

Return only the category label.
Do not provide explanations.

Ticket: {ticket}
"""

FEW_SHOT_PROMPT = """
Classify the customer support ticket into exactly one category.

Allowed categories:
account, delivery_delay, food_quality,
payment_failure, refund, wrong_item.

Examples:
{examples}

Return only the category label.
Do not provide explanations.

Ticket: {ticket}
"""


def validate_output(output):
    """Reject outputs outside the allowed category vocabulary."""

    if not isinstance(output, str):
        return INVALID

    output = output.strip()

    return output if output in CATEGORIES else INVALID


class DeterministicTriageStub:
    """Embedding-based simulation of zero-shot and few-shot prompting."""

    def __init__(self, examples):
        self.model = SentenceTransformer(
            MODEL_NAME,
            device="cpu",
        )

        descriptions = [
            DESCRIPTIONS[c] for c in CATEGORIES
        ]

        self.zero_vectors = self.model.encode(
            descriptions,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        self.example_labels = examples["category"].tolist()

        self.example_vectors = self.model.encode(
            examples["text"].tolist(),
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def generate(self, prompt, mode):
        """Return a deterministic category using semantic similarity."""

        ticket = prompt.rsplit("Ticket:", 1)[-1].strip()

        if not ticket:
            return INVALID

        vector = self.model.encode(
            ticket,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        zero_scores = self.zero_vectors @ vector

        if mode == "zero_shot":
            return CATEGORIES[int(np.argmax(zero_scores))]

        if mode == "few_shot":
            example_scores = self.example_vectors @ vector

            category_scores = []

            for i, category in enumerate(CATEGORIES):
                scores = [
                    score
                    for score, label in zip(
                        example_scores,
                        self.example_labels,
                    )
                    if label == category
                ]

                combined = (
                    0.4 * zero_scores[i]
                    + 0.6 * max(scores)
                )

                category_scores.append(combined)

            return CATEGORIES[int(np.argmax(category_scores))]

        raise ValueError(f"Unknown mode: {mode}")


def evaluate(y_true, predictions, mode):
    """Calculate classification metrics including invalid outputs."""

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            predictions,
            labels=CATEGORIES,
            average="macro",
            zero_division=0,
        )
    )

    invalid_count = sum(
        p == INVALID for p in predictions
    )

    metrics = {
        "mode": mode,
        "tickets": len(y_true),
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "invalid_outputs": int(invalid_count),
        "invalid_rate": float(
            invalid_count / len(y_true)
        ),
    }

    labels = CATEGORIES + [INVALID]

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=labels,
    )

    pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    ).to_csv(
        REPORTS / f"triage_{mode}_confusion.csv"
    )

    report = classification_report(
        y_true,
        predictions,
        labels=CATEGORIES,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        REPORTS / f"triage_{mode}_classification.csv"
    )

    return metrics


def main():

    print("\nPART D1: SUPPORT TICKET TRIAGE")
    print("=" * 60)

    tickets = pd.read_csv(DATA / "tickets.csv")

    assert len(tickets) == 600
    assert tickets["ticket_id"].is_unique
    assert not tickets.isna().any().any()
    assert set(tickets["category"]) == set(CATEGORIES)

    development, test = train_test_split(
        tickets,
        test_size=100,
        random_state=SEED,
        stratify=tickets["category"],
    )

    test = test.sort_values(
        "ticket_id"
    ).reset_index(drop=True)

    # Prevent exact evaluation texts from entering examples.
    test_texts = set(
        test["text"].str.strip().str.lower()
    )

    example_pool = development[
        ~development["text"]
        .str.strip()
        .str.lower()
        .isin(test_texts)
    ].drop_duplicates(subset=["text"])

    examples = pd.concat(
        [
            example_pool[
                example_pool["category"] == category
            ].sample(
                n=2,
                random_state=SEED,
            )
            for category in CATEGORIES
        ],
        ignore_index=True,
    )

    assert len(test) == 100
    assert len(examples) == 12

    assert not set(test["ticket_id"]).intersection(
        examples["ticket_id"]
    )

    assert not test_texts.intersection(
        examples["text"].str.strip().str.lower()
    )

    examples.to_csv(
        REPORTS / "triage_few_shot_examples.csv",
        index=False,
    )

    example_text = "\n".join(
        f"Ticket: {row.text}\nCategory: {row.category}"
        for row in examples.itertuples()
    )

    prompts = {
        "zero_shot": ZERO_SHOT_PROMPT,
        "few_shot": FEW_SHOT_PROMPT.replace(
            "{examples}",
            example_text,
        ),
    }

    with open(
        REPORTS / "triage_prompt_templates.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(prompts, file, indent=2)

    print("Evaluation tickets:", len(test))
    print("Few-shot examples:", len(examples))
    print("Exact example/test text overlap: False")
    print("Loading semantic triage stub...")

    stub = DeterministicTriageStub(examples)

    results = test.copy()
    metrics = []

    for mode in ["zero_shot", "few_shot"]:

        print(f"\nRunning {mode} evaluation...")

        raw_outputs = []

        for i, row in enumerate(test.itertuples(), 1):

            prompt = prompts[mode].format(
                ticket=row.text
            )

            output = stub.generate(prompt, mode)

            raw_outputs.append(output)

            if i % 20 == 0:
                print(f"{mode}: {i}/100 completed")

        predictions = [
            validate_output(output)
            for output in raw_outputs
        ]

        results[f"{mode}_raw_output"] = raw_outputs
        results[f"{mode}_prediction"] = predictions

        results[f"{mode}_correct"] = (
            results["category"] == predictions
        )

        metrics.append(
            evaluate(
                test["category"],
                predictions,
                mode,
            )
        )

    comparison = pd.DataFrame(metrics)

    comparison.to_csv(
        REPORTS / "triage_model_comparison.csv",
        index=False,
    )

    results.to_csv(
        REPORTS / "triage_ticket_predictions.csv",
        index=False,
    )

    failures = results[
        ~results["zero_shot_correct"]
        | ~results["few_shot_correct"]
    ]

    failures.to_csv(
        REPORTS / "triage_failure_analysis.csv",
        index=False,
    )

    # Explicit invalid-output validation tests.
    invalid_cases = [
        "",
        None,
        "unknown",
        "refund because payment failed",
        "REFUND",
    ]

    assert all(
        validate_output(case) == INVALID
        for case in invalid_cases
    )

    assert all(
        validate_output(category) == category
        for category in CATEGORIES
    )

    zero_accuracy = metrics[0]["accuracy"]
    few_accuracy = metrics[1]["accuracy"]

    summary = {
        "backend": "Deterministic semantic stub",
        "embedding_model": MODEL_NAME,
        "real_llm_evaluation": False,
        "random_seed": SEED,
        "total_tickets": len(tickets),
        "evaluation_tickets": len(test),
        "categories": CATEGORIES,
        "few_shot_examples": len(examples),
        "same_evaluation_tickets": True,
        "exact_example_test_text_overlap": False,
        "invalid_output_validation_passed": True,
        "zero_shot_accuracy": zero_accuracy,
        "few_shot_accuracy": few_accuracy,
        "accuracy_difference_percentage_points": (
            100 * (few_accuracy - zero_accuracy)
        ),
        "zero_shot_invalid_outputs": (
            metrics[0]["invalid_outputs"]
        ),
        "few_shot_invalid_outputs": (
            metrics[1]["invalid_outputs"]
        ),
        "limitations": [
            "Deterministic simulation, not a generative LLM.",
            "Few-shot mode uses example embedding similarity.",
            "Synthetic tickets may share underlying templates.",
            "Results do not establish real-world generalization.",
        ],
    }

    with open(
        REPORTS / "triage_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2)

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    print("\nFINAL SUMMARY")
    print(json.dumps(summary, indent=2))

    print("\nInvalid-output validation: PASS")
    print("TICKET TRIAGE COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
    