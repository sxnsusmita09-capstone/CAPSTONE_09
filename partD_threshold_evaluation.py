"""Official Part D threshold evaluation."""

import json
from pathlib import Path
import pandas as pd
from src.support_assistant import SupportAssistant


def load_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def main():
    golden = load_json("data/golden_set.json")
    oos = load_json("data/oos_questions.json")

    assert len(golden) == 16
    assert len(oos) == 8

    assistant = SupportAssistant()
    thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

    rows = []
    details = []

    for threshold in thresholds:
        assistant.threshold = threshold

        answered = 0
        refused = 0

        for item in golden:
            result = assistant.answer(item["question"])
            correct = result["status"] == "answered"
            answered += int(correct)

            details.append({
                "threshold": threshold,
                "group": "golden",
                "question": item["question"],
                "status": result["status"],
                "similarity": result.get("similarity"),
                "correct_behaviour": correct
            })

        for item in oos:
            result = assistant.answer(item["question"])
            correct = result["status"] == "refused"
            refused += int(correct)

            details.append({
                "threshold": threshold,
                "group": item["category"],
                "question": item["question"],
                "status": result["status"],
                "similarity": result.get("similarity"),
                "correct_behaviour": correct
            })

        rows.append({
            "threshold": threshold,
            "golden_answered": answered,
            "oos_refused": refused,
            "golden_answered_share": answered / 16,
            "oos_refusal_share": refused / 8,
            "combined_rate": (answered + refused) / 24
        })

        print("Completed threshold:", threshold)

    table = pd.DataFrame(rows)

    best = table.sort_values(
        ["combined_rate", "threshold"],
        ascending=[False, True]
    ).iloc[0]

    table.to_csv(
        "reports/rag_official_threshold_sweep.csv",
        index=False
    )

    pd.DataFrame(details).to_csv(
        "reports/rag_official_threshold_details.csv",
        index=False
    )

    assert len(table) == 6
    assert len(details) == 144

    print("\n--- OFFICIAL THRESHOLD RESULTS ---")
    print(table.to_string(index=False))

    print("\nSelected threshold:", best["threshold"])
    print("Combined rate:", best["combined_rate"])
    print("Total evaluations:", len(details))

    print("OFFICIAL THRESHOLD EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
