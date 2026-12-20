import csv
import json
from pathlib import Path

sources = {
    "A": [
        "numpy_pandas_comparison.csv",
    ],
    "B": [
        "eta_baseline_metrics.csv",
        "eta_regression_comparison.csv",
        "eta_advanced_comparison.csv",
        "eta_hyperparameter_runs.csv",
        "cancellation_model_comparison.csv",
        "cancellation_hyperparameter_runs.csv",
        "cancellation_tree_pruning.csv",
        "cancellation_final_evaluation.csv",
        "cancellation_leakage_demo.csv",
        "neural_eta_training_history.csv",
    ],
    "C": [
        "customer_kmeans_comparison.csv",
        "anomaly_method_comparison.csv",
        "anomaly_contamination_sensitivity.csv",
        "recommender_model_comparison.csv",
    ],
    "D": [
        "triage_model_comparison.csv",
        "retrieval_model_comparison.csv",
        "rag_answer_evaluation.csv",
        "rag_llm_judge_scores.csv",
    ],
    "E": [
        "api_latency_benchmark.csv",
    ],
}

rows = []

for part, filenames in sources.items():
    for filename in filenames:
        path = Path("reports") / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        with path.open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))

        print(f"Part {part} | {filename} | {len(records)} records")

        for number, record in enumerate(records, start=1):
            method = (
                record.get("model")
                or record.get("Model")
                or record.get("method")
                or record.get("mode")
                or record.get("strategy")
                or path.stem
            )

            rows.append({
                "experiment_id": f"EXP-{len(rows)+1:04d}",
                "part": part,
                "experiment": path.stem,
                "model_or_method": method,
                "source_file": path.as_posix(),
                "source_row": number,
                "parameters": (
                    record.get("parameters")
                    or record.get("best_parameters")
                    or ""
                ),
                "recorded_results": json.dumps(
                    record, ensure_ascii=False
                ),
            })

output = Path("experiments/experiment_log.csv")

with output.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

assert len(rows) > 0
assert len({r["experiment_id"] for r in rows}) == len(rows)
assert {r["part"] for r in rows} == set("ABCDE")

print("\nEXPERIMENT LOG CREATED SUCCESSFULLY")
print("Total records:", len(rows))
print("Output:", output)
