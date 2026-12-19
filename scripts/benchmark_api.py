
"""Benchmark the integrated API using synthetic requests."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.main import app

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

client = TestClient(app)

ORDER = {
    "order_ts": "2026-02-18T14:54:00",
    "items": 1,
    "order_value_inr": 179.0,
    "distance_km": 7.66,
    "prep_time_min": 22.7,
    "rider_load": 2.0,
    "promo_used": 1,
    "city": "Delhi",
    "weather": "rain",
    "payment_mode": "upi",
}

CASES = [
    ("GET", "/health", None, 100),
    ("POST", "/predict/eta", ORDER, 100),
    ("POST", "/predict/cancellation", ORDER, 100),
    ("POST", "/recommend",
     {"user_id": 1, "top_n": 5}, 30),
    ("POST", "/support",
     {"question": "What does ZPOL-GC-04 say?"}, 30),
    ("GET", "/metrics", None, 30),
]


def send(method, endpoint, payload):

    start = time.perf_counter()

    if method == "GET":
        response = client.get(endpoint)
    else:
        response = client.post(
            endpoint, json=payload
        )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    return response, elapsed


def main():

    results = []

    for method, endpoint, payload, count in CASES:

        # First request includes initialization costs.
        first, cold_latency = send(
            method, endpoint, payload
        )

        assert first.status_code == 200

        # Additional warm-up requests.
        for _ in range(3):
            response, _ = send(
                method, endpoint, payload
            )
            assert response.status_code == 200

        latencies = []
        errors = 0

        for _ in range(count):

            response, elapsed = send(
                method, endpoint, payload
            )

            latencies.append(elapsed)

            errors += int(
                response.status_code != 200
            )

        results.append({
            "method": method,
            "endpoint": endpoint,
            "requests": count,
            "errors": errors,
            "error_rate": errors / count,
            "first_request_ms": cold_latency,
            "mean_ms": float(np.mean(latencies)),
            "p50_ms": float(np.percentile(latencies, 50)),
            "p95_ms": float(np.percentile(latencies, 95)),
            "p99_ms": float(np.percentile(latencies, 99)),
            "max_ms": float(np.max(latencies)),
            "requests_per_second": (
                count / (sum(latencies) / 1000)
            ),
        })

        print("Completed:", endpoint)

    table = pd.DataFrame(results)

    table.to_csv(
        REPORTS / "api_latency_benchmark.csv",
        index=False,
    )

    metrics = client.get("/metrics").json()

    with (
        REPORTS / "api_monitoring_metrics.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(metrics, file, indent=2)

    print("\n--- LATENCY BENCHMARK ---")
    print(table.round(3).to_string(index=False))

    assert table["errors"].sum() == 0

    assert (
        table["p50_ms"] <= table["p95_ms"]
    ).all()

    assert (
        table["p95_ms"] <= table["p99_ms"]
    ).all()

    print("\nBENCHMARK COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
