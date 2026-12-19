
"""Zomato Capstone: integrated FastAPI service."""

import json
import logging
import sys
import time

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Literal

from collections import deque

import numpy as np
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, ConfigDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import build_features
from restaurant_recommender import ItemRecommender
from support_assistant import SupportAssistant


# Application configuration

app = FastAPI(
    title="Zomato Intelligence API",
    description=(
        "Delivery ETA, cancellation risk, "
        "restaurant recommendations and "
        "policy-grounded customer support."
    ),
    version="1.0.0",
)

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)

logger = logging.getLogger("zomato_api")

METRICS = {}
METRICS_LOCK = Lock()
RECOMMENDER_LOCK = Lock()
SUPPORT_LOCK = Lock()


# Request validation

class OrderRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    order_ts: datetime

    items: int = Field(gt=0)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    prep_time_min: float = Field(ge=0)
    rider_load: float = Field(ge=0)

    promo_used: Literal[0, 1]

    city: Literal[
        "Bengaluru",
        "Delhi",
        "Hyderabad",
        "Mumbai",
        "Pune",
    ]

    weather: Literal[
        "clear",
        "rain",
        "heavy_rain",
    ]

    payment_mode: Literal[
        "card",
        "cod",
        "upi",
        "wallet",
    ]


class RecommendationRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    user_id: int = Field(gt=0)
    top_n: int = Field(default=5, ge=1, le=20)


class SupportRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    question: str = Field(
        min_length=1,
        max_length=2000,
    )


# Load and cache existing artifacts

@lru_cache(maxsize=1)
def get_eta_model():

    return joblib.load(
        ROOT / "models" / "eta_pipeline.joblib"
    )


@lru_cache(maxsize=1)
def get_cancellation_model():

    return joblib.load(
        ROOT / "models" /
        "cancellation_pipeline.joblib"
    )


@lru_cache(maxsize=1)
def get_cancellation_threshold():

    path = (
        ROOT / "reports" /
        "cancellation_final_summary.json"
    )

    with path.open(
        encoding="utf-8-sig"
    ) as file:

        summary = json.load(file)

    return float(summary["optimized_threshold"])


@lru_cache(maxsize=1)
def get_recommender():

    interactions = pd.read_csv(
        ROOT / "data" / "interactions.csv"
    )

    interactions = (
        interactions.groupby(
            ["user_id", "restaurant_id"],
            as_index=False,
        ).rating.mean()
    )

    return ItemRecommender().fit(interactions)


@lru_cache(maxsize=1)
def get_support_assistant():

    path = (
        ROOT / "reports" / "rag_summary.json"
    )

    with path.open(
        encoding="utf-8-sig"
    ) as file:

        summary = json.load(file)

    return SupportAssistant(
        threshold=float(
            summary["selected_threshold"]
        )
    )


def prepare_features(order):

    frame = pd.DataFrame(
        [order.model_dump()]
    )

    return build_features(frame)


# Structured logging and monitoring

@app.middleware("http")
async def monitor_requests(
    request: Request,
    call_next,
):

    start = time.perf_counter()
    status_code = 500

    try:

        response = await call_next(request)
        status_code = response.status_code

        return response

    finally:

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        route = request.scope.get("route")

        path = getattr(
            route, "path", "unmatched"
        )

        key = f"{request.method} {path}"

        with METRICS_LOCK:

            record = METRICS.setdefault(
                key,
                {
                    "requests": 0,
                    "errors": 0,
                    "total_latency_ms": 0.0,
                    "max_latency_ms": 0.0,
                    "latencies": deque(maxlen=10000),
                },
            )

            record["latencies"].append(latency_ms)
            record["requests"] += 1

            record["errors"] += int(
                status_code >= 400
            )

            record["total_latency_ms"] += (
                latency_ms
            )

            record["max_latency_ms"] = max(
                record["max_latency_ms"],
                latency_ms,
            )

        logger.info(
            json.dumps({
                "method": request.method,
                "endpoint": path,
                "status_code": status_code,
                "latency_ms": round(
                    latency_ms, 3
                ),
            })
        )


# Endpoint 1: health check

@app.get("/health")
def health():

    artifacts = {
        "eta": (
            ROOT / "models" /
            "eta_pipeline.joblib"
        ).is_file(),

        "cancellation": (
            ROOT / "models" /
            "cancellation_pipeline.joblib"
        ).is_file(),

        "interactions": (
            ROOT / "data" /
            "interactions.csv"
        ).is_file(),

        "support_policies": (
            ROOT / "data" /
            "help_center.json"
        ).is_file(),
    }

    if not all(artifacts.values()):

        raise HTTPException(
            status_code=503,
            detail={
                "status": "unavailable",
                "artifacts": artifacts,
            },
        )

    return {
        "status": "healthy",
        "version": app.version,
        "artifacts": artifacts,
    }


# Endpoint 2: ETA prediction

@app.post("/predict/eta")
def predict_eta(order: OrderRequest):

    features = prepare_features(order)

    prediction = float(
        get_eta_model().predict(features)[0]
    )

    return {
        "predicted_eta_minutes": round(
            max(0.0, prediction), 2
        ),
        "model": "Lasso",
    }


# Endpoint 3: cancellation risk

@app.post("/predict/cancellation")
def predict_cancellation(order: OrderRequest):

    features = prepare_features(order)

    probability = float(
        get_cancellation_model()
        .predict_proba(features)[0, 1]
    )

    threshold = get_cancellation_threshold()

    return {
        "cancellation_probability": probability,
        "threshold": threshold,
        "predicted_cancelled": int(
            probability >= threshold
        ),
        "risk_level": (
            "high"
            if probability >= threshold
            else "low"
        ),
        "model": "XGBoost",
    }


# Endpoint 4: restaurant recommendations

@app.post("/recommend")
def recommend(request: RecommendationRequest):

    with RECOMMENDER_LOCK:

        model = get_recommender()

        if request.user_id not in model.matrix.index:

            raise HTTPException(
                status_code=404,
                detail="Unknown user ID",
            )

        recommendations = model.recommend(
            request.user_id,
            n=request.top_n,
        )

    return {
        "user_id": request.user_id,
        "recommendations": [
            {
                "restaurant_id": int(item),
                "predicted_rating": round(
                    float(score), 4
                ),
            }
            for item, score in recommendations
        ],
        "model": "Item-based collaborative filtering",
    }


# Endpoint 5: customer support

@app.post("/support")
def support(request: SupportRequest):

    with SUPPORT_LOCK:

        assistant = get_support_assistant()

        result = assistant.answer(
            request.question
        )

    return {
        **result,
        "backend": "deterministic_extractive_stub",
    }


# Endpoint 6: service monitoring

@app.get("/metrics")
def metrics():

    with METRICS_LOCK:

        endpoints = {}

        for name, record in METRICS.items():

            count = record["requests"]

            endpoints[name] = {
                "requests": count,
                "p50_latency_ms": round(float(np.percentile(record["latencies"], 50)), 3),
                "p95_latency_ms": round(float(np.percentile(record["latencies"], 95)), 3),
                "p99_latency_ms": round(float(np.percentile(record["latencies"], 99)), 3),
                "errors": record["errors"],
                "error_rate": round(
                    record["errors"] / count, 4
                ),
                "average_latency_ms": round(
                    record["total_latency_ms"]
                    / count, 3
                ),
                "max_latency_ms": round(
                    record["max_latency_ms"], 3
                ),
            }

    return {
        "total_requests": sum(
            row["requests"]
            for row in endpoints.values()
        ),
        "endpoints": endpoints,
    }
