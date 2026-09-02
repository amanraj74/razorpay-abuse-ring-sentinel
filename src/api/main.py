"""Abuse-Ring Sentinel — FastAPI application.

Endpoints:
- POST /transactions/score             Score a single transaction
- POST /transactions/score/batch       Score up to 100 transactions
- GET  /rings                          List detected fraud rings
- GET  /rings/{ring_id}                Single ring detail
- POST /rings/{ring_id}/review         Submit human review
- GET  /metrics/summary                Headline metrics
- GET  /metrics/ablation               Ablation study
- GET  /audit/log                      Recent audit entries
- GET  /audit/verify                   Verify hash chain integrity
- POST /webhooks/razorpay              Razorpay webhook (signed)
- GET  /health                         Liveness check

Defense-only: no endpoint mutates Razorpay state. Every irreversible
action requires human-in-the-loop confirmation in a separate workflow.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers import audit, metrics, razorpay_webhook, ring, score
from src.api.scoring import get_engine
from src.config import settings


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("abuse_ring_sentinel")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and graph artifacts at startup."""
    logger.info("Loading scoring engine + model + graph artifacts…")
    engine = get_engine()
    logger.info(
        "Loaded model_version=%s threshold=%.3f",
        engine.model_version, engine.threshold,
    )
    yield
    logger.info("Shutting down.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Abuse-Ring Sentinel",
        description="Graph-intelligence fraud ring detection for Razorpay's payment ecosystem.",
        version="0.3.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(score.router)
    app.include_router(ring.router)
    app.include_router(metrics.router)
    app.include_router(audit.router)
    app.include_router(razorpay_webhook.router)

    @app.get("/health", tags=["meta"])
    def health() -> dict:
        engine = get_engine()
        return {
            "status": "ok",
            "model_version": engine.model_version,
            "graph_version": engine.model_version,
            "timestamp": datetime.utcnow().isoformat(),
        }

    @app.get("/", tags=["meta"])
    def root() -> dict:
        return {
            "service": "Abuse-Ring Sentinel",
            "version": "0.3.0",
            "endpoints": [
                "/health",
                "/docs",
                "/transactions/score",
                "/transactions/score/batch",
                "/rings",
                "/rings/{ring_id}",
                "/rings/{ring_id}/review",
                "/metrics/summary",
                "/metrics/ablation",
                "/audit/log",
                "/audit/verify",
                "/webhooks/razorpay",
            ],
        }

    return app


app = create_app()
