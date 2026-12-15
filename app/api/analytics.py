"""Observability, user feedback, runtime settings, and evaluation endpoints."""

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from app.core.pipeline import RAGPipeline
from app.evaluation.run_eval import run_full_evaluation
from app.schemas import (
    AnalyticsSummary,
    FeedbackRequest,
    FeedbackResponse,
    IngestionActivityItem,
    QueryLogItem,
    RuntimeSettingsUpdate,
)

router = APIRouter(prefix="/api", tags=["Analytics & Settings"])


def _get_pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


@router.get("/analytics", response_model=AnalyticsSummary)
async def get_analytics(request: Request, limit: int = 25) -> AnalyticsSummary:
    """Return query telemetry, ingestion activity, feedback counts, and cache stats."""
    pipeline = _get_pipeline(request)
    summary = pipeline.observability.get_summary(limit=limit)
    return AnalyticsSummary(
        total_queries=summary["total_queries"],
        abstained_queries=summary["abstained_queries"],
        avg_processing_time_ms=summary["avg_processing_time_ms"],
        avg_retrieval_time_ms=summary["avg_retrieval_time_ms"],
        avg_generation_time_ms=summary["avg_generation_time_ms"],
        cache_hit_rate=summary["cache_hit_rate"],
        helpful_count=summary["helpful_count"],
        not_helpful_count=summary["not_helpful_count"],
        recent_queries=[QueryLogItem(**q) for q in summary["recent_queries"]],
        recent_ingestion_activity=[
            IngestionActivityItem(**item)
            for item in summary["recent_ingestion_activity"]
        ],
        embedding_cache_stats=pipeline.embedding_service.cache_stats(),
        retrieval_cache_stats=pipeline.retriever.cache_stats(),
    )


@router.post("/analytics/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    payload: FeedbackRequest, request: Request
) -> FeedbackResponse:
    """Record helpful / not_helpful feedback for a generated response."""
    pipeline = _get_pipeline(request)
    pipeline.observability.record_feedback(
        query_id=payload.query_id,
        rating=payload.rating,
        comment=payload.comment,
    )
    return FeedbackResponse(
        status="recorded",
        query_id=payload.query_id,
        rating=payload.rating,
    )


@router.get("/settings")
async def get_runtime_settings(request: Request) -> dict[str, Any]:
    """Return non-sensitive runtime configuration."""
    pipeline = _get_pipeline(request)
    return pipeline.settings.safe_dict()


@router.patch("/settings")
async def update_runtime_settings(
    payload: RuntimeSettingsUpdate, request: Request
) -> dict[str, Any]:
    """Update runtime retrieval and generation settings."""
    pipeline = _get_pipeline(request)
    return pipeline.update_runtime_settings(payload)


@router.post("/evaluation/run")
async def run_evaluation_endpoint(request: Request) -> dict[str, Any]:
    """Run retrieval and answer evaluation against evaluation/test_queries.json."""
    pipeline = _get_pipeline(request)
    eval_path = Path("evaluation/test_queries.json")
    if not eval_path.exists():
        raise HTTPException(
            status_code=404, detail="Evaluation dataset evaluation/test_queries.json not found."
        )
    return run_full_evaluation(pipeline=pipeline, dataset_path=eval_path)
