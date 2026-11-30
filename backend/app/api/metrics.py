"""Healthcheck and live performance/cost telemetry endpoints."""

from fastapi import APIRouter, Request
import numpy as np
from app.models.schemas import MetricsSummary

router = APIRouter(prefix="/api", tags=["metrics"])


@router.get("/health")
async def health(request: Request) -> dict[str, str]:
    """Service health and active backend modes."""
    return {
        "status": "ok",
        "storage": request.app.state.store.backend_name,
        "cache": request.app.state.cache.backend_name,
    }


@router.get("/metrics", response_model=MetricsSummary)
async def get_metrics(request: Request) -> MetricsSummary:
    """Return live corpus stats, retrieval latency (avg/p95), TTFT, and semantic cache savings."""
    settings = request.app.state.settings
    store = request.app.state.store
    cache = request.app.state.cache
    metrics = request.app.state.metrics

    total_docs, total_chunks = await store.count_stats()
    latencies = metrics["retrieval_latencies_ms"]
    ttfts = metrics["ttft_ms"]

    total_cache_checks = cache.hits + cache.misses
    hit_rate = round((cache.hits / total_cache_checks) * 100, 1) if total_cache_checks else 0.0
    # Blended estimate: ~$0.002 per 1K tokens
    cost_saved = round((cache.tokens_saved / 1000.0) * 0.002, 5)

    avg_ret = round(float(np.mean(latencies)), 2) if latencies else 0.0
    p95_ret = round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0
    avg_ttft = round(float(np.mean(ttfts)), 2) if ttfts else 0.0

    return MetricsSummary(
        storage_backend=store.backend_name,
        cache_backend=cache.backend_name,
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        total_documents=total_docs,
        total_chunks=total_chunks,
        total_queries=metrics["total_queries"],
        cache_hits=cache.hits,
        cache_misses=cache.misses,
        cache_hit_rate=hit_rate,
        estimated_tokens_saved=cache.tokens_saved,
        estimated_cost_saved_usd=cost_saved,
        avg_retrieval_ms=avg_ret,
        p95_retrieval_ms=p95_ret,
        avg_ttft_ms=avg_ttft,
    )
