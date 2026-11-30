"""Hybrid search and SSE-streaming RAG query endpoints."""

import asyncio
from collections.abc import AsyncGenerator
import json
import time
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from app.models.schemas import SearchRequest, SearchResponse
from app.services.llm import build_citations

router = APIRouter(prefix="/api", tags=["search"])


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/search", response_model=SearchResponse)
async def hybrid_search(request: Request, body: SearchRequest) -> SearchResponse:
    """Execute direct hybrid (vector + keyword RRF) search without LLM generation."""
    t0 = time.perf_counter()
    embedder = request.app.state.embedder
    store = request.app.state.store
    metrics = request.app.state.metrics

    q_emb = await embedder.embed_query(body.query)
    results, total_chunks = await store.search(
        query=body.query,
        query_embedding=q_emb,
        top_k=body.top_k,
        mode=body.mode,
        document_ids=body.document_ids,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    metrics["retrieval_latencies_ms"].append(latency_ms)
    metrics["total_queries"] += 1

    return SearchResponse(
        query=body.query,
        mode=body.mode,
        latency_ms=latency_ms,
        total_chunks_searched=total_chunks,
        results=results,
    )


@router.post("/query/stream")
async def stream_rag_query(request: Request, body: SearchRequest) -> StreamingResponse:
    """Stream a citation-grounded RAG answer over Server-Sent Events (SSE).

    Events emitted:
      - `metadata`: retrieval latency, cache hit status, similarity, and citations
      - `token`: incremental answer text delta
      - `done`: final timing telemetry (TTFT, total latency, tokens saved)
    """
    embedder = request.app.state.embedder
    store = request.app.state.store
    cache = request.app.state.cache
    llm = request.app.state.llm
    metrics = request.app.state.metrics

    async def event_generator() -> AsyncGenerator[str, None]:
        t_start = time.perf_counter()
        metrics["total_queries"] += 1

        q_emb = await embedder.embed_query(body.query)

        # 1. Check semantic cache first
        if body.use_cache:
            cached = await cache.lookup(q_emb)
            if cached is not None:
                retrieval_ms = round((time.perf_counter() - t_start) * 1000, 2)
                metrics["retrieval_latencies_ms"].append(retrieval_ms)
                yield _sse_event(
                    "metadata",
                    {
                        "cache_hit": True,
                        "cache_similarity": round(cached.similarity, 4),
                        "matched_query": cached.query,
                        "retrieval_ms": retrieval_ms,
                        "mode": body.mode,
                        "citations": cached.citations,
                    },
                )
                first_token_sent = False
                ttft_ms = retrieval_ms
                for word in cached.answer.split(" "):
                    if not first_token_sent:
                        ttft_ms = round((time.perf_counter() - t_start) * 1000, 2)
                        metrics["ttft_ms"].append(ttft_ms)
                        first_token_sent = True
                    yield _sse_event("token", {"delta": word + " "})
                    await asyncio.sleep(0.004)
                total_ms = round((time.perf_counter() - t_start) * 1000, 2)
                yield _sse_event(
                    "done",
                    {
                        "cache_hit": True,
                        "ttft_ms": ttft_ms,
                        "total_ms": total_ms,
                        "tokens_saved": cached.tokens_used,
                    },
                )
                return

        # 2. Hybrid search (vector + keyword RRF)
        chunks, total_chunks = await store.search(
            query=body.query,
            query_embedding=q_emb,
            top_k=body.top_k,
            mode=body.mode,
            document_ids=body.document_ids,
        )
        retrieval_ms = round((time.perf_counter() - t_start) * 1000, 2)
        metrics["retrieval_latencies_ms"].append(retrieval_ms)
        citations = [c.model_dump() for c in build_citations(chunks)]

        yield _sse_event(
            "metadata",
            {
                "cache_hit": False,
                "retrieval_ms": retrieval_ms,
                "total_chunks_searched": total_chunks,
                "mode": body.mode,
                "citations": citations,
            },
        )

        # 3. Stream LLM tokens
        accumulated: list[str] = []
        ttft_ms: float | None = None
        async for delta in llm.stream_answer(body.query, chunks):
            if ttft_ms is None:
                ttft_ms = round((time.perf_counter() - t_start) * 1000, 2)
                metrics["ttft_ms"].append(ttft_ms)
            accumulated.append(delta)
            yield _sse_event("token", {"delta": delta})

        full_answer = "".join(accumulated).strip()
        approx_tokens = max(len(full_answer) // 4 + sum(len(c.content) // 4 for c in chunks), 120)

        if body.use_cache and chunks and full_answer:
            await cache.store(
                query=body.query,
                query_embedding=q_emb,
                answer=full_answer,
                citations=citations,
                tokens_used=approx_tokens,
            )

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        yield _sse_event(
            "done",
            {
                "cache_hit": False,
                "ttft_ms": ttft_ms or total_ms,
                "total_ms": total_ms,
                "tokens_used": approx_tokens,
            },
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
