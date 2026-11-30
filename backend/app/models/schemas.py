"""Pydantic request, response, citation, and telemetry schemas."""

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    """Metadata for an indexed document."""

    id: str
    filename: str
    file_type: str
    file_size: int
    chunk_count: int
    status: str = "indexed"
    created_at: datetime


class IngestionJobStatus(BaseModel):
    """Asynchronous document ingestion job status."""

    job_id: str
    filename: str
    status: Literal["queued", "parsing", "chunking", "embedding", "indexing", "completed", "failed"]
    progress: int = Field(ge=0, le=100)
    document_id: str | None = None
    chunk_count: int = 0
    error: str | None = None
    duration_ms: float | None = None


class SearchRequest(BaseModel):
    """Hybrid search or RAG query request."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=20)
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"
    document_ids: list[str] | None = None
    use_cache: bool = True


class SearchChunkResult(BaseModel):
    """A single retrieved chunk with hybrid scoring breakdown."""

    chunk_id: str
    document_id: str
    filename: str
    file_type: str
    chunk_index: int
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    vector_score: float = 0.0
    keyword_score: float = 0.0
    rrf_score: float = 0.0


class SearchResponse(BaseModel):
    """Response for direct hybrid search without LLM generation."""

    query: str
    mode: str
    latency_ms: float
    total_chunks_searched: int
    results: list[SearchChunkResult]


class Citation(BaseModel):
    """Grounded citation linking a [n] marker in the answer to a source chunk."""

    index: int
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    snippet: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class MetricsSummary(BaseModel):
    """Live system, retrieval, and semantic cache metrics."""

    storage_backend: str
    cache_backend: str
    llm_provider: str
    embedding_provider: str
    total_documents: int
    total_chunks: int
    total_queries: int
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    estimated_tokens_saved: int
    estimated_cost_saved_usd: float
    avg_retrieval_ms: float
    p95_retrieval_ms: float
    avg_ttft_ms: float
