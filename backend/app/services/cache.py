"""Semantic response cache backed by Redis or in-memory store."""

from dataclasses import dataclass
import json
import time
from typing import Any
import uuid
import redis.asyncio as redis_async
from app.config import Settings
from app.services.embedder import cosine_similarity


@dataclass
class CachedRAGResponse:
    """Cached query, embedding, generated answer, citations, and token count."""

    cache_id: str
    query: str
    embedding: list[float]
    answer: str
    citations: list[dict[str, Any]]
    tokens_used: int
    similarity: float = 1.0
    created_at: float = 0.0


class SemanticCacheService:
    """Caches RAG responses by query embedding similarity to cut LLM token costs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.threshold = settings.semantic_cache_threshold
        self.ttl = settings.semantic_cache_ttl_seconds
        self._redis: redis_async.Redis | None = None
        self._memory_entries: list[CachedRAGResponse] = []
        self.backend_name = "in-memory-semantic-cache"

        self.hits = 0
        self.misses = 0
        self.tokens_saved = 0

    async def initialize(self) -> None:
        """Connect to Redis if REDIS_URL is configured; otherwise use in-memory cache."""
        if self.settings.redis_url:
            client = redis_async.from_url(self.settings.redis_url, decode_responses=True)
            await client.ping()
            self._redis = client
            self.backend_name = "redis-semantic-cache"

    async def close(self) -> None:
        """Close Redis connection if open."""
        if self._redis is not None:
            await self._redis.aclose()

    async def lookup(self, query_embedding: list[float]) -> CachedRAGResponse | None:
        """Return the closest cached response above similarity threshold, or None."""
        now = time.time()
        best: CachedRAGResponse | None = None
        best_sim = -1.0

        if self._redis is not None:
            keys = await self._redis.keys("docuquery:semcache:*")
            if keys:
                raw_values = await self._redis.mget(keys)
                for raw in raw_values:
                    if not raw:
                        continue
                    data = json.loads(raw)
                    sim = cosine_similarity(query_embedding, data["embedding"])
                    if sim >= self.threshold and sim > best_sim:
                        best_sim = sim
                        best = CachedRAGResponse(
                            cache_id=data["cache_id"],
                            query=data["query"],
                            embedding=data["embedding"],
                            answer=data["answer"],
                            citations=data["citations"],
                            tokens_used=data["tokens_used"],
                            similarity=sim,
                            created_at=data["created_at"],
                        )
        else:
            # Prune expired entries
            self._memory_entries = [
                e for e in self._memory_entries if (now - e.created_at) <= self.ttl
            ]
            for entry in self._memory_entries:
                sim = cosine_similarity(query_embedding, entry.embedding)
                if sim >= self.threshold and sim > best_sim:
                    best_sim = sim
                    best = CachedRAGResponse(
                        cache_id=entry.cache_id,
                        query=entry.query,
                        embedding=entry.embedding,
                        answer=entry.answer,
                        citations=entry.citations,
                        tokens_used=entry.tokens_used,
                        similarity=sim,
                        created_at=entry.created_at,
                    )

        if best is not None:
            self.hits += 1
            self.tokens_saved += best.tokens_used
            return best

        self.misses += 1
        return None

    async def store(
        self,
        query: str,
        query_embedding: list[float],
        answer: str,
        citations: list[dict[str, Any]],
        tokens_used: int,
    ) -> None:
        """Store a newly generated RAG response in the semantic cache."""
        cache_id = str(uuid.uuid4())
        now = time.time()
        payload = {
            "cache_id": cache_id,
            "query": query,
            "embedding": query_embedding,
            "answer": answer,
            "citations": citations,
            "tokens_used": tokens_used,
            "created_at": now,
        }

        if self._redis is not None:
            await self._redis.setex(
                f"docuquery:semcache:{cache_id}",
                self.ttl,
                json.dumps(payload),
            )
        else:
            self._memory_entries.append(
                CachedRAGResponse(
                    cache_id=cache_id,
                    query=query,
                    embedding=query_embedding,
                    answer=answer,
                    citations=citations,
                    tokens_used=tokens_used,
                    created_at=now,
                )
            )
            if len(self._memory_entries) > 200:
                self._memory_entries.pop(0)

    async def invalidate_all(self) -> None:
        """Clear semantic cache when corpus changes (new upload/delete)."""
        self._memory_entries.clear()
        if self._redis is not None:
            keys = await self._redis.keys("docuquery:semcache:*")
            if keys:
                await self._redis.delete(*keys)
