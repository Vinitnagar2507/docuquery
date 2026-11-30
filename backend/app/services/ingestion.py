"""Asynchronous document ingestion pipeline with job status tracking."""

import asyncio
import time
import uuid
from app.config import Settings
from app.models.schemas import IngestionJobStatus
from app.services.cache import SemanticCacheService
from app.services.chunker import chunk_document
from app.services.embedder import EmbeddingService
from app.services.store import HybridSearchStore


class IngestionPipeline:
    """Manages non-blocking async parsing, chunking, embedding, and indexing."""

    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingService,
        store: HybridSearchStore,
        cache: SemanticCacheService,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.cache = cache
        self.jobs: dict[str, IngestionJobStatus] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    def enqueue(self, filename: str, raw_bytes: bytes) -> IngestionJobStatus:
        """Queue a document for asynchronous ingestion and return job handle."""
        job_id = str(uuid.uuid4())
        job = IngestionJobStatus(
            job_id=job_id,
            filename=filename,
            status="queued",
            progress=5,
        )
        self.jobs[job_id] = job
        task = asyncio.create_task(self._process(job_id, filename, raw_bytes))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    async def ingest_sync(self, filename: str, raw_bytes: bytes) -> IngestionJobStatus:
        """Run ingestion inline (used for startup sample seeding and tests)."""
        job_id = str(uuid.uuid4())
        self.jobs[job_id] = IngestionJobStatus(
            job_id=job_id,
            filename=filename,
            status="queued",
            progress=5,
        )
        await self._process(job_id, filename, raw_bytes)
        return self.jobs[job_id]

    async def _process(self, job_id: str, filename: str, raw_bytes: bytes) -> None:
        t0 = time.perf_counter()
        job = self.jobs[job_id]
        try:
            job.status = "parsing"
            job.progress = 20
            await asyncio.sleep(0)

            job.status = "chunking"
            job.progress = 40
            file_type, chunks = chunk_document(
                filename=filename,
                raw_bytes=raw_bytes,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            if not chunks:
                raise ValueError(f"No extractable text found in {filename}")

            job.status = "embedding"
            job.progress = 65
            embeddings = await self.embedder.embed_texts([c.content for c in chunks])

            job.status = "indexing"
            job.progress = 85
            doc_info = await self.store.insert_document(
                filename=filename,
                file_type=file_type,
                file_size=len(raw_bytes),
                chunks=chunks,
                embeddings=embeddings,
            )
            await self.cache.invalidate_all()

            job.status = "completed"
            job.progress = 100
            job.document_id = doc_info.id
            job.chunk_count = doc_info.chunk_count
            job.duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            job.duration_ms = round((time.perf_counter() - t0) * 1000, 2)
