"""DocuQuery FastAPI application entrypoint."""

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api import documents, metrics, search
from app.config import get_settings
from app.services.cache import SemanticCacheService
from app.services.embedder import EmbeddingService
from app.services.ingestion import IngestionPipeline
from app.services.llm import StreamingLLMService
from app.services.store import HybridSearchStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize storage, semantic cache, embedder, LLM, and seed sample docs if empty."""
    settings = get_settings()
    store = HybridSearchStore(settings)
    await store.initialize()

    cache = SemanticCacheService(settings)
    await cache.initialize()

    embedder = EmbeddingService(settings)
    llm = StreamingLLMService(settings)
    ingestion = IngestionPipeline(settings, embedder, store, cache)

    app.state.settings = settings
    app.state.store = store
    app.state.cache = cache
    app.state.embedder = embedder
    app.state.llm = llm
    app.state.ingestion = ingestion
    app.state.metrics = {
        "total_queries": 0,
        "retrieval_latencies_ms": [],
        "ttft_ms": [],
    }

    # Seed sample technical documents on first boot so the live demo works immediately
    doc_count, _ = await store.count_stats()
    sample_dir = Path(settings.sample_docs_dir)
    if doc_count == 0 and sample_dir.exists():
        for file_path in sorted(sample_dir.iterdir()):
            if file_path.is_file():
                await ingestion.ingest_sync(file_path.name, file_path.read_bytes())

    try:
        yield
    finally:
        await cache.close()
        await store.close()


app = FastAPI(
    title="DocuQuery — Production RAG & Semantic Search Engine",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(search.router)
app.include_router(metrics.router)
