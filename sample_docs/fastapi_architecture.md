# FastAPI Asynchronous RAG Ingestion Pipeline

DocuQuery uses an asynchronous ingestion architecture built on **FastAPI** and `asyncio` to parse, chunk, embed, and index multi-format technical documents without blocking incoming search requests.

## Pipeline Stages
1. **Upload & Enqueue (`POST /api/documents/upload`)**: Accepts PDF, Markdown, source code (`.py`, `.ts`, `.go`, `.sql`), and plain text files, returning a `job_id` immediately.
2. **Structure-Aware Chunking**:
   - Markdown files split along `#`..`####` headings while preserving section metadata.
   - Source code splits along function, class, and DDL boundaries with line range metadata.
   - PDFs extract page-numbered text via `pypdf` and apply overlapping sliding windows.
3. **Batch Embedding & Indexing**: Chunks are embedded into 384-dimensional normalized vectors and persisted atomically with full-text search tokens.
4. **Cache Invalidation**: When new documents are indexed or deleted, stale semantic cache entries are invalidated to prevent outdated citations.
