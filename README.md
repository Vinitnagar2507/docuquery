# DocuQuery — Production RAG & Semantic Code/Document Search Engine

**Stack:** Python · FastAPI · PostgreSQL (`pgvector` HNSW) · Redis · React (SSE Streaming)

DocuQuery is an end-to-end Retrieval-Augmented Generation (RAG) and semantic code/document search platform. It supports multi-format technical document ingestion, hybrid keyword + vector similarity search via **Reciprocal Rank Fusion (RRF)**, **citation-grounded** streaming answers over **Server-Sent Events (SSE)**, and **semantic response caching** to cut LLM token costs and time-to-first-token (TTFT).

---

## Architecture

```text
React + Vite UI (SSE Stream + Citations Drawer + Live Metrics)
        │
        ▼
FastAPI Async Backend (/api/documents/upload, /api/search, /api/query/stream, /api/metrics)
   ├── Async Ingestion Pipeline ──▶ Multi-Format Chunker (PDF, Markdown, Code AST, TXT)
   ├── Pluggable Embedder       ──▶ 384-dim Dense Vectors (Local / OpenAI / Gemini)
   ├── Semantic Cache           ──▶ Redis (cos ≥ 0.92) / In-Memory Fallback
   └── Hybrid Search Store      ──▶ PostgreSQL (pgvector HNSW + tsvector GIN) / SQLite+NumPy+FTS5
                                        └── Reciprocal Rank Fusion (RRF, k=60)
```

---

## Key Features

1. **Hybrid Keyword + Vector Search (RRF)**
   - Combines dense cosine similarity (`pgvector` HNSW `m=16, ef_construction=64`) with full-text keyword ranking (`tsvector` GIN / SQLite FTS5 BM25) using Reciprocal Rank Fusion.
   - Switchable live between **Hybrid (RRF)**, **Vector**, and **Keyword** modes, with optional per-document scoping.
2. **Asynchronous Multi-Format Ingestion**
   - `POST /api/documents/upload` queues non-blocking background jobs (`queued -> parsing -> chunking -> embedding -> indexing -> completed`).
   - Structure-aware chunking: Markdown heading sections, code function/class/DDL boundaries with line numbers, and page-numbered PDFs.
3. **Semantic Caching & Token Cost Reduction**
   - Query embeddings are matched against cached responses (`cosine_similarity >= 0.92`).
   - Cache hits bypass LLM generation, reducing TTFT and tracking estimated tokens & USD saved.
4. **Streaming SSE & Citation Grounding**
   - `POST /api/query/stream` emits `metadata` (citations, retrieval latency, cache status), `token` deltas, and `done` telemetry (`ttft_ms`, `total_ms`).

---

## Quick Start (Local Mode — Zero External Dependencies)

### 1. Backend
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
```
Open **http://localhost:5173** in your browser. Sample technical docs & Python code are automatically seeded on first startup.

---

## Production Mode (Docker Compose: PostgreSQL `pgvector` + Redis)

```bash
cp .env.example .env
docker compose up --build
```
This launches:
- `pgvector/pgvector:pg16` initialized with `backend/alembic_init.sql` (HNSW + GIN `tsvector` indexes)
- `redis:7-alpine` for semantic response caching
- FastAPI backend on `:8000`
- React frontend on `:5173`

---

## Running Tests

```bash
cd backend
pytest -v
```
