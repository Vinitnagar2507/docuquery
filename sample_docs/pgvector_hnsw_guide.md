# PostgreSQL pgvector HNSW & Hybrid Search Guide

To query **100,000+ text embeddings in under 120ms**, DocuQuery combines approximate nearest neighbor (ANN) vector search with PostgreSQL full-text search using **Reciprocal Rank Fusion (RRF)**.

## HNSW Index Configuration
```sql
CREATE INDEX idx_chunks_embedding_hnsw
ON document_chunks
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
```
- `m = 16`: Number of bi-directional links created for every new element during construction.
- `ef_construction = 64`: Size of the dynamic candidate list during index build, balancing recall and build time.
- `vector_cosine_ops`: Uses cosine distance (`<=>`) for normalized dense embeddings.

## Reciprocal Rank Fusion (RRF)
Pure vector search can miss exact identifiers (like `ef_construction` or error codes), while pure keyword search misses semantic paraphrases. RRF merges both ranked lists using:

`RRF_score(d) = 1 / (k + rank_vector(d)) + 1 / (k + rank_keyword(d))` with `k = 60`.

## Semantic Caching in Redis
Before calling the LLM, DocuQuery computes the query embedding and checks Redis for cached queries with cosine similarity `>= 0.92`. Cache hits bypass LLM generation, cutting API token costs by ~40% and reducing time-to-first-token (TTFT).
