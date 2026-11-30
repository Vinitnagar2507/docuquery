"""Hybrid vector + keyword store supporting PostgreSQL (pgvector HNSW) and SQLite+NumPy."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any
import uuid
import asyncpg
import numpy as np
from pgvector.asyncpg import register_vector
from app.config import Settings
from app.models.schemas import DocumentInfo, SearchChunkResult
from app.services.chunker import TextChunk


FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class HybridSearchStore:
    """Dual-backend hybrid search store using RRF over vector + keyword rankings."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pg_pool: asyncpg.Pool | None = None
        self._sqlite_conn: sqlite3.Connection | None = None
        self.backend_name = "sqlite-numpy-fts5"

        # In-memory NumPy matrix cache for fast local vector search
        self._mem_chunk_ids: list[str] = []
        self._mem_doc_ids: list[str] = []
        self._mem_matrix: np.ndarray | None = None

    async def initialize(self) -> None:
        """Initialize PostgreSQL (pgvector) or local SQLite+FTS5 database."""
        if self.settings.database_url:
            dsn = self.settings.database_url.replace("postgresql+asyncpg://", "postgresql://")
            self._pg_pool = await asyncpg.create_pool(
                dsn=dsn,
                min_size=2,
                max_size=10,
                init=register_vector,
            )
            async with self._pg_pool.acquire() as conn:
                await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        id UUID PRIMARY KEY,
                        filename TEXT NOT NULL,
                        file_type TEXT NOT NULL,
                        file_size INTEGER NOT NULL,
                        chunk_count INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL DEFAULT 'indexed',
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                await conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS document_chunks (
                        id UUID PRIMARY KEY,
                        document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                        chunk_index INTEGER NOT NULL,
                        content TEXT NOT NULL,
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        embedding vector({self.settings.embedding_dim}) NOT NULL,
                        tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                await conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
                    ON document_chunks USING hnsw (embedding vector_cosine_ops)
                    WITH (m = 16, ef_construction = 64);
                    """
                )
                await conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin ON document_chunks USING gin (tsv);"
                )
            self.backend_name = "postgresql-pgvector-hnsw"
            return

        # Local embedded SQLite + FTS5 + NumPy vector index
        db_path = Path(self.settings.local_db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._sqlite_conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._sqlite_conn.row_factory = sqlite3.Row
        cur = self._sqlite_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'indexed',
                created_at TEXT NOT NULL
            );
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS document_chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                metadata TEXT NOT NULL,
                embedding TEXT NOT NULL
            );
            """
        )
        cur.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
            USING fts5(chunk_id UNINDEXED, content, tokenize='porter unicode61');
            """
        )
        self._sqlite_conn.commit()
        self._reload_local_vectors()

    async def close(self) -> None:
        """Release database connections."""
        if self._pg_pool is not None:
            await self._pg_pool.close()
        if self._sqlite_conn is not None:
            self._sqlite_conn.close()

    def _reload_local_vectors(self) -> None:
        """Load local embeddings into a contiguous float32 NumPy matrix for fast search."""
        if self._sqlite_conn is None:
            return
        rows = self._sqlite_conn.execute(
            "SELECT id, document_id, embedding FROM document_chunks ORDER BY rowid"
        ).fetchall()
        if not rows:
            self._mem_chunk_ids = []
            self._mem_doc_ids = []
            self._mem_matrix = None
            return
        self._mem_chunk_ids = [r["id"] for r in rows]
        self._mem_doc_ids = [r["document_id"] for r in rows]
        self._mem_matrix = np.array([json.loads(r["embedding"]) for r in rows], dtype=np.float32)

    async def insert_document(
        self,
        filename: str,
        file_type: str,
        file_size: int,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> DocumentInfo:
        """Persist a document and its embedded chunks."""
        doc_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)

        if self._pg_pool is not None:
            async with self._pg_pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        """
                        INSERT INTO documents (id, filename, file_type, file_size, chunk_count, status, created_at)
                        VALUES ($1, $2, $3, $4, $5, 'indexed', $6)
                        """,
                        uuid.UUID(doc_id),
                        filename,
                        file_type,
                        file_size,
                        len(chunks),
                        now,
                    )
                    records = [
                        (
                            uuid.uuid4(),
                            uuid.UUID(doc_id),
                            chunk.chunk_index,
                            chunk.content,
                            json.dumps(chunk.metadata),
                            np.array(emb, dtype=np.float32),
                        )
                        for chunk, emb in zip(chunks, embeddings)
                    ]
                    await conn.executemany(
                        """
                        INSERT INTO document_chunks (id, document_id, chunk_index, content, metadata, embedding)
                        VALUES ($1, $2, $3, $4, $5::jsonb, $6)
                        """,
                        records,
                    )
        elif self._sqlite_conn is not None:
            cur = self._sqlite_conn.cursor()
            cur.execute(
                """
                INSERT INTO documents (id, filename, file_type, file_size, chunk_count, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'indexed', ?)
                """,
                (doc_id, filename, file_type, file_size, len(chunks), now.isoformat()),
            )
            for chunk, emb in zip(chunks, embeddings):
                cid = str(uuid.uuid4())
                cur.execute(
                    """
                    INSERT INTO document_chunks (id, document_id, chunk_index, content, metadata, embedding)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (cid, doc_id, chunk.chunk_index, chunk.content, json.dumps(chunk.metadata), json.dumps(emb)),
                )
                cur.execute(
                    "INSERT INTO chunks_fts (chunk_id, content) VALUES (?, ?)",
                    (cid, chunk.content),
                )
            self._sqlite_conn.commit()
            self._reload_local_vectors()

        return DocumentInfo(
            id=doc_id,
            filename=filename,
            file_type=file_type,
            file_size=file_size,
            chunk_count=len(chunks),
            status="indexed",
            created_at=now,
        )

    async def list_documents(self) -> list[DocumentInfo]:
        """Return all indexed documents ordered by newest first."""
        if self._pg_pool is not None:
            async with self._pg_pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT id, filename, file_type, file_size, chunk_count, status, created_at "
                    "FROM documents ORDER BY created_at DESC"
                )
                return [
                    DocumentInfo(
                        id=str(r["id"]),
                        filename=r["filename"],
                        file_type=r["file_type"],
                        file_size=r["file_size"],
                        chunk_count=r["chunk_count"],
                        status=r["status"],
                        created_at=r["created_at"],
                    )
                    for r in rows
                ]
        if self._sqlite_conn is not None:
            rows = self._sqlite_conn.execute(
                "SELECT id, filename, file_type, file_size, chunk_count, status, created_at "
                "FROM documents ORDER BY created_at DESC"
            ).fetchall()
            return [
                DocumentInfo(
                    id=r["id"],
                    filename=r["filename"],
                    file_type=r["file_type"],
                    file_size=r["file_size"],
                    chunk_count=r["chunk_count"],
                    status=r["status"],
                    created_at=datetime.fromisoformat(r["created_at"]),
                )
                for r in rows
            ]
        return []

    async def delete_document(self, document_id: str) -> bool:
        """Delete a document and all of its chunks."""
        if self._pg_pool is not None:
            async with self._pg_pool.acquire() as conn:
                res = await conn.execute("DELETE FROM documents WHERE id = $1", uuid.UUID(document_id))
                return res.endswith("1")
        if self._sqlite_conn is not None:
            cur = self._sqlite_conn.cursor()
            cids = [
                r["id"]
                for r in cur.execute(
                    "SELECT id FROM document_chunks WHERE document_id = ?", (document_id,)
                ).fetchall()
            ]
            for cid in cids:
                cur.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
            cur.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            deleted = cur.rowcount > 0
            self._sqlite_conn.commit()
            self._reload_local_vectors()
            return deleted
        return False

    async def count_stats(self) -> tuple[int, int]:
        """Return (total_documents, total_chunks)."""
        if self._pg_pool is not None:
            async with self._pg_pool.acquire() as conn:
                d = await conn.fetchval("SELECT COUNT(*) FROM documents") or 0
                c = await conn.fetchval("SELECT COUNT(*) FROM document_chunks") or 0
                return int(d), int(c)
        if self._sqlite_conn is not None:
            d = self._sqlite_conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            c = self._sqlite_conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
            return int(d), int(c)
        return 0, 0

    async def search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 6,
        mode: str = "hybrid",
        document_ids: list[str] | None = None,
    ) -> tuple[list[SearchChunkResult], int]:
        """Execute hybrid (RRF), vector-only, or keyword-only search."""
        if self._pg_pool is not None:
            return await self._search_postgres(query, query_embedding, top_k, mode, document_ids)
        return self._search_local(query, query_embedding, top_k, mode, document_ids)

    async def _search_postgres(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int,
        mode: str,
        document_ids: list[str] | None,
    ) -> tuple[list[SearchChunkResult], int]:
        assert self._pg_pool is not None
        candidate_k = max(top_k * 4, 24)
        rrf_k = self.settings.rrf_k
        q_vec = np.array(query_embedding, dtype=np.float32)

        async with self._pg_pool.acquire() as conn:
            total_chunks = int(await conn.fetchval("SELECT COUNT(*) FROM document_chunks") or 0)
            doc_filter_sql = ""
            params_vec: list[Any] = [q_vec, candidate_k]
            if document_ids:
                doc_filter_sql = "AND c.document_id = ANY($3::uuid[])"
                params_vec.append([uuid.UUID(d) for d in document_ids])

            vec_rows = []
            if mode in ("hybrid", "vector"):
                vec_rows = await conn.fetch(
                    f"""
                    SELECT c.id::text AS chunk_id, c.document_id::text AS document_id,
                           d.filename, d.file_type, c.chunk_index, c.content, c.metadata,
                           1 - (c.embedding <=> $1) AS vector_score
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE 1=1 {doc_filter_sql}
                    ORDER BY c.embedding <=> $1
                    LIMIT $2
                    """,
                    *params_vec,
                )

            kw_rows = []
            if mode in ("hybrid", "keyword"):
                params_kw: list[Any] = [query, candidate_k]
                kw_filter = ""
                if document_ids:
                    kw_filter = "AND c.document_id = ANY($3::uuid[])"
                    params_kw.append([uuid.UUID(d) for d in document_ids])
                kw_rows = await conn.fetch(
                    f"""
                    SELECT c.id::text AS chunk_id, c.document_id::text AS document_id,
                           d.filename, d.file_type, c.chunk_index, c.content, c.metadata,
                           ts_rank_cd(c.tsv, plainto_tsquery('english', $1)) AS keyword_score
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.tsv @@ plainto_tsquery('english', $1) {kw_filter}
                    ORDER BY keyword_score DESC
                    LIMIT $2
                    """,
                    *params_kw,
                )

        fused = self._fuse_rrf(vec_rows, kw_rows, rrf_k, top_k, mode)
        return fused, total_chunks

    def _search_local(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int,
        mode: str,
        document_ids: list[str] | None,
    ) -> tuple[list[SearchChunkResult], int]:
        if self._sqlite_conn is None or self._mem_matrix is None or len(self._mem_chunk_ids) == 0:
            return [], 0

        total_chunks = len(self._mem_chunk_ids)
        candidate_k = min(max(top_k * 4, 24), total_chunks)
        rrf_k = self.settings.rrf_k
        allowed_docs = set(document_ids) if document_ids else None

        vec_rows: list[dict[str, Any]] = []
        if mode in ("hybrid", "vector"):
            q_vec = np.asarray(query_embedding, dtype=np.float32)
            sims = self._mem_matrix @ q_vec
            if allowed_docs is not None:
                mask = np.array([d in allowed_docs for d in self._mem_doc_ids], dtype=bool)
                sims = np.where(mask, sims, -1e9)
            top_indices = np.argsort(-sims)[:candidate_k]
            selected_ids = [
                (self._mem_chunk_ids[i], float(sims[i]))
                for i in top_indices
                if sims[i] > -1e8
            ]
            if selected_ids:
                placeholders = ",".join("?" for _ in selected_ids)
                rows = self._sqlite_conn.execute(
                    f"""
                    SELECT c.id AS chunk_id, c.document_id, d.filename, d.file_type,
                           c.chunk_index, c.content, c.metadata
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.id IN ({placeholders})
                    """,
                    [cid for cid, _ in selected_ids],
                ).fetchall()
                row_map = {r["chunk_id"]: dict(r) for r in rows}
                for cid, score in selected_ids:
                    if cid in row_map:
                        item = row_map[cid]
                        item["vector_score"] = max(score, 0.0)
                        vec_rows.append(item)

        kw_rows: list[dict[str, Any]] = []
        if mode in ("hybrid", "keyword"):
            tokens = FTS_TOKEN_RE.findall(query.lower())
            if tokens:
                fts_query = " OR ".join(f'"{t}"' for t in tokens[:12])
                rows = self._sqlite_conn.execute(
                    """
                    SELECT f.chunk_id, (-bm25(chunks_fts)) AS keyword_score,
                           c.document_id, d.filename, d.file_type,
                           c.chunk_index, c.content, c.metadata
                    FROM chunks_fts f
                    JOIN document_chunks c ON c.id = f.chunk_id
                    JOIN documents d ON d.id = c.document_id
                    WHERE chunks_fts MATCH ?
                    ORDER BY bm25(chunks_fts)
                    LIMIT ?
                    """,
                    (fts_query, candidate_k * 2),
                ).fetchall()
                for r in rows:
                    if allowed_docs is not None and r["document_id"] not in allowed_docs:
                        continue
                    item = dict(r)
                    item["keyword_score"] = max(float(r["keyword_score"]), 0.0)
                    kw_rows.append(item)
                    if len(kw_rows) >= candidate_k:
                        break

        fused = self._fuse_rrf(vec_rows, kw_rows, rrf_k, top_k, mode)
        return fused, total_chunks

    def _fuse_rrf(
        self,
        vec_rows: list[Any],
        kw_rows: list[Any],
        rrf_k: int,
        top_k: int,
        mode: str,
    ) -> list[SearchChunkResult]:
        """Combine vector and keyword ranked lists via Reciprocal Rank Fusion."""
        merged: dict[str, dict[str, Any]] = {}

        for rank, row in enumerate(vec_rows, start=1):
            cid = row["chunk_id"]
            meta = row["metadata"]
            if isinstance(meta, str):
                meta = json.loads(meta)
            entry = merged.setdefault(
                cid,
                {
                    "chunk_id": cid,
                    "document_id": row["document_id"],
                    "filename": row["filename"],
                    "file_type": row["file_type"],
                    "chunk_index": row["chunk_index"],
                    "content": row["content"],
                    "metadata": meta,
                    "vector_score": 0.0,
                    "keyword_score": 0.0,
                    "rrf_score": 0.0,
                },
            )
            entry["vector_score"] = round(float(row["vector_score"]), 4)
            entry["rrf_score"] += 1.0 / (rrf_k + rank)

        for rank, row in enumerate(kw_rows, start=1):
            cid = row["chunk_id"]
            meta = row["metadata"]
            if isinstance(meta, str):
                meta = json.loads(meta)
            entry = merged.setdefault(
                cid,
                {
                    "chunk_id": cid,
                    "document_id": row["document_id"],
                    "filename": row["filename"],
                    "file_type": row["file_type"],
                    "chunk_index": row["chunk_index"],
                    "content": row["content"],
                    "metadata": meta,
                    "vector_score": 0.0,
                    "keyword_score": 0.0,
                    "rrf_score": 0.0,
                },
            )
            entry["keyword_score"] = round(float(row["keyword_score"]), 4)
            entry["rrf_score"] += 1.0 / (rrf_k + rank)

        if mode == "vector":
            ordered = sorted(merged.values(), key=lambda x: x["vector_score"], reverse=True)
        elif mode == "keyword":
            ordered = sorted(merged.values(), key=lambda x: x["keyword_score"], reverse=True)
        else:
            ordered = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)

        return [
            SearchChunkResult(
                **{**item, "rrf_score": round(float(item["rrf_score"]), 5)}
            )
            for item in ordered[:top_k]
        ]
