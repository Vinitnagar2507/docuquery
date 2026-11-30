"""End-to-end tests for DocuQuery chunking, hybrid search, semantic cache, and SSE RAG."""

from pathlib import Path
import sys
import tempfile
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings
from app.main import app
from app.services.chunker import chunk_document


def test_chunk_markdown_preserves_sections():
    md = b"# Overview\nDocuQuery is a RAG engine.\n\n## HNSW Index\nUses pgvector cosine ops."
    file_type, chunks = chunk_document("arch.md", md, chunk_size=200, chunk_overlap=30)
    assert file_type == "markdown"
    assert len(chunks) == 2
    assert chunks[0].metadata["section"] == "Overview"
    assert chunks[1].metadata["section"] == "HNSW Index"


def test_chunk_code_preserves_line_ranges():
    code = b"def alpha():\n    return 1\n\ndef beta():\n    return 2\n"
    file_type, chunks = chunk_document("sample.py", code, chunk_size=200, chunk_overlap=20)
    assert file_type == "py"
    assert len(chunks) >= 2
    assert chunks[0].metadata["strategy"] == "code_ast_boundary"
    assert chunks[0].metadata["line_start"] == 1


def test_api_end_to_end_hybrid_search_cache_and_sse(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = str(Path(tmpdir) / "test_docuquery.db")
        monkeypatch.setenv("LOCAL_DB_PATH", db_file)
        monkeypatch.setenv("DATABASE_URL", "")
        monkeypatch.setenv("REDIS_URL", "")

        # Clear cached settings so monkeypatched env takes effect
        from app.config import get_settings
        get_settings.cache_clear()

        with TestClient(app) as client:
            health = client.get("/api/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            docs = client.get("/api/documents")
            assert docs.status_code == 200
            assert len(docs.json()) >= 3

            # Direct hybrid search
            search_res = client.post(
                "/api/search",
                json={"query": "pgvector HNSW indexing", "top_k": 3, "mode": "hybrid"},
            )
            assert search_res.status_code == 200
            payload = search_res.json()
            assert len(payload["results"]) > 0
            assert payload["results"][0]["rrf_score"] > 0

            # First SSE query -> cache miss
            with client.stream(
                "POST",
                "/api/query/stream",
                json={"query": "How does pgvector HNSW indexing work?", "mode": "hybrid", "use_cache": True},
            ) as stream_resp:
                assert stream_resp.status_code == 200
                body_1 = "".join(stream_resp.iter_text())
            assert "event: metadata" in body_1
            assert "event: token" in body_1
            assert '"cache_hit": false' in body_1

            # Second identical SSE query -> semantic cache hit
            with client.stream(
                "POST",
                "/api/query/stream",
                json={"query": "How does pgvector HNSW indexing work?", "mode": "hybrid", "use_cache": True},
            ) as stream_resp_2:
                assert stream_resp_2.status_code == 200
                body_2 = "".join(stream_resp_2.iter_text())
            assert '"cache_hit": true' in body_2

            metrics = client.get("/api/metrics").json()
            assert metrics["cache_hits"] >= 1
            assert metrics["estimated_tokens_saved"] > 0
