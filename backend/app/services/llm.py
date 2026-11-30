"""Streaming RAG generation with citation grounding ([1], [2], ...) across providers."""

import asyncio
from collections.abc import AsyncGenerator
import json
import re
import httpx
from app.config import Settings
from app.models.schemas import Citation, SearchChunkResult


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def build_citations(chunks: list[SearchChunkResult]) -> list[Citation]:
    """Convert retrieved chunks into numbered Citation objects."""
    citations: list[Citation] = []
    for idx, chunk in enumerate(chunks, start=1):
        snippet = chunk.content.strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:217] + "..."
        citations.append(
            Citation(
                index=idx,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                chunk_index=chunk.chunk_index,
                snippet=snippet,
                score=chunk.rrf_score or chunk.vector_score or chunk.keyword_score,
                metadata=chunk.metadata,
            )
        )
    return citations


def _build_rag_prompt(query: str, chunks: list[SearchChunkResult]) -> str:
    context_blocks = []
    for idx, ch in enumerate(chunks, start=1):
        context_blocks.append(
            f"[{idx}] Source: {ch.filename} (chunk #{ch.chunk_index})\n{ch.content}"
        )
    context_str = "\n\n---\n\n".join(context_blocks)
    return (
        "You are DocuQuery, a precise technical RAG assistant. Answer the user's question "
        "using ONLY the provided context chunks. Cite every factual claim inline using "
        "bracketed numbers like [1], [2]. If the context does not contain enough information, "
        "state what is missing clearly.\n\n"
        f"Context:\n{context_str}\n\n"
        f"Question: {query}\n\nAnswer:"
    )


class StreamingLLMService:
    """Streams grounded RAG responses token-by-token via OpenAI, Gemini, or local synthesizer."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def stream_answer(
        self,
        query: str,
        chunks: list[SearchChunkResult],
    ) -> AsyncGenerator[str, None]:
        """Yield incremental answer tokens for SSE streaming."""
        if not chunks:
            msg = (
                "No matching technical documents or code chunks were found in the index. "
                "Try uploading relevant files or switching search mode."
            )
            for word in msg.split(" "):
                yield word + " "
                await asyncio.sleep(0.015)
            return

        provider = self.settings.llm_provider.lower()
        if provider == "openai" and self.settings.openai_api_key:
            async for tok in self._stream_openai(query, chunks):
                yield tok
            return
        if provider == "gemini" and self.settings.gemini_api_key:
            async for tok in self._stream_gemini(query, chunks):
                yield tok
            return

        async for tok in self._stream_local_grounded(query, chunks):
            yield tok

    async def _stream_local_grounded(
        self,
        query: str,
        chunks: list[SearchChunkResult],
    ) -> AsyncGenerator[str, None]:
        """Synthesize a structured, citation-grounded answer from retrieved chunks."""
        query_terms = {
            w.lower() for w in re.findall(r"[a-zA-Z0-9_]{3,}", query)
        }

        lines: list[str] = [f"Based on the indexed technical corpus for **\"{query}\"**:\n\n"]
        used_sources: list[str] = []

        for idx, ch in enumerate(chunks[:4], start=1):
            sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(ch.content) if len(s.strip()) > 20]
            scored_sents = []
            for s in sentences:
                s_terms = set(re.findall(r"[a-zA-Z0-9_]{3,}", s.lower()))
                overlap = len(query_terms & s_terms)
                scored_sents.append((overlap, s))
            scored_sents.sort(key=lambda x: x[0], reverse=True)

            best_excerpt = scored_sents[0][1] if scored_sents else ch.content[:200].strip()
            if len(best_excerpt) > 220:
                best_excerpt = best_excerpt[:217] + "..."

            meta_hint = ""
            if ch.metadata.get("section"):
                meta_hint = f" (`{ch.metadata['section']}`)"
            elif ch.metadata.get("line_start"):
                meta_hint = f" (lines {ch.metadata['line_start']}-{ch.metadata['line_end']})"

            lines.append(f"- **{ch.filename}**{meta_hint}: {best_excerpt} [{idx}]\n")
            used_sources.append(f"[{idx}] {ch.filename}")

        lines.append(
            f"\n**Grounding Summary:** Synthesized from {len(used_sources)} top-ranked RRF chunks "
            f"({', '.join(used_sources)})."
        )

        full_text = "".join(lines)
        # Stream word/punctuation tokens to simulate real LLM SSE TTFT & token flow
        tokens = re.findall(r"\S+\s*|\n+", full_text)
        for tok in tokens:
            yield tok
            await asyncio.sleep(0.012)

    async def _stream_openai(
        self,
        query: str,
        chunks: list[SearchChunkResult],
    ) -> AsyncGenerator[str, None]:
        prompt = _build_rag_prompt(query, chunks)
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream(
                "POST",
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                json={
                    "model": self.settings.openai_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": True,
                    "temperature": 0.2,
                },
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    delta = chunk["choices"][0]["delta"].get("content")
                    if delta:
                        yield delta

    async def _stream_gemini(
        self,
        query: str,
        chunks: list[SearchChunkResult],
    ) -> AsyncGenerator[str, None]:
        prompt = _build_rag_prompt(query, chunks)
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:streamGenerateContent?alt=sse&key={self.settings.gemini_api_key}"
        )
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream(
                "POST",
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = json.loads(line[6:].strip())
                    candidates = payload.get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        for p in parts:
                            if "text" in p:
                                yield p["text"]
