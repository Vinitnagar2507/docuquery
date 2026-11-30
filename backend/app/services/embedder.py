"""Pluggable text embedding service (Local 384-dim dense, OpenAI, Gemini)."""

import hashlib
import math
import re
import httpx
import numpy as np
from app.config import Settings


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class EmbeddingService:
    """Generates normalized dense vector embeddings for documents and queries."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.dim = settings.embedding_dim

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts using the configured provider."""
        if not texts:
            return []

        provider = self.settings.embedding_provider.lower()
        if provider == "openai" and self.settings.openai_api_key:
            return await self._embed_openai(texts)
        if provider == "gemini" and self.settings.gemini_api_key:
            return await self._embed_gemini(texts)
        return [self._embed_local(t) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        vectors = await self.embed_texts([query])
        return vectors[0]

    def _embed_local(self, text: str) -> list[float]:
        """Deterministic 384-dim feature-hashed word + char-trigram dense embedding.

        Produces unit-normalized vectors that capture lexical and subword similarity
        without requiring external model downloads or API keys.
        """
        vec = np.zeros(self.dim, dtype=np.float32)
        lowered = text.lower()
        tokens = TOKEN_RE.findall(lowered)

        # Unigrams + bigrams with sublinear TF weighting
        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.5))
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append((f"tri:{tok[i:i+3]}", 0.5))
        for a, b in zip(tokens, tokens[1:]):
            features.append((f"bi:{a}_{b}", 1.2))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 1) & 1) else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec.tolist()

    async def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        """Call OpenAI embeddings API."""
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                json={
                    "model": self.settings.openai_embedding_model,
                    "input": texts,
                    "dimensions": self.dim,
                },
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]

    async def _embed_gemini(self, texts: list[str]) -> list[list[float]]:
        """Call Gemini text-embedding-004 API."""
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"text-embedding-004:batchEmbedContents?key={self.settings.gemini_api_key}"
        )
        requests_payload = [
            {
                "model": "models/text-embedding-004",
                "content": {"parts": [{"text": t}]},
                "outputDimensionality": self.dim,
            }
            for t in texts
        ]
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json={"requests": requests_payload})
            resp.raise_for_status()
            return [e["values"] for e in resp.json()["embeddings"]]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    sim = float(np.dot(va, vb) / denom)
    return 0.0 if math.isnan(sim) else sim
