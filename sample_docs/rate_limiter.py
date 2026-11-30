"""Token-bucket rate limiter and semantic cache key helper."""

from dataclasses import dataclass
import time


@dataclass
class TokenBucket:
    """Async-safe token bucket for protecting LLM and embedding endpoints."""

    capacity: int
    refill_rate_per_sec: float
    tokens: float = 0.0
    last_refill: float = 0.0

    def __post_init__(self) -> None:
        self.tokens = float(self.capacity)
        self.last_refill = time.monotonic()

    def allow_request(self, cost: int = 1) -> bool:
        """Consume `cost` tokens if available, returning True if request is permitted."""
        now = time.monotonic()
        elapsed = max(0.0, now - self.last_refill)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate_per_sec)
        self.last_refill = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False


def compute_cache_savings(hits: int, misses: int, avg_tokens_per_query: int = 450) -> dict[str, float]:
    """Calculate cache hit ratio and estimated LLM token cost savings."""
    total = hits + misses
    hit_rate = (hits / total) if total > 0 else 0.0
    tokens_saved = hits * avg_tokens_per_query
    return {
        "hit_rate_pct": round(hit_rate * 100, 2),
        "tokens_saved": float(tokens_saved),
        "estimated_usd_saved": round((tokens_saved / 1000.0) * 0.002, 4),
    }
