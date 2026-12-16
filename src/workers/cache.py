"""Tenant- and mode-isolated Redis semantic query cache."""

import json
import logging
import math
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

from src.models import GenerationResult

_logger = logging.getLogger("medrag.cache")


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two embeddings, guarding zero norms."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for a, b in zip(vec_a, vec_b, strict=True):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        norm_a_sq += fa * fa
        norm_b_sq += fb * fb
    if norm_a_sq <= 0.0 or norm_b_sq <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a_sq) * math.sqrt(norm_b_sq))


class SemanticCache:
    """Redis-backed semantic query cache scoped by (tenant_id, mode, doc_type, top_k)."""

    def __init__(
        self,
        redis_client: Redis,
        similarity_threshold: float = 0.95,
        ttl_seconds: int = 3600,
        max_entries: int = 200,
    ) -> None:
        self._redis = redis_client
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries

    @staticmethod
    def _key(
        tenant_id: str,
        mode: str,
        doc_type: str | None = None,
        top_k: int = 5,
    ) -> str:
        scoped_doc_type = "none" if doc_type is None else f"type:{doc_type}"
        return f"medrag:semcache:{tenant_id}:{mode}:{scoped_doc_type}:{top_k}"

    async def lookup(
        self,
        tenant_id: str,
        mode: str,
        query_embedding: list[float],
        doc_type: str | None = None,
        top_k: int = 5,
    ) -> GenerationResult | None:
        """Return the highest-similarity cached GenerationResult if >= similarity_threshold."""
        if not query_embedding:
            return None

        key = self._key(tenant_id, mode, doc_type=doc_type, top_k=top_k)
        try:
            raw_entries = await self._redis.lrange(key, 0, -1)
        except RedisError as exc:
            _logger.warning("Semantic cache lookup failed; failing open: %s", exc)
            return None
        if not raw_entries:
            return None

        best_score = -1.0
        best_result: dict[str, Any] | None = None

        for raw in raw_entries:
            decoded = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            entry = json.loads(decoded)
            cached_embedding = entry.get("embedding")
            cached_result = entry.get("result")
            if not isinstance(cached_embedding, list) or not isinstance(cached_result, dict):
                continue

            similarity = _cosine_similarity(query_embedding, cached_embedding)
            if similarity >= self.similarity_threshold and similarity > best_score:
                best_score = similarity
                best_result = cached_result

        if best_result is None:
            return None
        return GenerationResult.model_validate(best_result)

    async def store(
        self,
        tenant_id: str,
        mode: str,
        query_embedding: list[float],
        result: GenerationResult,
        doc_type: str | None = None,
        top_k: int = 5,
    ) -> None:
        """Store an embedding + GenerationResult entry with bounded list length and TTL."""
        if not query_embedding or self.max_entries <= 0:
            return

        key = self._key(tenant_id, mode, doc_type=doc_type, top_k=top_k)
        payload = json.dumps(
            {
                "embedding": [float(x) for x in query_embedding],
                "result": result.model_dump(mode="json"),
            }
        )
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                await pipe.lpush(key, payload)
                await pipe.ltrim(key, 0, self.max_entries - 1)
                await pipe.expire(key, self.ttl_seconds)
                await pipe.execute()
        except RedisError as exc:
            _logger.warning("Semantic cache store failed; failing open: %s", exc)
            return None

    async def invalidate_tenant(self, tenant_id: str) -> int:
        """Delete all cached query lists belonging to tenant_id."""
        pattern = f"medrag:semcache:{tenant_id}:*"
        try:
            keys = [key async for key in self._redis.scan_iter(match=pattern)]
            if not keys:
                return 0
            deleted = await self._redis.delete(*keys)
            return int(deleted)
        except RedisError as exc:
            _logger.warning(
                "Semantic cache invalidation failed for tenant %s; failing open: %s",
                tenant_id,
                exc,
            )
            return 0
