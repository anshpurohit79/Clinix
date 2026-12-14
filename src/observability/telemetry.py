"""In-memory bounded latency ring buffer and structured JSON query logging."""

import json
import logging
import math
from collections import deque

from src.models import MetricsResponse

_logger = logging.getLogger("medrag.telemetry")

_LATENCY_STAGES: tuple[str, ...] = (
    "embed_ms",
    "dense_ms",
    "lexical_ms",
    "rerank_ms",
    "ttft_ms",
    "generation_ms",
    "total_ms",
)


def _percentile(values: list[float], p: float) -> float:
    """Compute linear-interpolated percentile for a list of floats."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (p / 100.0) * (len(ordered) - 1)
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return ordered[lower]
    weight = pos - lower
    return ordered[lower] + weight * (ordered[upper] - ordered[lower])


class MetricsCollector:
    """Collects query counters, cache statistics, and p50/p95 stage latencies."""

    def __init__(self, max_samples: int = 1000) -> None:
        self._total_queries = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._abstention_count = 0
        self._buffers: dict[str, deque[float]] = {
            stage: deque(maxlen=max_samples) for stage in _LATENCY_STAGES
        }

    def record_query(
        self,
        *,
        cache_hit: bool,
        abstained: bool,
        embed_ms: float = 0.0,
        dense_ms: float = 0.0,
        lexical_ms: float = 0.0,
        rerank_ms: float = 0.0,
        ttft_ms: float = 0.0,
        generation_ms: float = 0.0,
        total_ms: float = 0.0,
    ) -> None:
        """Update counters, record stage durations, and emit one JSON telemetry log line."""
        self._total_queries += 1
        if cache_hit:
            self._cache_hits += 1
        else:
            self._cache_misses += 1
        if abstained:
            self._abstention_count += 1

        timings = {
            "embed_ms": float(embed_ms),
            "dense_ms": float(dense_ms),
            "lexical_ms": float(lexical_ms),
            "rerank_ms": float(rerank_ms),
            "ttft_ms": float(ttft_ms),
            "generation_ms": float(generation_ms),
            "total_ms": float(total_ms),
        }
        for stage, value in timings.items():
            self._buffers[stage].append(value)

        log_record = {
            "event": "rag_query",
            "cache_hit": cache_hit,
            "abstained": abstained,
            **{k: round(v, 3) for k, v in timings.items()},
        }
        _logger.info(json.dumps(log_record))

    def snapshot(self) -> MetricsResponse:
        """Return aggregated counts, cache hit rate, and p50/p95 latency summaries."""
        hit_rate = (
            self._cache_hits / self._total_queries
            if self._total_queries > 0
            else 0.0
        )
        p50 = {
            stage: round(_percentile(list(buf), 50.0), 3)
            for stage, buf in self._buffers.items()
        }
        p95 = {
            stage: round(_percentile(list(buf), 95.0), 3)
            for stage, buf in self._buffers.items()
        }
        return MetricsResponse(
            total_queries=self._total_queries,
            cache_hits=self._cache_hits,
            cache_misses=self._cache_misses,
            cache_hit_rate=round(hit_rate, 6),
            abstention_count=self._abstention_count,
            latency_p50_ms=p50,
            latency_p95_ms=p95,
        )
