"""Milestone 6 tests for semantic cache, ARQ async ingest, telemetry, and CI workflow."""

import math
import tempfile
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError

from src.api.main import create_app
from src.config import Settings
from src.generation.prompt import NON_DIAGNOSTIC_DISCLAIMER
from src.generation.service import RAGService
from src.ingestion.pipeline import IngestionPipeline
from src.models import (
    GenerationMetadata,
    GenerationResult,
    QueryRequest,
    RetrievalMetadata,
)
from src.observability.telemetry import MetricsCollector
from src.retrieval.retriever import HybridRetriever
from src.storage.db import Database
from src.workers.cache import SemanticCache
from src.workers.tasks import get_job_status, ingest_document_job


class _ScaleFakeEmbedder:
    """Deterministic 384-dim unit-vector embedder keyed on clinical terms."""

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * 384
        lower = text.lower()
        if "metformin" in lower or "renal" in lower or "egfr" in lower:
            vec[0] += 1.0
        if "amoxicillin" in lower or "penicillin" in lower:
            vec[1] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[2] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class _ScaleFakeReranker:
    """Deterministic high-confidence reranker for cache and telemetry integration tests."""

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        return [0.92 for _ in passages]


class _SpyLLMClient:
    """Spy LLM client tracking total generation invocations."""

    def __init__(self, answer_text: str) -> None:
        self.answer_text = answer_text
        self.call_count = 0

    async def generate(self, messages: list[dict[str, str]], model: str | None = None) -> str:
        self.call_count += 1
        return self.answer_text

    async def stream_generate(
        self, messages: list[dict[str, str]], model: str | None = None
    ) -> AsyncIterator[str]:
        self.call_count += 1
        yield self.answer_text

    async def health_check(self) -> bool:
        return True


@pytest.fixture
async def cleanup_redis_keys(redis_client: Redis) -> AsyncIterator[list[str]]:
    """Track Redis patterns/keys created by a test and remove them afterward."""
    patterns: list[str] = []
    yield patterns
    for pattern in patterns:
        keys = [key async for key in redis_client.scan_iter(match=pattern)]
        if keys:
            await redis_client.delete(*keys)


def _sample_generation_result(query: str, answer: str) -> GenerationResult:
    return GenerationResult(
        query=query,
        answer=answer,
        abstained=False,
        citations=[],
        unverified_citations=[],
        disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
        metadata=GenerationMetadata(
            retrieval=RetrievalMetadata(
                mode="hybrid_rerank",
                embed_ms=1.0,
                dense_ms=2.0,
                lexical_ms=1.0,
                rerank_ms=3.0,
                total_ms=7.0,
                candidate_count=1,
            ),
            ttft_ms=5.0,
            generation_ms=10.0,
            model="qwen2.5:3b",
        ),
    )


async def test_semantic_cache_hit_miss_and_tenant_isolation(
    redis_client: Redis,
    cleanup_redis_keys: list[str],
) -> None:
    """Verify cosine >= 0.95 hits, dissimilar vectors miss, and tenants stay isolated."""
    tenant_a = f"cache-a-{uuid.uuid4().hex}"
    tenant_b = f"cache-b-{uuid.uuid4().hex}"
    cleanup_redis_keys.extend([f"medrag:semcache:{tenant_a}:*", f"medrag:semcache:{tenant_b}:*"])

    cache = SemanticCache(redis_client=redis_client, similarity_threshold=0.95)
    base_vec = [0.0] * 384
    base_vec[0] = 1.0

    # Cosine similarity ~0.995 (>= 0.95)
    near_vec = [0.0] * 384
    near_vec[0] = 0.995
    near_vec[1] = math.sqrt(1.0 - 0.995 * 0.995)

    # Orthogonal vector -> similarity 0.0 (< 0.95)
    far_vec = [0.0] * 384
    far_vec[1] = 1.0

    sample = _sample_generation_result(
        query="Metformin eGFR cutoff?",
        answer="Contraindicated below eGFR 30 [who_type2_diabetes.md, p. 1].",
    )
    await cache.store(tenant_a, "hybrid_rerank", base_vec, sample)

    hit = await cache.lookup(tenant_a, "hybrid_rerank", near_vec)
    assert hit is not None
    assert hit.answer == sample.answer

    miss = await cache.lookup(tenant_a, "hybrid_rerank", far_vec)
    assert miss is None

    other_tenant_hit = await cache.lookup(tenant_b, "hybrid_rerank", base_vec)
    assert other_tenant_hit is None


async def test_semantic_cache_invalidation_on_ingest_and_delete(
    db: Database,
    redis_client: Redis,
    cleanup_documents: list[uuid.UUID],
    cleanup_redis_keys: list[str],
) -> None:
    """Verify POST /ingest and DELETE /documents/{id} invalidate tenant semantic cache."""
    tenant_id = f"cache-inv-{uuid.uuid4().hex}"
    cleanup_redis_keys.append(f"medrag:semcache:{tenant_id}:*")

    cache = SemanticCache(redis_client=redis_client, similarity_threshold=0.95)
    embedder = _ScaleFakeEmbedder()
    app = create_app(
        db=db,
        embedder=embedder,
        reranker=_ScaleFakeReranker(),
        llm_client=_SpyLLMClient("Answer [doc.md, p. 1]."),
        cache=cache,
        redis_client=redis_client,
    )

    q_vec = embedder.embed_query("metformin renal dosing")
    cached_sample = _sample_generation_result("metformin renal dosing", "Cached answer")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Pre-populate cache, then POST /ingest -> cache must be invalidated.
        await cache.store(tenant_id, "hybrid_rerank", q_vec, cached_sample)
        assert await cache.lookup(tenant_id, "hybrid_rerank", q_vec) is not None

        ingest_resp = await client.post(
            "/ingest",
            files={
                "file": (
                    "renal_cache.md",
                    b"# Renal Safety\n\nMetformin is contraindicated when eGFR < 30.",
                    "text/markdown",
                )
            },
            data={"tenant_id": tenant_id},
        )
        assert ingest_resp.status_code == 200
        doc_id = uuid.UUID(ingest_resp.json()["document_id"])
        cleanup_documents.append(doc_id)
        assert await cache.lookup(tenant_id, "hybrid_rerank", q_vec) is None

        # 2. Re-populate cache, then DELETE /documents/{id} -> cache must be invalidated.
        await cache.store(tenant_id, "hybrid_rerank", q_vec, cached_sample)
        assert await cache.lookup(tenant_id, "hybrid_rerank", q_vec) is not None

        del_resp = await client.delete(f"/documents/{doc_id}", params={"tenant_id": tenant_id})
        assert del_resp.status_code == 200
        assert await cache.lookup(tenant_id, "hybrid_rerank", q_vec) is None


async def test_rag_service_serves_from_cache_without_calling_llm(
    db: Database,
    redis_client: Redis,
    cleanup_documents: list[uuid.UUID],
    cleanup_redis_keys: list[str],
    tmp_path: Path,
) -> None:
    """Verify second identical query serves from semantic cache with 1 LLM call total."""
    tenant_id = f"rag-cache-{uuid.uuid4().hex}"
    cleanup_redis_keys.append(f"medrag:semcache:{tenant_id}:*")

    embedder = _ScaleFakeEmbedder()
    pipeline = IngestionPipeline(db=db, embedder=embedder)
    doc_path = tmp_path / "diabetes_cache.md"
    doc_path.write_text(
        "# Metformin Contraindication\n\nMetformin is contraindicated when eGFR < 30.",
        encoding="utf-8",
    )
    ingest_res = await pipeline.ingest_file(doc_path, tenant_id=tenant_id)
    cleanup_documents.append(ingest_res.document_id)

    cache = SemanticCache(redis_client=redis_client, similarity_threshold=0.95)
    metrics = MetricsCollector()
    spy_llm = _SpyLLMClient("Metformin is contraindicated below eGFR 30 [diabetes_cache.md, p. 1].")
    retriever = HybridRetriever(db=db, embedder=embedder, reranker=_ScaleFakeReranker())
    service = RAGService(
        retriever=retriever,
        llm_client=spy_llm,
        settings=Settings(abstention_threshold=0.35),
        cache=cache,
        metrics=metrics,
    )

    req = QueryRequest(
        query="When is metformin contraindicated in renal failure?",
        tenant_id=tenant_id,
    )
    first = await service.answer(req)
    second = await service.answer(req)

    assert first.answer == second.answer
    assert spy_llm.call_count == 1
    snap = metrics.snapshot()
    assert snap.total_queries == 2
    assert snap.cache_hits == 1
    assert snap.cache_misses == 1
    assert snap.cache_hit_rate == pytest.approx(0.5)


async def test_semantic_cache_isolates_doc_type_and_top_k(
    redis_client: Redis,
    cleanup_redis_keys: list[str],
) -> None:
    """Verify queries with different doc_type or top_k never return each other's cache."""
    tenant_id = f"cache-scope-{uuid.uuid4().hex}"
    cleanup_redis_keys.append(f"medrag:semcache:{tenant_id}:*")

    cache = SemanticCache(redis_client=redis_client, similarity_threshold=0.95)
    vec = [0.0] * 384
    vec[0] = 1.0

    all_k5 = _sample_generation_result("metformin", "Answer all top_k=5")
    guideline_k5 = _sample_generation_result("metformin", "Answer guideline top_k=5")
    guideline_k3 = _sample_generation_result("metformin", "Answer guideline top_k=3")

    await cache.store(tenant_id, "hybrid_rerank", vec, all_k5, doc_type=None, top_k=5)
    await cache.store(
        tenant_id, "hybrid_rerank", vec, guideline_k5, doc_type="guideline", top_k=5
    )
    await cache.store(
        tenant_id, "hybrid_rerank", vec, guideline_k3, doc_type="guideline", top_k=3
    )

    hit_all = await cache.lookup(tenant_id, "hybrid_rerank", vec, doc_type=None, top_k=5)
    hit_g5 = await cache.lookup(tenant_id, "hybrid_rerank", vec, doc_type="guideline", top_k=5)
    hit_g3 = await cache.lookup(tenant_id, "hybrid_rerank", vec, doc_type="guideline", top_k=3)
    miss_protocol = await cache.lookup(
        tenant_id, "hybrid_rerank", vec, doc_type="protocol", top_k=5
    )
    miss_k2 = await cache.lookup(tenant_id, "hybrid_rerank", vec, doc_type=None, top_k=2)

    assert hit_all is not None and hit_all.answer == "Answer all top_k=5"
    assert hit_g5 is not None and hit_g5.answer == "Answer guideline top_k=5"
    assert hit_g3 is not None and hit_g3.answer == "Answer guideline top_k=3"
    assert miss_protocol is None
    assert miss_k2 is None

    deleted = await cache.invalidate_tenant(tenant_id)
    assert deleted == 3


async def test_semantic_cache_distinguishes_none_from_literal_doc_type_sentinels(
    redis_client: Redis,
    cleanup_redis_keys: list[str],
) -> None:
    """Verify doc_type=None and literal doc_type='all'/'none' use separate cache namespaces."""
    tenant_id = f"cache-sentinel-{uuid.uuid4().hex}"
    cleanup_redis_keys.append(f"medrag:semcache:{tenant_id}:*")

    cache = SemanticCache(redis_client=redis_client, similarity_threshold=0.95)
    vec = [0.0] * 384
    vec[0] = 1.0

    none_res = _sample_generation_result("metformin", "Unfiltered answer (doc_type=None)")
    all_res = _sample_generation_result("metformin", "Literal doc_type='all'")
    literal_none_res = _sample_generation_result("metformin", "Literal doc_type='none'")

    await cache.store(tenant_id, "hybrid_rerank", vec, none_res, doc_type=None, top_k=5)
    await cache.store(tenant_id, "hybrid_rerank", vec, all_res, doc_type="all", top_k=5)
    await cache.store(
        tenant_id, "hybrid_rerank", vec, literal_none_res, doc_type="none", top_k=5
    )

    assert cache._key(tenant_id, "hybrid_rerank", doc_type=None, top_k=5) != cache._key(
        tenant_id, "hybrid_rerank", doc_type="all", top_k=5
    )
    assert cache._key(tenant_id, "hybrid_rerank", doc_type=None, top_k=5) != cache._key(
        tenant_id, "hybrid_rerank", doc_type="none", top_k=5
    )

    hit_none = await cache.lookup(tenant_id, "hybrid_rerank", vec, doc_type=None, top_k=5)
    hit_all = await cache.lookup(tenant_id, "hybrid_rerank", vec, doc_type="all", top_k=5)
    hit_lit_none = await cache.lookup(
        tenant_id, "hybrid_rerank", vec, doc_type="none", top_k=5
    )

    assert hit_none is not None and hit_none.answer == "Unfiltered answer (doc_type=None)"
    assert hit_all is not None and hit_all.answer == "Literal doc_type='all'"
    assert hit_lit_none is not None and hit_lit_none.answer == "Literal doc_type='none'"

    deleted = await cache.invalidate_tenant(tenant_id)
    assert deleted == 3


async def test_rag_service_cache_does_not_collide_across_doc_type_or_top_k(
    db: Database,
    redis_client: Redis,
    cleanup_documents: list[uuid.UUID],
    cleanup_redis_keys: list[str],
    tmp_path: Path,
) -> None:
    """Verify RAGService misses cache when doc_type or top_k differs for identical query text."""
    tenant_id = f"rag-scope-{uuid.uuid4().hex}"
    cleanup_redis_keys.append(f"medrag:semcache:{tenant_id}:*")

    embedder = _ScaleFakeEmbedder()
    pipeline = IngestionPipeline(db=db, embedder=embedder)

    guideline_path = tmp_path / "guideline_metformin.md"
    guideline_path.write_text(
        "# Guideline\n\nMetformin is contraindicated when eGFR < 30.",
        encoding="utf-8",
    )
    protocol_path = tmp_path / "protocol_metformin.md"
    protocol_path.write_text(
        "# Protocol\n\nMetformin requires renal dosing review when eGFR < 45.",
        encoding="utf-8",
    )

    res_g = await pipeline.ingest_file(guideline_path, tenant_id=tenant_id, doc_type="guideline")
    res_p = await pipeline.ingest_file(protocol_path, tenant_id=tenant_id, doc_type="protocol")
    cleanup_documents.extend([res_g.document_id, res_p.document_id])

    cache = SemanticCache(redis_client=redis_client, similarity_threshold=0.95)
    metrics = MetricsCollector()
    spy_llm = _SpyLLMClient("Metformin renal guidance.")
    retriever = HybridRetriever(db=db, embedder=embedder, reranker=_ScaleFakeReranker())
    service = RAGService(
        retriever=retriever,
        llm_client=spy_llm,
        settings=Settings(abstention_threshold=0.35),
        cache=cache,
        metrics=metrics,
    )

    req_guideline_k5 = QueryRequest(
        query="metformin renal dosing",
        tenant_id=tenant_id,
        doc_type="guideline",
        top_k=5,
    )
    req_protocol_k5 = QueryRequest(
        query="metformin renal dosing",
        tenant_id=tenant_id,
        doc_type="protocol",
        top_k=5,
    )
    req_guideline_k1 = QueryRequest(
        query="metformin renal dosing",
        tenant_id=tenant_id,
        doc_type="guideline",
        top_k=1,
    )

    await service.answer(req_guideline_k5)
    await service.answer(req_protocol_k5)
    await service.answer(req_guideline_k1)
    assert spy_llm.call_count == 3

    # Repeat exact (doc_type, top_k) requests -> all 3 should hit cache (no new LLM calls).
    await service.answer(req_guideline_k5)
    await service.answer(req_protocol_k5)
    await service.answer(req_guideline_k1)
    assert spy_llm.call_count == 3

    snap = metrics.snapshot()
    assert snap.total_queries == 6
    assert snap.cache_misses == 3
    assert snap.cache_hits == 3


async def test_async_ingest_endpoint_and_job_status(
    db: Database,
    redis_client: Redis,
    cleanup_documents: list[uuid.UUID],
    cleanup_redis_keys: list[str],
) -> None:
    """Verify POST /ingest/async queues job, worker completes it, and GET /jobs/{id} reflects it."""
    tenant_id = f"async-ingest-{uuid.uuid4().hex}"
    cleanup_redis_keys.extend([f"medrag:semcache:{tenant_id}:*", "medrag:job:*"])

    enqueued_calls: list[tuple[str, str, str, str]] = []

    async def _capture_enqueue(
        job_id: str,
        file_path: str,
        job_tenant: str,
        doc_type: str,
    ) -> None:
        enqueued_calls.append((job_id, file_path, job_tenant, doc_type))

    embedder = _ScaleFakeEmbedder()
    cache = SemanticCache(redis_client=redis_client)
    app = create_app(
        db=db,
        embedder=embedder,
        reranker=_ScaleFakeReranker(),
        llm_client=_SpyLLMClient("ok"),
        cache=cache,
        redis_client=redis_client,
        enqueue_job=_capture_enqueue,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async_resp = await client.post(
            "/ingest/async",
            files={
                "file": (
                    "async_guideline.md",
                    b"# Asynchronous Guideline\n\nMetformin dosing requires eGFR check.",
                    "text/markdown",
                )
            },
            data={"tenant_id": tenant_id, "doc_type": "guideline"},
        )
        assert async_resp.status_code == 202
        queued_payload = async_resp.json()
        job_id = queued_payload["job_id"]
        assert queued_payload["status"] == "queued"
        assert queued_payload["filename"] == "async_guideline.md"
        assert queued_payload["tenant_id"] == tenant_id

        cleanup_redis_keys.append(f"medrag:job:{job_id}")
        assert len(enqueued_calls) == 1
        _, staged_path, _, doc_type = enqueued_calls[0]

        ctx = {
            "redis": redis_client,
            "pipeline": IngestionPipeline(db=db, embedder=embedder),
            "cache": cache,
        }
        job_result = await ingest_document_job(
            ctx,
            job_id=job_id,
            file_path=staged_path,
            tenant_id=tenant_id,
            doc_type=doc_type,
        )
        cleanup_documents.append(uuid.UUID(job_result["document_id"]))

        status_resp = await client.get(f"/jobs/{job_id}")
        assert status_resp.status_code == 200
        status_data = status_resp.json()
        assert status_data["status"] == "completed"
        assert status_data["result"]["filename"] == "async_guideline.md"
        assert status_data["result"]["status"] == "indexed"
        assert not Path(staged_path).exists()

        # Verify staging parent cleanup left no lingering file under temp dir.
        staging_root = Path(tempfile.gettempdir()) / "medrag_async_ingest" / job_id
        assert not staging_root.exists()

        missing_status = await get_job_status(redis_client, f"missing-{uuid.uuid4().hex}")
        assert missing_status.status == "not_found"


async def test_metrics_endpoint_and_ci_workflow_valid(
    db: Database,
    redis_client: Redis,
) -> None:
    """Verify GET /metrics response schema and .github/workflows/ci.yml required contents."""
    metrics = MetricsCollector()
    metrics.record_query(
        cache_hit=False,
        abstained=False,
        embed_ms=12.0,
        dense_ms=4.0,
        lexical_ms=3.0,
        rerank_ms=25.0,
        ttft_ms=15.0,
        generation_ms=40.0,
        total_ms=84.0,
    )
    app = create_app(
        db=db,
        embedder=_ScaleFakeEmbedder(),
        reranker=_ScaleFakeReranker(),
        llm_client=_SpyLLMClient("ok"),
        metrics=metrics,
        redis_client=redis_client,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/metrics")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["total_queries"] == 1
        assert payload["cache_misses"] == 1
        assert payload["cache_hits"] == 0
        assert payload["cache_hit_rate"] == pytest.approx(0.0)
        assert payload["abstention_count"] == 0
        assert payload["latency_p50_ms"]["total_ms"] == pytest.approx(84.0)
        assert payload["latency_p95_ms"]["rerank_ms"] == pytest.approx(25.0)

    ci_path = Path(".github/workflows/ci.yml")
    assert ci_path.is_file()
    ci_text = ci_path.read_text(encoding="utf-8")
    assert "pgvector/pgvector:pg16" in ci_text
    assert "redis:7-alpine" in ci_text
    assert "ruff" in ci_text
    assert "pytest" in ci_text


class _FailingRedisPipeline:
    """Async context manager simulating Redis failure inside a pipeline."""

    async def __aenter__(self) -> "_FailingRedisPipeline":
        raise RedisConnectionError("redis pipeline unavailable")

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class _FailingRedis:
    """Minimal Redis stub raising ConnectionError on every Redis operation."""

    async def ping(self) -> bool:
        raise RedisConnectionError("redis ping unavailable")

    async def lrange(self, key: str, start: int, end: int) -> list[bytes]:
        raise RedisConnectionError("redis lrange unavailable")

    def pipeline(self, transaction: bool = True) -> _FailingRedisPipeline:
        return _FailingRedisPipeline()

    async def scan_iter(self, match: str = "*") -> AsyncIterator[bytes]:
        if False:
            yield b""
        raise RedisConnectionError("redis scan_iter unavailable")

    async def delete(self, *keys: str) -> int:
        raise RedisConnectionError("redis delete unavailable")

    async def get(self, key: str) -> bytes | None:
        raise RedisConnectionError("redis get unavailable")

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        raise RedisConnectionError("redis set unavailable")


async def test_redis_outage_fails_open_on_query_and_returns_503_on_jobs(
    db: Database,
    cleanup_documents: list[uuid.UUID],
) -> None:
    """Verify Redis outages fail open on /query, /ingest, DELETE while /jobs returns 503."""
    tenant_id = f"redis-outage-{uuid.uuid4().hex}"
    failing_redis = _FailingRedis()
    cache = SemanticCache(redis_client=failing_redis)  # type: ignore[arg-type]

    # Direct cache fail-open unit assertions.
    assert await cache.lookup(tenant_id, "hybrid_rerank", [1.0] * 384) is None
    await cache.store(
        tenant_id,
        "hybrid_rerank",
        [1.0] * 384,
        _sample_generation_result("metformin", "ok"),
    )
    assert await cache.invalidate_tenant(tenant_id) == 0

    app = create_app(
        db=db,
        embedder=_ScaleFakeEmbedder(),
        reranker=_ScaleFakeReranker(),
        llm_client=_SpyLLMClient("Metformin is contraindicated below eGFR 30 [outage.md, p. 1]."),
        cache=cache,
        redis_client=failing_redis,  # type: ignore[arg-type]
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ingest_resp = await client.post(
            "/ingest",
            files={
                "file": (
                    "outage.md",
                    b"# Renal Safety\n\nMetformin is contraindicated below eGFR 30.",
                    "text/markdown",
                )
            },
            data={"tenant_id": tenant_id},
        )
        assert ingest_resp.status_code == 200
        doc_id = uuid.UUID(ingest_resp.json()["document_id"])
        cleanup_documents.append(doc_id)

        query_resp = await client.post(
            "/query",
            json={"query": "When is metformin contraindicated?", "tenant_id": tenant_id},
        )
        assert query_resp.status_code == 200
        assert "eGFR 30" in query_resp.json()["answer"]

        job_resp = await client.get("/jobs/test-job")
        assert job_resp.status_code == 503
        assert "Redis" in job_resp.json()["detail"]

        async_resp = await client.post(
            "/ingest/async",
            files={"file": ("queued.md", b"# Test\n\nMetformin note.", "text/markdown")},
            data={"tenant_id": tenant_id},
        )
        assert async_resp.status_code == 503
        assert "Redis" in async_resp.json()["detail"]

        del_resp = await client.delete(f"/documents/{doc_id}", params={"tenant_id": tenant_id})
        assert del_resp.status_code == 200
