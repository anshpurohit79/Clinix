"""Milestone 6 tests for semantic cache, ARQ async ingest, telemetry, and CI workflow."""

import math
import tempfile
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from redis.asyncio import Redis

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
