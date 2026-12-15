"""Milestone 4 tests for abstention gate, citation verification, Ollama client, and FastAPI."""

import json
import math
import uuid
from collections.abc import AsyncIterator

import httpx
import pytest

from src.api.main import create_app
from src.config import Settings
from src.generation.llm import OllamaLLMClient
from src.generation.prompt import ABSTENTION_ANSWER, NON_DIAGNOSTIC_DISCLAIMER
from src.generation.service import RAGService
from src.generation.verifier import should_abstain, verify_citations
from src.ingestion.pipeline import IngestionPipeline
from src.models import QueryRequest, RetrievedChunk
from src.retrieval.retriever import HybridRetriever
from src.storage.db import Database


class _DeterministicEmbedder:
    """Fast 384-dim embedder mapping clinical topics to orthogonal unit vectors."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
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


class _ConfigurableReranker:
    """Fake reranker returning a fixed calibrated score for all passages."""

    def __init__(self, score: float) -> None:
        self.score = score

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        return [self.score for _ in passages]


class _FakeLLMClient:
    """Spy LLM client recording calls and returning deterministic answers/streams."""

    def __init__(
        self,
        answer_text: str,
        stream_tokens: list[str] | None = None,
        healthy: bool = True,
    ) -> None:
        self.answer_text = answer_text
        self.stream_tokens = stream_tokens or [answer_text]
        self.healthy = healthy
        self.call_count = 0

    async def generate(self, messages: list[dict[str, str]], model: str | None = None) -> str:
        self.call_count += 1
        return self.answer_text

    async def stream_generate(
        self, messages: list[dict[str, str]], model: str | None = None
    ) -> AsyncIterator[str]:
        self.call_count += 1
        for token in self.stream_tokens:
            yield token

    async def health_check(self) -> bool:
        return self.healthy


def _sample_chunk(
    filename: str = "who_diabetes.pdf",
    page_number: int = 4,
    rerank_score: float | None = 0.85,
) -> RetrievedChunk:
    return RetrievedChunk(
        parent_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename=filename,
        page_number=page_number,
        section_title="Metformin Contraindications",
        content=(
            "Metformin is contraindicated when estimated glomerular filtration rate "
            "is below 30 mL/min/1.73 m2."
        ),
        matched_child_content="Metformin is contraindicated when eGFR is below 30 mL/min/1.73 m2.",
        rerank_score=rerank_score,
        final_score=rerank_score if rerank_score is not None else 0.0,
    )


def test_abstention_gate_blocks_low_confidence() -> None:
    """Verify should_abstain blocks empty chunks and low rerank scores, and passes >= 0.35."""
    abstain_empty, reason_empty = should_abstain([], threshold=0.35, mode="hybrid_rerank")
    assert abstain_empty is True
    assert reason_empty == "no_matching_chunks"

    low_chunk = _sample_chunk(rerank_score=0.349)
    abstain_low, reason_low = should_abstain([low_chunk], threshold=0.35, mode="hybrid_rerank")
    assert abstain_low is True
    assert reason_low is not None
    assert reason_low.startswith("low_confidence:")

    boundary_chunk = _sample_chunk(rerank_score=0.35)
    abstain_ok, reason_ok = should_abstain([boundary_chunk], threshold=0.35, mode="hybrid_rerank")
    assert abstain_ok is False
    assert reason_ok is None


def test_citation_verifier_valid_and_hallucinated() -> None:
    """Verify valid inline citations resolve while fabricated citations are flagged."""
    chunk = _sample_chunk(filename="who_diabetes.pdf", page_number=4, rerank_score=0.9)
    answer = (
        "Avoid metformin when eGFR is below 30 [who_diabetes.pdf, p. 4]. "
        "Repeat reference [WHO_DIABETES.PDF, p. 4]. "
        "Do not follow fabricated advice [fake_paper.pdf, p. 99]."
    )

    verified, unverified = verify_citations(answer, [chunk])
    assert len(verified) == 1
    assert verified[0].filename == "who_diabetes.pdf"
    assert verified[0].page_number == 4
    assert verified[0].parent_id == chunk.parent_id
    assert "eGFR is below 30" in verified[0].excerpt
    assert unverified == ["[fake_paper.pdf, p. 99]"]


async def test_rag_service_abstains_without_calling_llm(
    db: Database,
    cleanup_documents: list[uuid.UUID],
    tmp_path,
) -> None:
    """Verify RAGService skips LLM invocation completely when rerank score < threshold."""
    embedder = _DeterministicEmbedder()
    pipeline = IngestionPipeline(db=db, embedder=embedder)
    tenant_id = f"tenant-abstain-{uuid.uuid4().hex}"

    doc_path = tmp_path / "renal_notes.md"
    doc_path.write_text(
        "# Metformin Safety\n\nMetformin is contraindicated in severe renal failure.",
        encoding="utf-8",
    )
    ingest_res = await pipeline.ingest_file(doc_path, tenant_id=tenant_id)
    cleanup_documents.append(ingest_res.document_id)

    retriever = HybridRetriever(
        db=db,
        embedder=embedder,
        reranker=_ConfigurableReranker(score=0.12),
    )
    spy_llm = _FakeLLMClient(answer_text="Should never be called.")
    service = RAGService(
        retriever=retriever,
        llm_client=spy_llm,
        settings=Settings(abstention_threshold=0.35),
    )

    result = await service.answer(
        QueryRequest(query="metformin renal failure", tenant_id=tenant_id)
    )
    assert result.abstained is True
    assert result.answer == ABSTENTION_ANSWER
    assert result.disclaimer == NON_DIAGNOSTIC_DISCLAIMER
    assert result.citations == []
    assert spy_llm.call_count == 0


async def test_api_health_and_document_lifecycle(db: Database) -> None:
    """Verify GET /health, POST /ingest, GET /documents, and DELETE /documents/{id}."""
    tenant_id = f"tenant-lifecycle-{uuid.uuid4().hex}"
    app = create_app(
        db=db,
        embedder=_DeterministicEmbedder(),
        reranker=_ConfigurableReranker(score=0.9),
        llm_client=_FakeLLMClient("ok"),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["postgres"] is True
        assert health_data["redis"] is True
        assert health_data["ollama"] is True

        md_bytes = (
            b"# Metformin Guideline\n\n"
            b"Metformin is contraindicated when eGFR falls below 30 mL/min/1.73m2."
        )
        ingest_resp = await client.post(
            "/ingest",
            files={"file": ("who_renal.md", md_bytes, "text/markdown")},
            data={"tenant_id": tenant_id, "doc_type": "guideline"},
        )
        assert ingest_resp.status_code == 200
        ingest_data = ingest_resp.json()
        doc_id = ingest_data["document_id"]
        assert ingest_data["status"] == "indexed"
        assert ingest_data["filename"] == "who_renal.md"

        try:
            list_resp = await client.get("/documents", params={"tenant_id": tenant_id})
            assert list_resp.status_code == 200
            docs = list_resp.json()
            assert len(docs) == 1
            assert docs[0]["id"] == doc_id
            assert docs[0]["filename"] == "who_renal.md"
            assert docs[0]["parent_count"] >= 1
            assert docs[0]["child_count"] >= 1

            del_resp = await client.delete(
                f"/documents/{doc_id}", params={"tenant_id": tenant_id}
            )
            assert del_resp.status_code == 200

            missing_resp = await client.delete(
                f"/documents/{doc_id}", params={"tenant_id": tenant_id}
            )
            assert missing_resp.status_code == 404
        finally:
            async with db.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
                await conn.commit()


async def test_api_health_degraded_when_any_dependency_unhealthy(
    db: Database,
    redis_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GET /health returns status='degraded' if postgres, redis, or ollama is False."""
    unhealthy_ollama_app = create_app(
        db=db,
        embedder=_DeterministicEmbedder(),
        reranker=_ConfigurableReranker(score=0.9),
        llm_client=_FakeLLMClient("ok", healthy=False),
        redis_client=redis_client,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=unhealthy_ollama_app),
        base_url="http://test",
    ) as client:
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {
            "status": "degraded",
            "postgres": True,
            "redis": True,
            "ollama": False,
        }

    # Simulate Redis failure while Postgres and Ollama are healthy.
    healthy_app = create_app(
        db=db,
        embedder=_DeterministicEmbedder(),
        reranker=_ConfigurableReranker(score=0.9),
        llm_client=_FakeLLMClient("ok", healthy=True),
        redis_client=redis_client,
    )

    async def _redis_fail() -> bool:
        raise RuntimeError("redis unreachable")

    monkeypatch.setattr(redis_client, "ping", _redis_fail)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=healthy_app),
        base_url="http://test",
    ) as client:
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {
            "status": "degraded",
            "postgres": True,
            "redis": False,
            "ollama": True,
        }
    monkeypatch.undo()

    # Simulate Postgres failure while Redis and Ollama are healthy.
    async def _pg_fail() -> bool:
        return False

    monkeypatch.setattr(db, "health_check", _pg_fail)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=healthy_app),
        base_url="http://test",
    ) as client:
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {
            "status": "degraded",
            "postgres": False,
            "redis": True,
            "ollama": True,
        }


async def test_api_health_degraded_when_db_connect_fails(
    redis_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GET /health returns HTTP 200 degraded when initial db.connect() raises."""
    for exc in (ConnectionError("postgres unreachable"), RuntimeError("pool init failed")):
        unconnected_db = Database(dsn="postgresql://medrag:medrag_dev_password@127.0.0.1:5432/medrag")

        async def _connect_fail(err: Exception = exc) -> None:
            raise err

        monkeypatch.setattr(unconnected_db, "connect", _connect_fail)
        app = create_app(
            db=unconnected_db,
            embedder=_DeterministicEmbedder(),
            reranker=_ConfigurableReranker(score=0.9),
            llm_client=_FakeLLMClient("ok", healthy=True),
            redis_client=redis_client,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            assert resp.json() == {
                "status": "degraded",
                "postgres": False,
                "redis": True,
                "ollama": True,
            }


async def test_lifespan_starts_and_exposes_degraded_health_when_db_down(
    redis_client,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify lifespan boots degraded on ConnectionError, returns 503 on DB routes, and recovers."""
    unconnected_db = Database(dsn=settings.database_url)

    async def _connect_fail() -> None:
        raise ConnectionError("postgres down at startup")

    monkeypatch.setattr(unconnected_db, "connect", _connect_fail)
    app = create_app(
        db=unconnected_db,
        embedder=_DeterministicEmbedder(),
        reranker=_ConfigurableReranker(score=0.9),
        llm_client=_FakeLLMClient("ok", healthy=True),
        redis_client=redis_client,
    )

    with caplog.at_level("WARNING", logger="medrag.api"):
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                degraded_resp = await client.get("/health")
                assert degraded_resp.status_code == 200
                assert degraded_resp.json() == {
                    "status": "degraded",
                    "postgres": False,
                    "redis": True,
                    "ollama": True,
                }

                docs_down_resp = await client.get("/documents")
                assert docs_down_resp.status_code == 503

                # Once Postgres recovers, lazy ensure_ready() reconnects automatically.
                monkeypatch.undo()
                docs_ok_resp = await client.get("/documents")
                assert docs_ok_resp.status_code == 200
                recovered_health = await client.get("/health")
                assert recovered_health.status_code == 200
                assert recovered_health.json() == {
                    "status": "ok",
                    "postgres": True,
                    "redis": True,
                    "ollama": True,
                }

    assert any("degraded" in rec.message.lower() for rec in caplog.records)


async def test_api_query_returns_verified_citations(
    db: Database,
    cleanup_documents: list[uuid.UUID],
) -> None:
    """Verify POST /ingest + POST /query returns verified citations and disclaimer."""
    tenant_id = f"tenant-query-{uuid.uuid4().hex}"
    fake_llm = _FakeLLMClient(
        answer_text="Metformin is contraindicated when eGFR < 30 [who_diabetes.md, p. 1]."
    )
    app = create_app(
        db=db,
        embedder=_DeterministicEmbedder(),
        reranker=_ConfigurableReranker(score=0.92),
        llm_client=fake_llm,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ingest_resp = await client.post(
            "/ingest",
            files={
                "file": (
                    "who_diabetes.md",
                    b"# Renal Threshold\n\nMetformin is contraindicated when eGFR < 30.",
                    "text/markdown",
                )
            },
            data={"tenant_id": tenant_id},
        )
        assert ingest_resp.status_code == 200
        cleanup_documents.append(uuid.UUID(ingest_resp.json()["document_id"]))

        query_resp = await client.post(
            "/query",
            json={
                "query": "When is metformin contraindicated in renal disease?",
                "tenant_id": tenant_id,
                "top_k": 5,
                "mode": "hybrid_rerank",
            },
        )
        assert query_resp.status_code == 200
        payload = query_resp.json()
        assert payload["abstained"] is False
        assert payload["disclaimer"] == NON_DIAGNOSTIC_DISCLAIMER
        assert len(payload["citations"]) == 1
        assert payload["citations"][0]["filename"] == "who_diabetes.md"
        assert payload["citations"][0]["page_number"] == 1
        assert payload["unverified_citations"] == []


async def test_api_query_stream_sse_events(
    db: Database,
    cleanup_documents: list[uuid.UUID],
) -> None:
    """Verify POST /query/stream emits metadata, token, and done SSE events."""
    tenant_id = f"tenant-stream-{uuid.uuid4().hex}"
    fake_llm = _FakeLLMClient(
        answer_text="Avoid metformin below eGFR 30 [renal_guide.md, p. 1].",
        stream_tokens=["Avoid metformin ", "below eGFR 30 ", "[renal_guide.md, p. 1]."],
    )
    app = create_app(
        db=db,
        embedder=_DeterministicEmbedder(),
        reranker=_ConfigurableReranker(score=0.88),
        llm_client=fake_llm,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ingest_resp = await client.post(
            "/ingest",
            files={
                "file": (
                    "renal_guide.md",
                    b"# Renal Safety\n\nAvoid metformin below eGFR 30.",
                    "text/markdown",
                )
            },
            data={"tenant_id": tenant_id},
        )
        assert ingest_resp.status_code == 200
        cleanup_documents.append(uuid.UUID(ingest_resp.json()["document_id"]))

        stream_resp = await client.post(
            "/query/stream",
            json={
                "query": "metformin eGFR 30",
                "tenant_id": tenant_id,
                "mode": "hybrid_rerank",
            },
        )
        assert stream_resp.status_code == 200
        assert stream_resp.headers["content-type"].startswith("text/event-stream")

        events: list[tuple[str, dict]] = []
        for raw_block in stream_resp.text.strip().split("\n\n"):
            event_name = ""
            data_json = "{}"
            for line in raw_block.splitlines():
                if line.startswith("event: "):
                    event_name = line.removeprefix("event: ").strip()
                elif line.startswith("data: "):
                    data_json = line.removeprefix("data: ").strip()
            if event_name:
                events.append((event_name, json.loads(data_json)))

        event_names = [name for name, _ in events]
        assert event_names[0] == "metadata"
        assert "token" in event_names
        assert event_names[-1] == "done"

        done_data = events[-1][1]
        assert done_data["abstained"] is False
        assert done_data["disclaimer"] == NON_DIAGNOSTIC_DISCLAIMER
        assert len(done_data["citations"]) == 1
        assert done_data["citations"][0]["filename"] == "renal_guide.md"
        assert done_data["ttft_ms"] >= 0.0
        assert done_data["generation_ms"] >= 0.0


async def test_ollama_live_smoke() -> None:
    """Conditionally verify live Ollama generation when running locally."""
    client = OllamaLLMClient()
    if not await client.health_check():
        pytest.skip("Ollama not running locally")

    reply = await client.generate(
        [{"role": "user", "content": "Reply with the word OK only."}]
    )
    assert isinstance(reply, str)
    assert len(reply.strip()) > 0
