"""FastAPI application factory, lifespan wiring, and REST/SSE endpoints."""

import json
import logging
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID, uuid4

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from redis.asyncio import Redis
from redis.exceptions import RedisError

from src.config import Settings, get_settings
from src.generation.llm import LLMClientProtocol, OllamaLLMClient
from src.generation.service import RAGService
from src.ingestion.embedder import EmbedderProtocol, LocalEmbedder
from src.ingestion.pipeline import IngestionPipeline
from src.models import (
    AsyncIngestResponse,
    DocumentSummary,
    GenerationResult,
    HealthResponse,
    IngestionResult,
    JobStatusResponse,
    MetricsResponse,
    QueryRequest,
)
from src.observability.telemetry import MetricsCollector
from src.retrieval.reranker import LocalCrossEncoderReranker, RerankerProtocol
from src.retrieval.retriever import HybridRetriever
from src.storage.db import Database
from src.workers.cache import SemanticCache
from src.workers.tasks import get_job_status, set_job_status

_SUPPORTED_INGEST_EXTENSIONS = {".pdf", ".md", ".txt"}
_logger = logging.getLogger("medrag.api")


class _AppContainer:
    """Lazy-initialized runtime dependencies shared across FastAPI routes."""

    def __init__(
        self,
        db: Database | None = None,
        embedder: EmbedderProtocol | None = None,
        reranker: RerankerProtocol | None = None,
        llm_client: LLMClientProtocol | None = None,
        settings: Settings | None = None,
        cache: SemanticCache | None = None,
        metrics: MetricsCollector | None = None,
        redis_client: Redis | None = None,
        enqueue_job: Callable[[str, str, str, str], Awaitable[Any]] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db
        self.embedder = embedder
        self.reranker = reranker
        self.llm_client = llm_client
        self.cache = cache
        self.metrics = metrics or MetricsCollector()
        self.redis_client = redis_client
        self._enqueue_job = enqueue_job
        self._arq_pool: ArqRedis | None = None
        self._pipeline: IngestionPipeline | None = None
        self._rag_service: RAGService | None = None
        self._opened_db = False
        self._owns_redis = False

    async def ensure_ready(self) -> None:
        """Initialize any missing runtime dependencies and connect DB/Redis if needed."""
        if self.db is None:
            self.db = Database(dsn=self.settings.database_url)
        if self.db._pool is None:
            try:
                await self.db.connect()
                self._opened_db = True
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail="PostgreSQL service unavailable.",
                ) from exc

        if self.redis_client is None:
            try:
                self.redis_client = Redis.from_url(self.settings.redis_url)
                self._owns_redis = True
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail="Redis service unavailable.",
                ) from exc
        if self.cache is None:
            self.cache = SemanticCache(redis_client=self.redis_client)

        if self.embedder is None:
            self.embedder = LocalEmbedder(self.settings.embedding_model)
        if self.reranker is None:
            self.reranker = LocalCrossEncoderReranker(self.settings.reranker_model)
        if self.llm_client is None:
            self.llm_client = OllamaLLMClient(
                base_url=self.settings.ollama_base_url,
                default_model=self.settings.ollama_model,
            )

        if self._pipeline is None:
            self._pipeline = IngestionPipeline(db=self.db, embedder=self.embedder)
        if self._rag_service is None:
            retriever = HybridRetriever(
                db=self.db,
                embedder=self.embedder,
                reranker=self.reranker,
            )
            self._rag_service = RAGService(
                retriever=retriever,
                llm_client=self.llm_client,
                settings=self.settings,
                cache=self.cache,
                metrics=self.metrics,
            )

    async def enqueue_ingest(
        self,
        job_id: str,
        file_path: str,
        tenant_id: str,
        doc_type: str,
    ) -> None:
        """Enqueue a background ingestion job via override or ARQ Redis pool."""
        if self._enqueue_job is not None:
            await self._enqueue_job(job_id, file_path, tenant_id, doc_type)
            return

        if self._arq_pool is None:
            self._arq_pool = await create_pool(
                RedisSettings.from_dsn(self.settings.redis_url)
            )
        await self._arq_pool.enqueue_job(
            "ingest_document_job",
            job_id,
            file_path,
            tenant_id,
            doc_type,
        )

    async def shutdown(self) -> None:
        """Close owned DB, Redis, and ARQ pool connections."""
        if self._arq_pool is not None:
            await self._arq_pool.aclose()
            self._arq_pool = None
        if self._owns_redis and self.redis_client is not None:
            await self.redis_client.aclose()
            self._owns_redis = False
        if self._opened_db and self.db is not None:
            await self.db.close()
            self._opened_db = False

    @property
    def pipeline(self) -> IngestionPipeline:
        assert self._pipeline is not None
        return self._pipeline

    @property
    def rag_service(self) -> RAGService:
        assert self._rag_service is not None
        return self._rag_service


def _get_container(request: Request) -> _AppContainer:
    return request.app.state.container


def create_app(
    db: Database | None = None,
    embedder: EmbedderProtocol | None = None,
    reranker: RerankerProtocol | None = None,
    llm_client: LLMClientProtocol | None = None,
    settings: Settings | None = None,
    cache: SemanticCache | None = None,
    metrics: MetricsCollector | None = None,
    redis_client: Redis | None = None,
    enqueue_job: Callable[[str, str, str, str], Awaitable[Any]] | None = None,
) -> FastAPI:
    """Create and configure the MedRAG FastAPI application."""
    container = _AppContainer(
        db=db,
        embedder=embedder,
        reranker=reranker,
        llm_client=llm_client,
        settings=settings,
        cache=cache,
        metrics=metrics,
        redis_client=redis_client,
        enqueue_job=enqueue_job,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        try:
            await container.ensure_ready()
            if container.redis_client is not None:
                await container.redis_client.ping()
        except Exception as exc:
            _logger.warning(
                "Startup dependency initialization failed; booting in degraded mode: %s",
                exc,
            )
        try:
            yield
        finally:
            await container.shutdown()

    fastapi_app = FastAPI(
        title="Clinix",
        version="0.1.0",
        lifespan=lifespan,
    )
    fastapi_app.state.container = container

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
    if frontend_dir.is_dir():
        fastapi_app.mount(
            "/static",
            StaticFiles(directory=str(frontend_dir)),
            name="static",
        )

    @fastapi_app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        index_path = frontend_dir / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_path)

    @fastapi_app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        ctr = _get_container(request)

        try:
            if ctr.db is None:
                ctr.db = Database(dsn=ctr.settings.database_url)
            if ctr.db._pool is None:
                await ctr.db.connect()
                ctr._opened_db = True
            postgres_ok = bool(await ctr.db.health_check())
        except Exception:
            postgres_ok = False

        try:
            if ctr.redis_client is None:
                ctr.redis_client = Redis.from_url(ctr.settings.redis_url)
                ctr._owns_redis = True
            redis_ok = bool(await ctr.redis_client.ping())
        except Exception:
            redis_ok = False

        try:
            if ctr.llm_client is None:
                ctr.llm_client = OllamaLLMClient(
                    base_url=ctr.settings.ollama_base_url,
                    default_model=ctr.settings.ollama_model,
                )
            ollama_ok = bool(await ctr.llm_client.health_check())
        except Exception:
            ollama_ok = False

        overall = "ok" if (postgres_ok and redis_ok and ollama_ok) else "degraded"
        return HealthResponse(
            status=overall,
            postgres=postgres_ok,
            redis=redis_ok,
            ollama=ollama_ok,
        )

    @fastapi_app.get("/metrics", response_model=MetricsResponse)
    async def get_metrics(request: Request) -> MetricsResponse:
        ctr = _get_container(request)
        return ctr.metrics.snapshot()

    @fastapi_app.get("/documents", response_model=list[DocumentSummary])
    async def list_documents(
        request: Request,
        tenant_id: Annotated[str, Query()] = "default",
    ) -> list[DocumentSummary]:
        ctr = _get_container(request)
        await ctr.ensure_ready()
        assert ctr.db is not None

        async with ctr.db.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT
                        d.id,
                        d.tenant_id,
                        d.filename,
                        d.doc_type,
                        d.status,
                        (SELECT COUNT(*) FROM parent_chunks p WHERE p.document_id = d.id),
                        (SELECT COUNT(*) FROM child_chunks c WHERE c.document_id = d.id),
                        d.created_at
                    FROM documents d
                    WHERE d.tenant_id = %s
                    ORDER BY d.created_at DESC
                    """,
                    (tenant_id,),
                )
                rows = await cur.fetchall()

        return [
            DocumentSummary(
                id=row[0],
                tenant_id=row[1],
                filename=row[2],
                doc_type=row[3],
                status=row[4],
                parent_count=int(row[5]),
                child_count=int(row[6]),
                created_at=row[7],
            )
            for row in rows
        ]

    @fastapi_app.delete("/documents/{document_id}")
    async def delete_document(
        request: Request,
        document_id: UUID,
        tenant_id: Annotated[str, Query()] = "default",
    ) -> dict[str, Any]:
        ctr = _get_container(request)
        await ctr.ensure_ready()
        assert ctr.db is not None
        assert ctr.cache is not None

        async with ctr.db.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    DELETE FROM documents
                    WHERE id = %s AND tenant_id = %s
                    RETURNING id
                    """,
                    (document_id, tenant_id),
                )
                deleted = await cur.fetchone()
            await conn.commit()

        if deleted is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        await ctr.cache.invalidate_tenant(tenant_id)
        return {"deleted": True, "document_id": str(document_id)}

    @fastapi_app.post("/ingest", response_model=IngestionResult)
    async def ingest_document(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        tenant_id: Annotated[str, Form()] = "default",
        doc_type: Annotated[str, Form()] = "guideline",
    ) -> IngestionResult:
        ctr = _get_container(request)
        await ctr.ensure_ready()
        assert ctr.cache is not None

        original_name = Path(file.filename or "upload.txt").name
        payload = await file.read()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / original_name
            tmp_path.write_bytes(payload)
            try:
                result = await ctr.pipeline.ingest_file(
                    tmp_path,
                    tenant_id=tenant_id,
                    doc_type=doc_type,
                )
                await ctr.cache.invalidate_tenant(tenant_id)
                return result
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

    @fastapi_app.post(
        "/ingest/async",
        response_model=AsyncIngestResponse,
        status_code=202,
    )
    async def ingest_document_async(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        tenant_id: Annotated[str, Form()] = "default",
        doc_type: Annotated[str, Form()] = "guideline",
    ) -> AsyncIngestResponse:
        ctr = _get_container(request)
        await ctr.ensure_ready()
        assert ctr.redis_client is not None

        original_name = Path(file.filename or "upload.txt").name
        suffix = Path(original_name).suffix.lower()
        if suffix not in _SUPPORTED_INGEST_EXTENSIONS:
            supported = sorted(_SUPPORTED_INGEST_EXTENSIONS)
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file extension '{suffix}'. Expected one of {supported}.",
            )

        payload = await file.read()
        job_id = str(uuid4())
        staging_dir = Path(tempfile.gettempdir()) / "medrag_async_ingest" / job_id
        staging_dir.mkdir(parents=True, exist_ok=True)
        staged_path = staging_dir / original_name
        staged_path.write_bytes(payload)

        try:
            await set_job_status(ctr.redis_client, job_id, "queued")
            await ctr.enqueue_ingest(job_id, str(staged_path), tenant_id, doc_type)
        except (RedisError, OSError) as exc:
            if staged_path.exists():
                staged_path.unlink()
            if staging_dir.exists():
                try:
                    staging_dir.rmdir()
                except OSError:
                    pass
            raise HTTPException(
                status_code=503,
                detail="Redis service unavailable.",
            ) from exc

        return AsyncIngestResponse(
            job_id=job_id,
            filename=original_name,
            tenant_id=tenant_id,
            status="queued",
        )

    @fastapi_app.get("/jobs/{job_id}", response_model=JobStatusResponse)
    async def job_status(request: Request, job_id: str) -> JobStatusResponse:
        ctr = _get_container(request)
        await ctr.ensure_ready()
        assert ctr.redis_client is not None
        try:
            return await get_job_status(ctr.redis_client, job_id)
        except (RedisError, OSError) as exc:
            raise HTTPException(
                status_code=503,
                detail="Redis service unavailable.",
            ) from exc

    @fastapi_app.post("/query", response_model=GenerationResult)
    async def query_rag(
        request: Request,
        body: QueryRequest,
    ) -> GenerationResult:
        if not body.query.strip():
            raise HTTPException(status_code=422, detail="Query must not be empty.")
        ctr = _get_container(request)
        await ctr.ensure_ready()
        return await ctr.rag_service.answer(body)

    @fastapi_app.post("/query/stream")
    async def query_rag_stream(
        request: Request,
        body: QueryRequest,
    ) -> StreamingResponse:
        if not body.query.strip():
            raise HTTPException(status_code=422, detail="Query must not be empty.")
        ctr = _get_container(request)
        await ctr.ensure_ready()

        async def _sse_events() -> AsyncIterator[str]:
            async for event in ctr.rag_service.stream_answer(body):
                event_name = event["event"]
                event_data = json.dumps(event["data"])
                yield f"event: {event_name}\ndata: {event_data}\n\n"

        return StreamingResponse(
            _sse_events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return fastapi_app


app = create_app()
