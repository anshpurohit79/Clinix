# Milestone 6 Specification: Redis/ARQ Async Workers, Semantic Cache, Telemetry & CI

## Objective

Complete the production-scale layer of MedRAG Engine without adding new packages: add a tenant-isolated Redis Semantic Query Cache with automatic invalidation on document changes, ARQ async background ingestion workers (`POST /ingest/async` + `GET /jobs/{job_id}`), per-stage latency observability (`GET /metrics` + structured JSON logs), and a GitHub Actions CI workflow.

## Strict Scope Boundaries

- Build **ONLY** the files listed below (plus wiring cache, telemetry, and async ingest endpoints into `src/generation/service.py` and `src/api/main.py`).
- Do **NOT** install any new Python packages (`redis`, `arq`, `fastapi`, `httpx`, `pydantic`, `pytest`, `ruff` are already installed).
- Do **NOT** add Prometheus, Grafana, OpenTelemetry collectors, or Celery—keep observability and workers lean, native to Redis + ARQ + Python logging.

## Target File Deliverables

1. `src/models.py` — Extend with `AsyncIngestResponse`, `JobStatusResponse`, and `MetricsResponse`.
2. `src/workers/__init__.py` — Export `SemanticCache`, `ingest_document_job`, and `WorkerSettings`.
3. `src/workers/cache.py` — Tenant-scoped Redis Semantic Query Cache (cosine similarity threshold `0.95`, TTL, bounded per-tenant entries, and `invalidate_tenant(tenant_id)`).
4. `src/workers/tasks.py` — ARQ background ingestion worker (`ingest_document_job`, `WorkerSettings`) with Redis job state tracking (`queued` → `running` → `completed` / `failed`).
5. `src/observability/__init__.py` & `src/observability/telemetry.py` — `MetricsCollector` ring buffer (`deque(maxlen=1000)`) tracking cache hit rate, abstention rate, and p50/p95 stage latencies + structured JSON query logs.
6. `src/generation/service.py` — Integrate optional `SemanticCache` and `MetricsCollector` into `RAGService.answer(...)` and `stream_answer(...)`.
7. `src/api/main.py` — Add `POST /ingest/async` (`202 Accepted`), `GET /jobs/{job_id}`, and `GET /metrics`, plus automatic tenant cache invalidation on `POST /ingest` and `DELETE /documents/{document_id}`.
8. `.github/workflows/ci.yml` — GitHub Actions CI running `pgvector/pgvector:pg16` + `redis:7-alpine` service containers, `uv` + CPU PyTorch install, `ruff check src tests eval`, and `pytest -v`.
9. `tests/test_scale_and_observability.py` — 5 integration and unit tests covering semantic cache, tenant isolation, invalidation, async ingest job lifecycle, metrics endpoint, and CI workflow validity.

## Exact Module Specifications

### 1. Extended Shared Contracts (`src/models.py`)

Keep all Milestone 2–5 models intact and add:

- `AsyncIngestResponse(job_id: str, filename: str, tenant_id: str, status: Literal["queued"])`
- `JobStatusResponse(job_id: str, status: Literal["queued", "running", "completed", "failed", "not_found"], result: IngestionResult | None = None, error: str | None = None)`
- `MetricsResponse(total_queries: int, cache_hits: int, cache_misses: int, cache_hit_rate: float, abstention_count: int, latency_p50_ms: dict[str, float], latency_p95_ms: dict[str, float])`

### 2. Tenant-Isolated Redis Semantic Query Cache (`src/workers/cache.py`)

Implement `SemanticCache(redis_client: Redis, similarity_threshold: float = 0.95, ttl_seconds: int = 3600, max_entries: int = 200)`:

- Key namespace: `f"medrag:semcache:{tenant_id}:{mode}"` (strictly isolated by `tenant_id` and `mode`).
- `async def lookup(self, tenant_id: str, mode: str, query_embedding: list[float]) -> GenerationResult | None`:
  - Reads cached JSON entries for `(tenant_id, mode)` from Redis.
  - Computes cosine similarity via dot product (vectors are L2-normalized; guard zero-norm defensively).
  - If the best match has similarity `>= self.similarity_threshold`, deserializes and returns the cached `GenerationResult`; otherwise returns `None`.
- `async def store(self, tenant_id: str, mode: str, query_embedding: list[float], result: GenerationResult) -> None`:
  - Appends `{"embedding": query_embedding, "result": result.model_dump(mode="json")}` to Redis list (`LPUSH` + `LTRIM 0 (max_entries - 1)` + `EXPIRE ttl_seconds`).
- `async def invalidate_tenant(self, tenant_id: str) -> int`:
  - Scans and deletes all keys matching `f"medrag:semcache:{tenant_id}:*"`, returning the number of keys deleted.

### 3. ARQ Async Ingestion Worker (`src/workers/tasks.py`)

Implement job state helpers + ARQ worker entrypoint:

- Redis job key: `f"medrag:job:{job_id}"` (JSON payload with `status`, `result`, `error`, TTL `86400s`).
- `async def set_job_status(redis_client, job_id: str, status: str, result: IngestionResult | None = None, error: str | None = None) -> None`
- `async def get_job_status(redis_client, job_id: str) -> JobStatusResponse`
- `async def ingest_document_job(ctx: dict[str, Any], job_id: str, file_path: str, tenant_id: str = "default", doc_type: str = "guideline") -> dict[str, Any]`:
  - Marks job `"running"` in Redis.
  - Runs `ctx["pipeline"].ingest_file(Path(file_path), tenant_id=tenant_id, doc_type=doc_type)`.
  - Invalidates tenant semantic cache (`ctx["cache"].invalidate_tenant(tenant_id)`) if present.
  - Marks job `"completed"` with serialized `IngestionResult`; on any exception, marks job `"failed"` with `str(exc)` and re-raises.
  - Removes staged `file_path` in a `finally` block.
- `class WorkerSettings`: standard ARQ worker config (`functions = [ingest_document_job]`, `on_startup`, `on_shutdown`, `redis_settings = RedisSettings.from_dsn(get_settings().redis_url)`).

### 4. Stage Telemetry (`src/observability/telemetry.py`)

Implement `MetricsCollector(max_samples: int = 1000)`:

- `def record_query(self, *, cache_hit: bool, abstained: bool, embed_ms: float = 0.0, dense_ms: float = 0.0, lexical_ms: float = 0.0, rerank_ms: float = 0.0, ttft_ms: float = 0.0, generation_ms: float = 0.0, total_ms: float = 0.0) -> None`:
  - Updates counters (`total_queries`, `cache_hits`, `cache_misses`, `abstention_count`) and appends stage timings to bounded `deque` buffers.
  - Emits one structured JSON line via `logging.getLogger("medrag.telemetry").info(json.dumps(...))`.
- `def snapshot(self) -> MetricsResponse`:
  - Computes `cache_hit_rate` (`0.0` if `total_queries == 0`) and p50 / p95 (reusing linear interpolation) for each latency stage.

### 5. Service & FastAPI Wiring (`src/generation/service.py` & `src/api/main.py`)

- **RAGService:** Accept optional `cache: SemanticCache | None = None` and `metrics: MetricsCollector | None = None` (defaulting to `None` so all Milestone 4 tests stay 100% backwards-compatible).
- **src/api/main.py:** Initialize `SemanticCache` and `MetricsCollector` in app state (with optional test overrides in `create_app(...)`), invalidate tenant cache after `POST /ingest` and `DELETE /documents/{document_id}`, and add `POST /ingest/async` (`202`), `GET /jobs/{job_id}`, and `GET /metrics`.

### 6. GitHub Actions CI (`.github/workflows/ci.yml`)

Create a clean workflow triggered on `push` and `pull_request` to `main`/`master` with `pgvector/pgvector:pg16` + `redis:7-alpine` service containers, `db/init.sql` initialization, `uv` + CPU PyTorch + `uv pip install -e ".[dev,ml]"`, `ruff check src tests eval`, and `pytest -v`.

## Verification & Exit Criteria (`tests/test_scale_and_observability.py`)

Milestone 6 is complete when `ruff check src tests eval` and `pytest -v` pass with all prior tests and these 5 new tests:

1. `test_semantic_cache_hit_miss_and_tenant_isolation`
2. `test_semantic_cache_invalidation_on_ingest_and_delete`
3. `test_rag_service_serves_from_cache_without_calling_llm`
4. `test_async_ingest_endpoint_and_job_status`
5. `test_metrics_endpoint_and_ci_workflow_valid`

*(Clean up all Redis test keys and Postgres test documents in fixtures.)*

## Agent Execution Rules

- Present a concise file-by-file plan before creating files.
- Do not install any new packages.
- Run `ruff check src tests eval` and `pytest -v` after implementation and report exact output.
- Stop cleanly once Milestone 6 passes.
