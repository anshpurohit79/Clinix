"""ARQ background document ingestion worker and Redis job status tracking."""

import json
from pathlib import Path
from typing import Any

from arq.connections import RedisSettings
from redis.asyncio import Redis

from src.config import get_settings
from src.ingestion.embedder import LocalEmbedder
from src.ingestion.pipeline import IngestionPipeline
from src.models import IngestionResult, JobStatusResponse
from src.storage.db import Database
from src.workers.cache import SemanticCache

_JOB_TTL_SECONDS = 86400


def _job_key(job_id: str) -> str:
    return f"medrag:job:{job_id}"


async def set_job_status(
    redis_client: Redis,
    job_id: str,
    status: str,
    result: IngestionResult | None = None,
    error: str | None = None,
) -> None:
    """Persist ingestion job status in Redis with a 24-hour TTL."""
    payload = {
        "job_id": job_id,
        "status": status,
        "result": result.model_dump(mode="json") if result is not None else None,
        "error": error,
    }
    await redis_client.set(_job_key(job_id), json.dumps(payload), ex=_JOB_TTL_SECONDS)


async def get_job_status(redis_client: Redis, job_id: str) -> JobStatusResponse:
    """Retrieve ingestion job status from Redis, returning status='not_found' if absent."""
    raw = await redis_client.get(_job_key(job_id))
    if raw is None:
        return JobStatusResponse(job_id=job_id, status="not_found")
    decoded = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    data = json.loads(decoded)
    return JobStatusResponse.model_validate(data)


async def ingest_document_job(
    ctx: dict[str, Any],
    job_id: str,
    file_path: str,
    tenant_id: str = "default",
    doc_type: str = "guideline",
) -> dict[str, Any]:
    """ARQ background task executing IngestionPipeline and invalidating tenant cache."""
    redis_client: Redis = ctx["redis"]
    pipeline: IngestionPipeline = ctx["pipeline"]
    cache: SemanticCache | None = ctx.get("cache")
    staged_path = Path(file_path)

    await set_job_status(redis_client, job_id, "running")
    try:
        result = await pipeline.ingest_file(
            staged_path,
            tenant_id=tenant_id,
            doc_type=doc_type,
        )
        if cache is not None:
            await cache.invalidate_tenant(tenant_id)
        await set_job_status(redis_client, job_id, "completed", result=result)
        return result.model_dump(mode="json")
    except Exception as exc:
        await set_job_status(redis_client, job_id, "failed", error=str(exc))
        raise
    finally:
        if staged_path.exists():
            staged_path.unlink()
        parent = staged_path.parent
        if parent.name == job_id and parent.exists():
            try:
                parent.rmdir()
            except OSError:
                pass


async def _on_startup(ctx: dict[str, Any]) -> None:
    """Initialize DB pool, embedder, ingestion pipeline, and semantic cache for ARQ worker."""
    settings = get_settings()
    db = Database(dsn=settings.database_url)
    await db.connect()
    embedder = LocalEmbedder(settings.embedding_model)
    cache_redis = Redis.from_url(settings.redis_url)

    ctx["db"] = db
    ctx["pipeline"] = IngestionPipeline(db=db, embedder=embedder)
    ctx["cache_redis"] = cache_redis
    ctx["cache"] = SemanticCache(redis_client=cache_redis)


async def _on_shutdown(ctx: dict[str, Any]) -> None:
    """Cleanly release worker DB and Redis connections."""
    cache_redis: Redis | None = ctx.get("cache_redis")
    if cache_redis is not None:
        await cache_redis.aclose()
    db: Database | None = ctx.get("db")
    if db is not None:
        await db.close()


class WorkerSettings:
    """ARQ worker configuration."""

    functions = [ingest_document_job]
    on_startup = _on_startup
    on_shutdown = _on_shutdown
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
