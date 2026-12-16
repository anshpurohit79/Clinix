"""Milestone 1 integration tests for infrastructure, schema, and async storage."""

import uuid
from typing import Any

import psycopg.errors
import pytest
from redis.asyncio import Redis

from src.storage.db import Database


async def test_service_health(db: Database, redis_client: Redis) -> None:
    """Verify PostgreSQL (with pgvector) and Redis respond healthy."""
    assert await db.health_check() is True
    assert await redis_client.ping() is True


async def test_generated_tsvector(
    db: Database, cleanup_documents: list[uuid.UUID]
) -> None:
    """Verify child_chunks.tsv auto-populates and matches full-text queries."""
    doc_hash = f"hash-{uuid.uuid4().hex}"
    async with db.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO documents (tenant_id, filename, content_hash)
                VALUES (%s, %s, %s)
                RETURNING id
                """,
                ("test-tenant", "ada_guidelines.pdf", doc_hash),
            )
            doc_id = (await cur.fetchone())[0]
            cleanup_documents.append(doc_id)

            await cur.execute(
                """
                INSERT INTO parent_chunks (
                    document_id, tenant_id, page_number, section_title,
                    content, token_count, chunk_index
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    doc_id,
                    "test-tenant",
                    12,
                    "Metformin Safety",
                    "Metformin contraindications renal impairment assessment.",
                    7,
                    0,
                ),
            )
            parent_id = (await cur.fetchone())[0]

            await cur.execute(
                """
                INSERT INTO child_chunks (
                    parent_id, document_id, tenant_id, content, chunk_index
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    parent_id,
                    doc_id,
                    "test-tenant",
                    "metformin contraindications renal",
                    0,
                ),
            )
            child_id = (await cur.fetchone())[0]

            await cur.execute(
                """
                SELECT id FROM child_chunks
                WHERE id = %s
                  AND tsv @@ to_tsquery('english', 'metformin & renal')
                """,
                (child_id,),
            )
            match = await cur.fetchone()
        await conn.commit()

    assert match is not None
    assert match[0] == child_id


async def test_deduplication_constraint(
    db: Database, cleanup_documents: list[uuid.UUID]
) -> None:
    """Verify duplicate (tenant_id, content_hash) violates the unique constraint."""
    shared_hash = f"dedup-{uuid.uuid4().hex}"

    async with db.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO documents (tenant_id, filename, content_hash)
                VALUES (%s, %s, %s)
                RETURNING id
                """,
                ("tenant-a", "doc1.pdf", shared_hash),
            )
            doc_id = (await cur.fetchone())[0]
            cleanup_documents.append(doc_id)
        await conn.commit()

    with pytest.raises(psycopg.errors.UniqueViolation):
        async with db.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO documents (tenant_id, filename, content_hash)
                    VALUES (%s, %s, %s)
                    """,
                    ("tenant-a", "doc1_duplicate.pdf", shared_hash),
                )
            await conn.commit()


async def test_atomic_cascade_delete(
    db: Database, cleanup_documents: list[uuid.UUID]
) -> None:
    """Verify deleting a document cascades to parent_chunks and child_chunks."""
    doc_hash = f"cascade-{uuid.uuid4().hex}"

    async with db.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO documents (tenant_id, filename, content_hash)
                VALUES (%s, %s, %s)
                RETURNING id
                """,
                ("tenant-cascade", "cascade.pdf", doc_hash),
            )
            doc_id = (await cur.fetchone())[0]
            cleanup_documents.append(doc_id)

            await cur.execute(
                """
                INSERT INTO parent_chunks (
                    document_id, tenant_id, page_number, section_title,
                    content, token_count, chunk_index
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (doc_id, "tenant-cascade", 1, "Intro", "Parent passage", 2, 0),
            )
            parent_id = (await cur.fetchone())[0]

            await cur.execute(
                """
                INSERT INTO child_chunks (
                    parent_id, document_id, tenant_id, content, chunk_index
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                (parent_id, doc_id, "tenant-cascade", "Child passage", 0),
            )

            await cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))

            await cur.execute(
                "SELECT COUNT(*) FROM parent_chunks WHERE document_id = %s", (doc_id,)
            )
            parent_count = (await cur.fetchone())[0]

            await cur.execute(
                "SELECT COUNT(*) FROM child_chunks WHERE document_id = %s", (doc_id,)
            )
            child_count = (await cur.fetchone())[0]
        await conn.commit()

    assert parent_count == 0
    assert child_count == 0


async def test_cosine_vector_query(
    db: Database, cleanup_documents: list[uuid.UUID]
) -> None:
    """Verify 384-dim vector insertion and cosine similarity search."""
    doc_hash = f"vec-{uuid.uuid4().hex}"
    target_vec = [0.0] * 384
    target_vec[0] = 1.0

    other_vec = [0.0] * 384
    other_vec[1] = 1.0

    async with db.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO documents (tenant_id, filename, content_hash)
                VALUES (%s, %s, %s)
                RETURNING id
                """,
                ("tenant-vec", "vec.pdf", doc_hash),
            )
            doc_id = (await cur.fetchone())[0]
            cleanup_documents.append(doc_id)

            await cur.execute(
                """
                INSERT INTO parent_chunks (
                    document_id, tenant_id, page_number, section_title,
                    content, token_count, chunk_index
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (doc_id, "tenant-vec", 3, "Vectors", "Vector test parent", 3, 0),
            )
            parent_id = (await cur.fetchone())[0]

            await cur.execute(
                """
                INSERT INTO child_chunks (
                    parent_id, document_id, tenant_id, content, chunk_index, embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (parent_id, doc_id, "tenant-vec", "Target chunk", 0, target_vec),
            )
            target_id = (await cur.fetchone())[0]

            await cur.execute(
                """
                INSERT INTO child_chunks (
                    parent_id, document_id, tenant_id, content, chunk_index, embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (parent_id, doc_id, "tenant-vec", "Orthogonal chunk", 1, other_vec),
            )

            await cur.execute(
                """
                SELECT id, (embedding <=> %s::vector) AS distance
                FROM child_chunks
                WHERE tenant_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT 1
                """,
                (target_vec, "tenant-vec", target_vec),
            )
            row = await cur.fetchone()
        await conn.commit()

    assert row is not None
    assert row[0] == target_id
    assert row[1] == pytest.approx(0.0, abs=1e-6)


async def test_database_connect_closes_pool_when_wait_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Database.connect awaits pool.close() if pool.wait() raises."""
    created_pools: list[Any] = []

    class _FakePool:
        def __init__(self, **kwargs) -> None:
            self.open_called = False
            self.wait_called = False
            self.close_called = False
            created_pools.append(self)

        async def open(self) -> None:
            self.open_called = True

        async def wait(self) -> None:
            self.wait_called = True
            raise TimeoutError("pool wait timed out")

        async def close(self) -> None:
            self.close_called = True

    monkeypatch.setattr("src.storage.db.AsyncConnectionPool", _FakePool)
    test_db = Database(dsn="postgresql://unused")

    with pytest.raises(TimeoutError):
        await test_db.connect()

    assert len(created_pools) == 1
    assert created_pools[0].open_called is True
    assert created_pools[0].wait_called is True
    assert created_pools[0].close_called is True
    assert test_db._pool is None
