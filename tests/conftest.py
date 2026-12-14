"""Pytest configuration and shared async fixtures."""

import asyncio
import sys
import uuid
from collections.abc import AsyncIterator

import pytest
from redis.asyncio import Redis

from src.config import Settings, get_settings
from src.storage.db import Database

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


@pytest.fixture
def settings() -> Settings:
    """Return application settings."""
    return get_settings()


@pytest.fixture
async def db(settings: Settings) -> AsyncIterator[Database]:
    """Provide a connected Database pool for each test."""
    database = Database(dsn=settings.database_url)
    await database.connect()
    try:
        yield database
    finally:
        await database.close()


@pytest.fixture
async def redis_client(settings: Settings) -> AsyncIterator[Redis]:
    """Provide an async Redis client for each test."""
    client = Redis.from_url(settings.redis_url)
    try:
        yield client
    finally:
        await client.aclose()


@pytest.fixture
async def cleanup_documents(db: Database) -> AsyncIterator[list[uuid.UUID]]:
    """Track inserted document IDs and remove them after the test."""
    created_ids: list[uuid.UUID] = []
    yield created_ids
    if created_ids:
        async with db.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM documents WHERE id = ANY(%s)",
                    (created_ids,),
                )
            await conn.commit()
