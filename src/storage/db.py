"""Async PostgreSQL connection pool manager with pgvector support."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool


class Database:
    """Manages an async psycopg connection pool with pgvector registration."""

    def __init__(self, dsn: str, min_size: int = 1, max_size: int = 10) -> None:
        self._dsn = dsn
        self._min_size = min_size
        self._max_size = max_size
        self._pool: AsyncConnectionPool[AsyncConnection[Any]] | None = None

    async def connect(self) -> None:
        """Initialize and open the async connection pool."""
        if self._pool is not None:
            return
        pool = AsyncConnectionPool(
            conninfo=self._dsn,
            min_size=self._min_size,
            max_size=self._max_size,
            open=False,
            configure=register_vector_async,
        )
        await pool.open()
        try:
            await pool.wait()
        except Exception:
            await pool.close()
            raise
        self._pool = pool

    async def close(self) -> None:
        """Gracefully close the async connection pool."""
        if self._pool is None:
            return
        await self._pool.close()
        self._pool = None

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[AsyncConnection[Any]]:
        """Yield an async connection from the pool."""
        if self._pool is None:
            raise RuntimeError("Database pool is not connected. Call connect() first.")
        async with self._pool.connection() as conn:
            yield conn

    async def health_check(self) -> bool:
        """Verify database connectivity and that the pgvector extension is installed."""
        if self._pool is None:
            return False
        async with self.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT 1")
                ping_row = await cur.fetchone()
                await cur.execute(
                    "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
                )
                ext_row = await cur.fetchone()
                return bool(ping_row and ping_row[0] == 1 and ext_row and ext_row[0])
