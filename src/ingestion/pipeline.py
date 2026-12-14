"""Atomic document ingestion pipeline orchestrating dedup, chunking, embedding, and DB writes."""

import asyncio
from pathlib import Path
from typing import Any

from src.ingestion.chunker import chunk_pages
from src.ingestion.embedder import EmbedderProtocol
from src.ingestion.parser import compute_file_hash, parse_document
from src.models import IngestionResult
from src.storage.db import Database


class IngestionPipeline:
    """Orchestrates idempotent, single-transaction document ingestion into PostgreSQL."""

    def __init__(self, db: Database, embedder: EmbedderProtocol) -> None:
        self._db = db
        self._embedder = embedder

    async def ingest_file(
        self,
        file_path: Path,
        tenant_id: str = "default",
        doc_type: str = "guideline",
    ) -> IngestionResult:
        """Ingest a document file into PostgreSQL with SHA-256 deduplication and rollback safety."""
        content_hash = compute_file_hash(file_path)

        async with self._db.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT
                        d.id,
                        d.filename,
                        (SELECT COUNT(*) FROM parent_chunks p WHERE p.document_id = d.id),
                        (SELECT COUNT(*) FROM child_chunks c WHERE c.document_id = d.id)
                    FROM documents d
                    WHERE d.tenant_id = %s AND d.content_hash = %s
                    """,
                    (tenant_id, content_hash),
                )
                existing = await cur.fetchone()

        if existing is not None:
            return IngestionResult(
                document_id=existing[0],
                filename=existing[1],
                content_hash=content_hash,
                status="skipped_duplicate",
                parent_count=int(existing[2]),
                child_count=int(existing[3]),
            )

        pages = parse_document(file_path)
        chunked_parents = chunk_pages(pages)
        if not chunked_parents:
            raise ValueError(f"Document produced no extractable text: {file_path}")

        child_texts = [child.content for _, children in chunked_parents for child in children]
        embeddings = await asyncio.to_thread(self._embedder.embed_texts, child_texts)
        if len(embeddings) != len(child_texts):
            raise ValueError(
                f"Embedder returned {len(embeddings)} vectors for {len(child_texts)} child chunks."
            )

        async with self._db.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO documents (tenant_id, filename, content_hash, doc_type, status)
                        VALUES (%s, %s, %s, %s, 'indexed')
                        RETURNING id
                        """,
                        (tenant_id, file_path.name, content_hash, doc_type),
                    )
                    document_id = (await cur.fetchone())[0]

                    child_rows: list[tuple[Any, ...]] = []
                    emb_idx = 0

                    for parent, children in chunked_parents:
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
                                document_id,
                                tenant_id,
                                parent.page_number,
                                parent.section_title,
                                parent.content,
                                parent.token_count,
                                parent.chunk_index,
                            ),
                        )
                        parent_id = (await cur.fetchone())[0]

                        for child in children:
                            child_rows.append(
                                (
                                    parent_id,
                                    document_id,
                                    tenant_id,
                                    child.content,
                                    child.chunk_index,
                                    embeddings[emb_idx],
                                )
                            )
                            emb_idx += 1

                    await cur.executemany(
                        """
                        INSERT INTO child_chunks (
                            parent_id, document_id, tenant_id, content, chunk_index, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        child_rows,
                    )

        return IngestionResult(
            document_id=document_id,
            filename=file_path.name,
            content_hash=content_hash,
            status="indexed",
            parent_count=len(chunked_parents),
            child_count=len(child_texts),
        )
