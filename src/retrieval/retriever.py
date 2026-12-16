"""Two-stage hybrid retriever combining pgvector dense search, tsvector search, RRF, and rerank."""

import asyncio
import re
import time
from typing import Any, Literal
from uuid import UUID

from src.ingestion.embedder import EmbedderProtocol
from src.models import (
    ChildCandidate,
    RetrievalMetadata,
    RetrievalMode,
    RetrievalResult,
    RetrievedChunk,
)
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import RerankerProtocol
from src.storage.db import Database

_VALID_MODES: set[str] = {"dense", "lexical", "hybrid", "hybrid_rerank"}


def _rows_to_candidates(
    rows: list[tuple[Any, ...]],
    source: Literal["dense", "lexical"],
) -> list[ChildCandidate]:
    """Convert raw SQL result rows into ChildCandidate models."""
    return [
        ChildCandidate(
            child_id=row[0],
            parent_id=row[1],
            document_id=row[2],
            filename=row[3],
            page_number=int(row[4]),
            section_title=row[5],
            child_content=row[6],
            score=float(row[7]),
            source=source,
        )
        for row in rows
    ]


class HybridRetriever:
    """Retrieves parent passages using dense, lexical, RRF fusion, and optional reranking."""

    def __init__(
        self,
        db: Database,
        embedder: EmbedderProtocol,
        reranker: RerankerProtocol | None = None,
    ) -> None:
        self._db = db
        self._embedder = embedder
        self._reranker = reranker

    async def _dense_search(
        self,
        query_vec: list[float],
        tenant_id: str,
        limit: int,
        doc_type: str | None,
    ) -> list[ChildCandidate]:
        """Run pgvector cosine similarity search scoped by tenant_id."""
        filters = [
            "c.tenant_id = %s",
            "d.status = 'indexed'",
            "c.embedding IS NOT NULL",
        ]
        filter_params: list[Any] = [tenant_id]
        if doc_type is not None:
            filters.append("d.doc_type = %s")
            filter_params.append(doc_type)

        where_clause = " AND ".join(filters)
        sql = f"""
            SELECT
                c.id,
                c.parent_id,
                c.document_id,
                d.filename,
                p.page_number,
                p.section_title,
                c.content,
                (1.0 - (c.embedding <=> %s::vector))::float8 AS dense_score
            FROM child_chunks c
            JOIN parent_chunks p ON c.parent_id = p.id
            JOIN documents d ON c.document_id = d.id
            WHERE {where_clause}
            ORDER BY c.embedding <=> %s::vector ASC, c.id ASC
            LIMIT %s
        """
        params: tuple[Any, ...] = (query_vec, *filter_params, query_vec, limit)

        async with self._db.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(sql, params)
                rows = await cur.fetchall()
        return _rows_to_candidates(rows, source="dense")

    async def _execute_lexical_tsquery(
        self,
        tsquery_expr: str,
        tsquery_fn: Literal["websearch_to_tsquery", "to_tsquery"],
        tenant_id: str,
        limit: int,
        doc_type: str | None,
    ) -> list[ChildCandidate]:
        """Run a PostgreSQL tsvector query using the requested tsquery function."""
        filters = [
            "c.tenant_id = %s",
            "d.status = 'indexed'",
            "c.tsv @@ q.tsq",
        ]
        filter_params: list[Any] = [tenant_id]
        if doc_type is not None:
            filters.append("d.doc_type = %s")
            filter_params.append(doc_type)

        where_clause = " AND ".join(filters)
        sql = f"""
            WITH q AS (SELECT {tsquery_fn}('english', %s) AS tsq)
            SELECT
                c.id,
                c.parent_id,
                c.document_id,
                d.filename,
                p.page_number,
                p.section_title,
                c.content,
                ts_rank_cd(c.tsv, q.tsq)::float8 AS lexical_score
            FROM child_chunks c
            JOIN parent_chunks p ON c.parent_id = p.id
            JOIN documents d ON c.document_id = d.id
            CROSS JOIN q
            WHERE {where_clause}
            ORDER BY lexical_score DESC, c.id ASC
            LIMIT %s
        """
        params: tuple[Any, ...] = (tsquery_expr, *filter_params, limit)

        async with self._db.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(sql, params)
                rows = await cur.fetchall()
        return _rows_to_candidates(rows, source="lexical")

    async def _lexical_search(
        self,
        query: str,
        tenant_id: str,
        limit: int,
        doc_type: str | None,
    ) -> list[ChildCandidate]:
        """Run PostgreSQL tsvector full-text search with OR-token fallback on zero hits."""
        strict_hits = await self._execute_lexical_tsquery(
            query,
            tsquery_fn="websearch_to_tsquery",
            tenant_id=tenant_id,
            limit=limit,
            doc_type=doc_type,
        )
        if strict_hits:
            return strict_hits

        tokens = list(dict.fromkeys(t.lower() for t in re.findall(r"[A-Za-z0-9]+", query)))
        if not tokens:
            return []

        return await self._execute_lexical_tsquery(
            " | ".join(tokens),
            tsquery_fn="to_tsquery",
            tenant_id=tenant_id,
            limit=limit,
            doc_type=doc_type,
        )

    async def _fetch_parent_contents(
        self,
        parent_ids: list[UUID],
        tenant_id: str,
    ) -> dict[UUID, str]:
        """Fetch full parent passage contents in one batch query scoped by tenant_id."""
        if not parent_ids:
            return {}
        async with self._db.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, content
                    FROM parent_chunks
                    WHERE id = ANY(%s) AND tenant_id = %s
                    """,
                    (parent_ids, tenant_id),
                )
                rows = await cur.fetchall()
        return {row[0]: row[1] for row in rows}

    async def retrieve(
        self,
        query: str,
        tenant_id: str = "default",
        top_k: int = 5,
        candidate_k: int = 20,
        mode: RetrievalMode = "hybrid_rerank",
        doc_type: str | None = None,
        query_embedding: list[float] | None = None,
    ) -> RetrievalResult:
        """Retrieve ranked, parent-expanded chunks for a query within a single tenant."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive.")
        if mode not in _VALID_MODES:
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        if mode == "hybrid_rerank" and self._reranker is None:
            raise ValueError("A reranker instance is required when mode='hybrid_rerank'.")

        total_start = time.perf_counter()
        embed_ms = 0.0
        dense_ms = 0.0
        lexical_ms = 0.0
        rerank_ms = 0.0

        fetch_k = max(candidate_k, top_k)
        dense_hits: list[ChildCandidate] = []
        lexical_hits: list[ChildCandidate] = []

        if mode in {"dense", "hybrid", "hybrid_rerank"}:
            if query_embedding is None:
                t_embed = time.perf_counter()
                query_vec = await asyncio.to_thread(self._embedder.embed_query, query)
                embed_ms = (time.perf_counter() - t_embed) * 1000.0
            else:
                query_vec = query_embedding

            t_dense = time.perf_counter()
            dense_hits = await self._dense_search(
                query_vec=query_vec,
                tenant_id=tenant_id,
                limit=fetch_k,
                doc_type=doc_type,
            )
            dense_ms = (time.perf_counter() - t_dense) * 1000.0

        if mode in {"lexical", "hybrid", "hybrid_rerank"}:
            t_lex = time.perf_counter()
            lexical_hits = await self._lexical_search(
                query=query,
                tenant_id=tenant_id,
                limit=fetch_k,
                doc_type=doc_type,
            )
            lexical_ms = (time.perf_counter() - t_lex) * 1000.0

        dense_scores: dict[UUID, float] = {hit.child_id: hit.score for hit in dense_hits}
        lexical_scores: dict[UUID, float] = {hit.child_id: hit.score for hit in lexical_hits}
        rrf_scores: dict[UUID, float] = {}

        if mode == "dense":
            ranked_candidates = [(hit, hit.score) for hit in dense_hits[:fetch_k]]
        elif mode == "lexical":
            ranked_candidates = [(hit, hit.score) for hit in lexical_hits[:fetch_k]]
        else:
            fused = reciprocal_rank_fusion(
                [dense_hits, lexical_hits],
                k=60,
                top_n=fetch_k,
            )
            for cand, rrf_score in fused:
                rrf_scores[cand.child_id] = rrf_score
            ranked_candidates = fused

        deduped: list[tuple[ChildCandidate, float]] = []
        seen_parents: set[UUID] = set()
        for cand, stage_score in ranked_candidates:
            if cand.parent_id not in seen_parents:
                seen_parents.add(cand.parent_id)
                deduped.append((cand, stage_score))

        candidate_count = len(deduped)
        rerank_scores: dict[UUID, float] = {}

        if mode == "hybrid_rerank" and deduped:
            assert self._reranker is not None
            passages = [cand.child_content for cand, _ in deduped]
            t_rerank = time.perf_counter()
            scores = await asyncio.to_thread(self._reranker.score_pairs, query, passages)
            rerank_ms = (time.perf_counter() - t_rerank) * 1000.0
            if len(scores) != len(deduped):
                raise ValueError(
                    f"Reranker returned {len(scores)} scores for {len(deduped)} candidates."
                )

            reranked_pairs: list[tuple[ChildCandidate, float, float]] = []
            for (cand, prior_score), r_score in zip(deduped, scores, strict=True):
                r_val = float(r_score)
                rerank_scores[cand.child_id] = r_val
                reranked_pairs.append((cand, r_val, prior_score))

            reranked_pairs.sort(
                key=lambda item: (-item[1], -item[2], str(item[0].parent_id)),
            )
            ordered_winners = [(cand, r_val) for cand, r_val, _ in reranked_pairs[:top_k]]
        else:
            ordered_winners = deduped[:top_k]

        winner_parent_ids = [cand.parent_id for cand, _ in ordered_winners]
        parent_contents = await self._fetch_parent_contents(winner_parent_ids, tenant_id=tenant_id)

        chunks: list[RetrievedChunk] = []
        for cand, final_score in ordered_winners:
            parent_text = parent_contents.get(cand.parent_id)
            if parent_text is None:
                continue
            chunks.append(
                RetrievedChunk(
                    parent_id=cand.parent_id,
                    document_id=cand.document_id,
                    filename=cand.filename,
                    page_number=cand.page_number,
                    section_title=cand.section_title,
                    content=parent_text,
                    matched_child_content=cand.child_content,
                    dense_score=dense_scores.get(cand.child_id),
                    lexical_score=lexical_scores.get(cand.child_id),
                    rrf_score=rrf_scores.get(cand.child_id),
                    rerank_score=rerank_scores.get(cand.child_id),
                    final_score=final_score,
                )
            )

        total_ms = (time.perf_counter() - total_start) * 1000.0
        return RetrievalResult(
            query=query,
            chunks=chunks,
            metadata=RetrievalMetadata(
                mode=mode,
                embed_ms=embed_ms,
                dense_ms=dense_ms,
                lexical_ms=lexical_ms,
                rerank_ms=rerank_ms,
                total_ms=total_ms,
                candidate_count=candidate_count,
            ),
        )
