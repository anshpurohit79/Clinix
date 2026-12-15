"""RAG orchestrator tying retrieval, abstention, generation, semantic cache, and telemetry."""

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

from src.config import Settings, get_settings
from src.generation.llm import LLMClientProtocol
from src.generation.prompt import (
    ABSTENTION_ANSWER,
    NON_DIAGNOSTIC_DISCLAIMER,
    build_grounded_messages,
)
from src.generation.verifier import should_abstain, verify_citations
from src.models import GenerationMetadata, GenerationResult, QueryRequest
from src.observability.telemetry import MetricsCollector
from src.retrieval.retriever import HybridRetriever
from src.workers.cache import SemanticCache


class RAGService:
    """Coordinates retrieval, calibrated abstention, LLM streaming, caching, and telemetry."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client: LLMClientProtocol,
        settings: Settings | None = None,
        cache: SemanticCache | None = None,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self._retriever = retriever
        self._llm_client = llm_client
        self._settings = settings or get_settings()
        self._cache = cache
        self._metrics = metrics

    async def _embed_for_cache(
        self,
        query: str,
        mode: str,
    ) -> tuple[list[float] | None, float]:
        """Compute query embedding once when semantic cache lookup applies."""
        if self._cache is None or mode == "lexical":
            return None, 0.0
        t_embed = time.perf_counter()
        query_vec = await asyncio.to_thread(self._retriever._embedder.embed_query, query)
        return query_vec, (time.perf_counter() - t_embed) * 1000.0

    def _record_result_metrics(
        self,
        *,
        cache_hit: bool,
        result: GenerationResult,
        embed_ms_override: float = 0.0,
        total_ms_override: float | None = None,
    ) -> None:
        if self._metrics is None:
            return
        r_meta = result.metadata.retrieval
        embed_ms = embed_ms_override if embed_ms_override > 0.0 else r_meta.embed_ms
        if cache_hit:
            self._metrics.record_query(
                cache_hit=True,
                abstained=result.abstained,
                embed_ms=embed_ms,
                total_ms=total_ms_override if total_ms_override is not None else embed_ms,
            )
            return

        total_ms = (
            total_ms_override
            if total_ms_override is not None
            else (embed_ms + r_meta.total_ms + result.metadata.generation_ms)
        )
        self._metrics.record_query(
            cache_hit=False,
            abstained=result.abstained,
            embed_ms=embed_ms,
            dense_ms=r_meta.dense_ms,
            lexical_ms=r_meta.lexical_ms,
            rerank_ms=r_meta.rerank_ms,
            ttft_ms=result.metadata.ttft_ms,
            generation_ms=result.metadata.generation_ms,
            total_ms=total_ms,
        )

    async def answer(self, request: QueryRequest) -> GenerationResult:
        """Execute end-to-end synchronous RAG with optional cache, abstention, and telemetry."""
        total_start = time.perf_counter()
        query_vec, pre_embed_ms = await self._embed_for_cache(request.query, request.mode)

        if self._cache is not None and query_vec is not None:
            cached = await self._cache.lookup(
                request.tenant_id,
                request.mode,
                query_vec,
                doc_type=request.doc_type,
                top_k=request.top_k,
            )
            if cached is not None:
                total_ms = (time.perf_counter() - total_start) * 1000.0
                self._record_result_metrics(
                    cache_hit=True,
                    result=cached,
                    embed_ms_override=pre_embed_ms,
                    total_ms_override=total_ms,
                )
                return cached

        retrieval = await self._retriever.retrieve(
            query=request.query,
            tenant_id=request.tenant_id,
            top_k=request.top_k,
            mode=request.mode,
            doc_type=request.doc_type,
            query_embedding=query_vec,
        )
        if pre_embed_ms > 0.0:
            retrieval.metadata.embed_ms = pre_embed_ms
            retrieval.metadata.total_ms += pre_embed_ms

        abstained, reason = should_abstain(
            chunks=retrieval.chunks,
            threshold=self._settings.abstention_threshold,
            mode=request.mode,
        )
        if abstained:
            result = GenerationResult(
                query=request.query,
                answer=ABSTENTION_ANSWER,
                abstained=True,
                abstention_reason=reason,
                citations=[],
                unverified_citations=[],
                disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
                metadata=GenerationMetadata(
                    retrieval=retrieval.metadata,
                    ttft_ms=0.0,
                    generation_ms=0.0,
                    model=self._settings.ollama_model,
                ),
            )
            total_ms = (time.perf_counter() - total_start) * 1000.0
            self._record_result_metrics(
                cache_hit=False,
                result=result,
                total_ms_override=total_ms,
            )
            return result

        messages = build_grounded_messages(request.query, retrieval.chunks)
        t_gen = time.perf_counter()
        raw_answer = await self._llm_client.generate(
            messages, model=self._settings.ollama_model
        )
        generation_ms = (time.perf_counter() - t_gen) * 1000.0
        citations, unverified = verify_citations(raw_answer, retrieval.chunks)

        result = GenerationResult(
            query=request.query,
            answer=raw_answer,
            abstained=False,
            abstention_reason=None,
            citations=citations,
            unverified_citations=unverified,
            disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
            metadata=GenerationMetadata(
                retrieval=retrieval.metadata,
                ttft_ms=generation_ms,
                generation_ms=generation_ms,
                model=self._settings.ollama_model,
            ),
        )
        if self._cache is not None and query_vec is not None:
            await self._cache.store(
                request.tenant_id,
                request.mode,
                query_vec,
                result,
                doc_type=request.doc_type,
                top_k=request.top_k,
            )

        total_ms = (time.perf_counter() - total_start) * 1000.0
        self._record_result_metrics(
            cache_hit=False,
            result=result,
            total_ms_override=total_ms,
        )
        return result

    async def stream_answer(self, request: QueryRequest) -> AsyncIterator[dict[str, Any]]:
        """Stream metadata, token deltas, and final verified citation payload for SSE."""
        total_start = time.perf_counter()
        query_vec, pre_embed_ms = await self._embed_for_cache(request.query, request.mode)

        if self._cache is not None and query_vec is not None:
            cached = await self._cache.lookup(
                request.tenant_id,
                request.mode,
                query_vec,
                doc_type=request.doc_type,
                top_k=request.top_k,
            )
            if cached is not None:
                total_ms = (time.perf_counter() - total_start) * 1000.0
                self._record_result_metrics(
                    cache_hit=True,
                    result=cached,
                    embed_ms_override=pre_embed_ms,
                    total_ms_override=total_ms,
                )
                yield {
                    "event": "metadata",
                    "data": {
                        "chunks": [],
                        "retrieval_ms": 0.0,
                        "retrieval": cached.metadata.retrieval.model_dump(mode="json"),
                        "abstained": cached.abstained,
                        "abstention_reason": cached.abstention_reason,
                        "cache_hit": True,
                    },
                }
                yield {"event": "token", "data": {"delta": cached.answer}}
                yield {
                    "event": "done",
                    "data": {
                        "answer": cached.answer,
                        "citations": [c.model_dump(mode="json") for c in cached.citations],
                        "unverified_citations": cached.unverified_citations,
                        "abstained": cached.abstained,
                        "abstention_reason": cached.abstention_reason,
                        "disclaimer": cached.disclaimer,
                        "ttft_ms": 0.0,
                        "generation_ms": 0.0,
                        "model": cached.metadata.model,
                        "cache_hit": True,
                    },
                }
                return

        retrieval = await self._retriever.retrieve(
            query=request.query,
            tenant_id=request.tenant_id,
            top_k=request.top_k,
            mode=request.mode,
            doc_type=request.doc_type,
            query_embedding=query_vec,
        )
        if pre_embed_ms > 0.0:
            retrieval.metadata.embed_ms = pre_embed_ms
            retrieval.metadata.total_ms += pre_embed_ms

        abstained, reason = should_abstain(
            chunks=retrieval.chunks,
            threshold=self._settings.abstention_threshold,
            mode=request.mode,
        )

        yield {
            "event": "metadata",
            "data": {
                "chunks": [chunk.model_dump(mode="json") for chunk in retrieval.chunks],
                "retrieval_ms": retrieval.metadata.total_ms,
                "retrieval": retrieval.metadata.model_dump(mode="json"),
                "abstained": abstained,
                "abstention_reason": reason,
                "cache_hit": False,
            },
        }

        if abstained:
            abstain_result = GenerationResult(
                query=request.query,
                answer=ABSTENTION_ANSWER,
                abstained=True,
                abstention_reason=reason,
                citations=[],
                unverified_citations=[],
                disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
                metadata=GenerationMetadata(
                    retrieval=retrieval.metadata,
                    ttft_ms=0.0,
                    generation_ms=0.0,
                    model=self._settings.ollama_model,
                ),
            )
            total_ms = (time.perf_counter() - total_start) * 1000.0
            self._record_result_metrics(
                cache_hit=False,
                result=abstain_result,
                total_ms_override=total_ms,
            )
            yield {"event": "token", "data": {"delta": ABSTENTION_ANSWER}}
            yield {
                "event": "done",
                "data": {
                    "answer": ABSTENTION_ANSWER,
                    "citations": [],
                    "unverified_citations": [],
                    "abstained": True,
                    "abstention_reason": reason,
                    "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
                    "ttft_ms": 0.0,
                    "generation_ms": 0.0,
                    "model": self._settings.ollama_model,
                    "cache_hit": False,
                },
            }
            return

        messages = build_grounded_messages(request.query, retrieval.chunks)
        t_start = time.perf_counter()
        ttft_ms: float | None = None
        token_parts: list[str] = []

        async for delta in self._llm_client.stream_generate(
            messages, model=self._settings.ollama_model
        ):
            if not delta:
                continue
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t_start) * 1000.0
            token_parts.append(delta)
            yield {"event": "token", "data": {"delta": delta}}

        generation_ms = (time.perf_counter() - t_start) * 1000.0
        resolved_ttft = ttft_ms if ttft_ms is not None else generation_ms
        full_answer = "".join(token_parts)
        citations, unverified = verify_citations(full_answer, retrieval.chunks)

        result = GenerationResult(
            query=request.query,
            answer=full_answer,
            abstained=False,
            abstention_reason=None,
            citations=citations,
            unverified_citations=unverified,
            disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
            metadata=GenerationMetadata(
                retrieval=retrieval.metadata,
                ttft_ms=resolved_ttft,
                generation_ms=generation_ms,
                model=self._settings.ollama_model,
            ),
        )
        if self._cache is not None and query_vec is not None:
            await self._cache.store(
                request.tenant_id,
                request.mode,
                query_vec,
                result,
                doc_type=request.doc_type,
                top_k=request.top_k,
            )

        total_ms = (time.perf_counter() - total_start) * 1000.0
        self._record_result_metrics(
            cache_hit=False,
            result=result,
            total_ms_override=total_ms,
        )

        yield {
            "event": "done",
            "data": {
                "answer": full_answer,
                "citations": [citation.model_dump(mode="json") for citation in citations],
                "unverified_citations": unverified,
                "abstained": False,
                "abstention_reason": None,
                "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
                "ttft_ms": resolved_ttft,
                "generation_ms": generation_ms,
                "model": self._settings.ollama_model,
                "cache_hit": False,
            },
        }
