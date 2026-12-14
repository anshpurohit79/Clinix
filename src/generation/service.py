"""RAG orchestrator tying retrieval, abstention gating, generation, and citation verification."""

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
from src.retrieval.retriever import HybridRetriever


class RAGService:
    """Coordinates retrieval, calibrated abstention, LLM streaming/generation, and citations."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client: LLMClientProtocol,
        settings: Settings | None = None,
    ) -> None:
        self._retriever = retriever
        self._llm_client = llm_client
        self._settings = settings or get_settings()

    async def answer(self, request: QueryRequest) -> GenerationResult:
        """Execute end-to-end synchronous RAG with abstention and citation verification."""
        retrieval = await self._retriever.retrieve(
            query=request.query,
            tenant_id=request.tenant_id,
            top_k=request.top_k,
            mode=request.mode,
            doc_type=request.doc_type,
        )

        abstained, reason = should_abstain(
            chunks=retrieval.chunks,
            threshold=self._settings.abstention_threshold,
            mode=request.mode,
        )
        if abstained:
            return GenerationResult(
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

        messages = build_grounded_messages(request.query, retrieval.chunks)
        t_gen = time.perf_counter()
        raw_answer = await self._llm_client.generate(
            messages, model=self._settings.ollama_model
        )
        generation_ms = (time.perf_counter() - t_gen) * 1000.0
        citations, unverified = verify_citations(raw_answer, retrieval.chunks)

        return GenerationResult(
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

    async def stream_answer(self, request: QueryRequest) -> AsyncIterator[dict[str, Any]]:
        """Stream metadata, token deltas, and final verified citation payload for SSE."""
        retrieval = await self._retriever.retrieve(
            query=request.query,
            tenant_id=request.tenant_id,
            top_k=request.top_k,
            mode=request.mode,
            doc_type=request.doc_type,
        )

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
            },
        }

        if abstained:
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
        full_answer = "".join(token_parts)
        citations, unverified = verify_citations(full_answer, retrieval.chunks)

        yield {
            "event": "done",
            "data": {
                "answer": full_answer,
                "citations": [citation.model_dump(mode="json") for citation in citations],
                "unverified_citations": unverified,
                "abstained": False,
                "abstention_reason": None,
                "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
                "ttft_ms": ttft_ms if ttft_ms is not None else generation_ms,
                "generation_ms": generation_ms,
                "model": self._settings.ollama_model,
            },
        }
