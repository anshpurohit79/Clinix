"""Shared Pydantic v2 data contracts for MedRAG Engine."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class ParsedPage(BaseModel):
    """A cleaned page or section extracted from a source document."""

    page_number: int
    text: str
    section_title: str | None = None


class ParentChunkData(BaseModel):
    """A parent passage chunk stored for grounded LLM context."""

    page_number: int
    chunk_index: int
    content: str
    token_count: int
    section_title: str | None = None


class ChildChunkData(BaseModel):
    """A granular child chunk derived from a parent chunk for retrieval."""

    chunk_index: int
    content: str
    embedding: list[float] | None = None


class IngestionResult(BaseModel):
    """Outcome summary returned by document ingestion."""

    document_id: UUID
    filename: str
    content_hash: str
    status: Literal["indexed", "skipped_duplicate"]
    parent_count: int
    child_count: int


RetrievalMode = Literal["dense", "lexical", "hybrid", "hybrid_rerank"]


class ChildCandidate(BaseModel):
    """A child chunk candidate returned by dense, lexical, or RRF retrieval."""

    child_id: UUID
    parent_id: UUID
    document_id: UUID
    filename: str
    page_number: int
    section_title: str | None = None
    child_content: str
    score: float
    source: Literal["dense", "lexical", "rrf"]


class RetrievedChunk(BaseModel):
    """A deduplicated parent passage enriched with child-level retrieval scores."""

    parent_id: UUID
    document_id: UUID
    filename: str
    page_number: int
    section_title: str | None = None
    content: str
    matched_child_content: str
    dense_score: float | None = None
    lexical_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    final_score: float = 0.0


class RetrievalMetadata(BaseModel):
    """Per-stage latency telemetry (ms) and candidate count for a retrieval query."""

    mode: RetrievalMode
    embed_ms: float
    dense_ms: float
    lexical_ms: float
    rerank_ms: float
    total_ms: float
    candidate_count: int


class RetrievalResult(BaseModel):
    """Complete retrieval output containing ranked parent chunks and timing metadata."""

    query: str
    chunks: list[RetrievedChunk]
    metadata: RetrievalMetadata


class Citation(BaseModel):
    """A verified source citation linking an inline reference to a parent passage."""

    filename: str
    page_number: int
    parent_id: UUID
    excerpt: str


class GenerationMetadata(BaseModel):
    """Combined retrieval and LLM generation latency telemetry."""

    retrieval: RetrievalMetadata
    ttft_ms: float
    generation_ms: float
    model: str


class GenerationResult(BaseModel):
    """End-to-end RAG answer with abstention status, verified citations, and disclaimer."""

    query: str
    answer: str
    abstained: bool
    abstention_reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    unverified_citations: list[str] = Field(default_factory=list)
    disclaimer: str
    metadata: GenerationMetadata


class QueryRequest(BaseModel):
    """API request payload for synchronous and streaming RAG queries."""

    query: str
    tenant_id: str = "default"
    top_k: int = 5
    mode: RetrievalMode = "hybrid_rerank"
    doc_type: str | None = None


class DocumentSummary(BaseModel):
    """Summary metadata for an indexed document returned by GET /documents."""

    id: UUID
    tenant_id: str
    filename: str
    doc_type: str
    status: str
    parent_count: int
    child_count: int
    created_at: datetime


class HealthResponse(BaseModel):
    """Health status across PostgreSQL, Redis, and local Ollama."""

    status: Literal["ok", "degraded"]
    postgres: bool
    redis: bool
    ollama: bool


class AsyncIngestResponse(BaseModel):
    """Accepted response returned when an ingestion job is queued."""

    job_id: str
    filename: str
    tenant_id: str
    status: Literal["queued"]


class JobStatusResponse(BaseModel):
    """Status payload for a background ARQ ingestion job."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed", "not_found"]
    result: IngestionResult | None = None
    error: str | None = None


class MetricsResponse(BaseModel):
    """Snapshot of semantic cache performance and stage latency percentiles."""

    total_queries: int
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    abstention_count: int
    latency_p50_ms: dict[str, float]
    latency_p95_ms: dict[str, float]
