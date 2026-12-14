"""Shared Pydantic v2 data contracts for MedRAG Engine."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel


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
