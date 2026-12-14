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
