"""Document ingestion package."""

from src.ingestion.chunker import chunk_pages
from src.ingestion.embedder import EmbedderProtocol, LocalEmbedder
from src.ingestion.parser import compute_file_hash, parse_document
from src.ingestion.pipeline import IngestionPipeline

__all__ = [
    "EmbedderProtocol",
    "IngestionPipeline",
    "LocalEmbedder",
    "chunk_pages",
    "compute_file_hash",
    "parse_document",
]
