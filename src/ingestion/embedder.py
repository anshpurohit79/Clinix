"""Local dense embedding interface and SentenceTransformer implementation."""

from typing import Protocol

from sentence_transformers import SentenceTransformer

from src.config import get_settings

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbedderProtocol(Protocol):
    """Protocol for dense text and query embedding providers."""

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Embed a batch of passage texts into dense vectors."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query into a dense vector."""
        ...


class LocalEmbedder:
    """Local sentence-transformers embedder generating L2-normalized vectors."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or get_settings().embedding_model
        self._model = SentenceTransformer(self.model_name)

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Embed document chunks without query prefixing, L2-normalized."""
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [[float(x) for x in row] for row in vectors.tolist()]

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query, adding the BGE query prefix when using a BGE model."""
        formatted = (
            f"{_BGE_QUERY_PREFIX}{query}"
            if "bge" in self.model_name.lower()
            else query
        )
        vectors = self._model.encode(
            [formatted],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [float(x) for x in vectors[0].tolist()]
