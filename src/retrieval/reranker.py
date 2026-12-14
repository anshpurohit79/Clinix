"""Local cross-encoder reranking interface and SentenceTransformers implementation."""

import math
from typing import Protocol

from sentence_transformers import CrossEncoder

from src.config import get_settings


def _sigmoid(logit: float) -> float:
    """Convert an unbounded logit into a calibrated score strictly inside (0.0, 1.0)."""
    clamped = max(-30.0, min(30.0, float(logit)))
    return 1.0 / (1.0 + math.exp(-clamped))


class RerankerProtocol(Protocol):
    """Protocol for query-passage relevance scoring models."""

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        """Score each passage for relevance to the query in (0.0, 1.0)."""
        ...


class LocalCrossEncoderReranker:
    """Local sentence-transformers CrossEncoder with calibrated sigmoid scoring."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or get_settings().reranker_model
        self._model = CrossEncoder(self.model_name)

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        """Score query-passage pairs locally and map logits into (0.0, 1.0)."""
        if not passages:
            return []

        pairs = [(query, passage) for passage in passages]
        raw_scores = self._model.predict(pairs)
        if hasattr(raw_scores, "tolist"):
            raw_scores = raw_scores.tolist()
        if isinstance(raw_scores, (int, float)):
            raw_scores = [raw_scores]

        return [_sigmoid(float(score)) for score in raw_scores]
