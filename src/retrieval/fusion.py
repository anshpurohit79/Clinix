"""Pure-Python deterministic Reciprocal Rank Fusion (RRF)."""

from uuid import UUID

from src.models import ChildCandidate


def reciprocal_rank_fusion(
    ranked_lists: list[list[ChildCandidate]],
    k: int = 60,
    top_n: int = 20,
) -> list[tuple[ChildCandidate, float]]:
    """Fuse multiple ranked candidate lists via 1 / (k + rank) scoring."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if top_n < 0:
        raise ValueError("top_n must be non-negative.")
    if not ranked_lists or top_n == 0:
        return []

    scores: dict[UUID, float] = {}
    candidates: dict[UUID, ChildCandidate] = {}

    for ranked_list in ranked_lists:
        for rank, candidate in enumerate(ranked_list, start=1):
            child_id = candidate.child_id
            scores[child_id] = scores.get(child_id, 0.0) + (1.0 / (k + rank))
            if child_id not in candidates:
                candidates[child_id] = candidate

    if not scores:
        return []

    ordered_ids = sorted(
        scores,
        key=lambda cid: (-scores[cid], str(cid)),
    )
    return [(candidates[cid], scores[cid]) for cid in ordered_ids[:top_n]]
