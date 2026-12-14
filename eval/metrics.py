"""Pure-Python IR and RAG evaluation metrics."""

import math


def recall_at_k(
    retrieved_filenames: list[str],
    expected_filenames: list[str],
    k: int = 5,
) -> float:
    """Compute Recall@k as the fraction of unique expected filenames in top-k hits."""
    if k <= 0:
        raise ValueError("k must be positive.")
    if not expected_filenames:
        return 0.0

    expected_set = {name.strip().lower() for name in expected_filenames if name.strip()}
    if not expected_set:
        return 0.0

    top_k_set = {name.strip().lower() for name in retrieved_filenames[:k] if name.strip()}
    hits = len(expected_set & top_k_set)
    return hits / len(expected_set)


def mean_reciprocal_rank(
    retrieved_filenames: list[str],
    expected_filenames: list[str],
) -> float:
    """Compute Reciprocal Rank (1 / 1-indexed rank) for the first relevant hit."""
    if not expected_filenames or not retrieved_filenames:
        return 0.0

    expected_set = {name.strip().lower() for name in expected_filenames if name.strip()}
    if not expected_set:
        return 0.0

    for rank, filename in enumerate(retrieved_filenames, start=1):
        if filename.strip().lower() in expected_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_filenames: list[str],
    expected_filenames: list[str],
    k: int = 5,
) -> float:
    """Compute binary-relevance nDCG@k with unique-file deduplication."""
    if k <= 0:
        raise ValueError("k must be positive.")
    if not expected_filenames or not retrieved_filenames:
        return 0.0

    expected_set = {name.strip().lower() for name in expected_filenames if name.strip()}
    if not expected_set:
        return 0.0

    dcg = 0.0
    seen_relevant: set[str] = set()
    for rank, filename in enumerate(retrieved_filenames[:k], start=1):
        key = filename.strip().lower()
        if key in expected_set and key not in seen_relevant:
            seen_relevant.add(key)
            dcg += 1.0 / math.log2(rank + 1)

    if dcg == 0.0:
        return 0.0

    ideal_hits = min(len(expected_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def abstention_accuracy(
    predictions: list[bool],
    expected_abstains: list[bool],
) -> float:
    """Compute exact-match accuracy across abstention predictions."""
    if len(predictions) != len(expected_abstains):
        raise ValueError("predictions and expected_abstains must have identical lengths.")
    if not expected_abstains:
        return 0.0

    matches = sum(
        pred is expected
        for pred, expected in zip(predictions, expected_abstains, strict=True)
    )
    return matches / len(expected_abstains)


def percentile(values: list[float], p: float) -> float:
    """Compute the p-th percentile (0 <= p <= 100) using linear interpolation."""
    if not 0.0 <= p <= 100.0:
        raise ValueError("Percentile p must lie in [0, 100].")
    if not values:
        return 0.0

    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]

    position = (p / 100.0) * (len(ordered) - 1)
    lower_idx = math.floor(position)
    upper_idx = math.ceil(position)
    if lower_idx == upper_idx:
        return ordered[lower_idx]

    weight = position - lower_idx
    return ordered[lower_idx] + weight * (ordered[upper_idx] - ordered[lower_idx])
