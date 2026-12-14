"""Calibrated abstention gating and deterministic inline citation verification."""

import re

from src.models import Citation, RetrievalMode, RetrievedChunk

_CITATION_PATTERN = re.compile(r"\[([^,\[\]]+),\s*p\.\s*(\d+)\]")


def should_abstain(
    chunks: list[RetrievedChunk],
    threshold: float,
    mode: RetrievalMode,
) -> tuple[bool, str | None]:
    """Determine whether retrieval confidence is too low to answer safely."""
    if not chunks:
        return True, "no_matching_chunks"

    if mode == "hybrid_rerank":
        top_chunk = chunks[0]
        top_score = (
            top_chunk.rerank_score
            if top_chunk.rerank_score is not None
            else top_chunk.final_score
        )
        if top_score < threshold:
            return True, f"low_confidence:{top_score:.3f}<{threshold:.3f}"

    return False, None


def verify_citations(
    answer: str,
    chunks: list[RetrievedChunk],
) -> tuple[list[Citation], list[str]]:
    """Verify inline [filename, p. X] citations deterministically against retrieved chunks."""
    chunk_lookup: dict[tuple[str, int], RetrievedChunk] = {}
    for chunk in chunks:
        key = (chunk.filename.strip().lower(), chunk.page_number)
        if key not in chunk_lookup:
            chunk_lookup[key] = chunk

    verified: list[Citation] = []
    seen_verified: set[tuple[str, int]] = set()
    unverified: list[str] = []
    seen_unverified: set[str] = set()

    for match in _CITATION_PATTERN.finditer(answer):
        raw_tag = match.group(0)
        filename_key = match.group(1).strip().lower()
        page_number = int(match.group(2))
        lookup_key = (filename_key, page_number)

        matched_chunk = chunk_lookup.get(lookup_key)
        if matched_chunk is not None:
            if lookup_key not in seen_verified:
                seen_verified.add(lookup_key)
                verified.append(
                    Citation(
                        filename=matched_chunk.filename,
                        page_number=matched_chunk.page_number,
                        parent_id=matched_chunk.parent_id,
                        excerpt=matched_chunk.matched_child_content[:240],
                    )
                )
        else:
            if raw_tag not in seen_unverified:
                seen_unverified.add(raw_tag)
                unverified.append(raw_tag)

    return verified, unverified
