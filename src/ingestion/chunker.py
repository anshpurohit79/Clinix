"""Pure-Python boundary-aware Parent-Child text chunker."""

from src.models import ChildChunkData, ParentChunkData, ParsedPage

_SEPARATORS: tuple[str, ...] = ("\n\n", ". ", " ", "")


def _split_keep_sep(text: str, sep: str, max_size: int) -> list[str]:
    """Split text while retaining trailing separator characters for seamless merging."""
    if not sep:
        return [text[i : i + max_size] for i in range(0, len(text), max_size)]

    parts = text.split(sep)
    pieces: list[str] = []
    for idx, part in enumerate(parts):
        piece = f"{part}{sep}" if idx < len(parts) - 1 else part
        if piece:
            pieces.append(piece)
    return pieces


def _atomize(text: str, max_size: int, separators: tuple[str, ...]) -> list[str]:
    """Recursively split text into atomic pieces whose stripped length <= max_size."""
    if len(text.strip()) <= max_size:
        return [text] if text.strip() else []

    if not separators:
        return [
            text[i : i + max_size]
            for i in range(0, len(text), max_size)
            if text[i : i + max_size].strip()
        ]

    sep = separators[0]
    rest = separators[1:]
    if sep and sep not in text:
        return _atomize(text, max_size, rest)

    atoms: list[str] = []
    for piece in _split_keep_sep(text, sep, max_size):
        if len(piece.strip()) <= max_size:
            if piece.strip():
                atoms.append(piece)
        else:
            atoms.extend(_atomize(piece, max_size, rest))
    return atoms


def _split_text(text: str, max_size: int, overlap: int) -> list[str]:
    """Split text into non-empty boundary-aware chunks with character overlap."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_size:
        return [stripped]

    atoms = _atomize(stripped, max_size, _SEPARATORS)
    chunks: list[str] = []
    buf: list[str] = []

    for atom in atoms:
        candidate = "".join([*buf, atom]).strip()
        if not buf or len(candidate) <= max_size:
            buf.append(atom)
            continue

        chunk_text = "".join(buf).strip()
        if chunk_text:
            chunks.append(chunk_text)

        overlap_buf: list[str] = []
        if overlap > 0:
            for prev_atom in reversed(buf):
                trial_overlap = [prev_atom, *overlap_buf]
                overlap_text = "".join(trial_overlap).strip()
                combined_text = "".join([*trial_overlap, atom]).strip()
                if len(overlap_text) <= overlap and len(combined_text) <= max_size:
                    overlap_buf = trial_overlap
                else:
                    break
            if len(overlap_buf) >= len(buf):
                overlap_buf = overlap_buf[1:]

        buf = [*overlap_buf, atom]

    final_chunk = "".join(buf).strip()
    if final_chunk:
        chunks.append(final_chunk)

    return chunks


def chunk_pages(
    pages: list[ParsedPage],
    parent_size: int = 1800,
    parent_overlap: int = 200,
    child_size: int = 450,
    child_overlap: int = 80,
) -> list[tuple[ParentChunkData, list[ChildChunkData]]]:
    """Split parsed document pages into Parent chunks and subdivided Child chunks."""
    if parent_size <= 0 or child_size <= 0:
        raise ValueError("parent_size and child_size must be positive integers.")
    if parent_overlap < 0 or child_overlap < 0:
        raise ValueError("parent_overlap and child_overlap must be non-negative.")
    if parent_overlap >= parent_size:
        raise ValueError("parent_overlap must be strictly less than parent_size.")
    if child_overlap >= child_size:
        raise ValueError("child_overlap must be strictly less than child_size.")

    results: list[tuple[ParentChunkData, list[ChildChunkData]]] = []
    parent_chunk_index = 0

    for page in pages:
        parent_texts = _split_text(page.text, max_size=parent_size, overlap=parent_overlap)
        for parent_content in parent_texts:
            token_count = max(1, len(parent_content.split()))
            parent = ParentChunkData(
                page_number=page.page_number,
                chunk_index=parent_chunk_index,
                content=parent_content,
                token_count=token_count,
                section_title=page.section_title,
            )
            parent_chunk_index += 1

            child_texts = _split_text(parent_content, max_size=child_size, overlap=child_overlap)
            children = [
                ChildChunkData(chunk_index=child_idx, content=child_content)
                for child_idx, child_content in enumerate(child_texts)
            ]
            results.append((parent, children))

    return results
