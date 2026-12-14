"""Clinical grounding prompts and safety constants."""

from src.models import RetrievedChunk

NON_DIAGNOSTIC_DISCLAIMER = (
    "Research and educational clinical-guideline assistant only — not a medical device "
    "and not for clinical diagnosis or patient treatment decisions."
)

ABSTENTION_ANSWER = (
    "Insufficient evidence in the indexed guidelines to answer this question reliably."
)

_SYSTEM_PROMPT = f"""You are MedRAG Engine, a strict clinical-guideline research assistant.
Follow these rules without exception:
1. Answer ONLY using facts explicitly stated in the provided Context Passages.
2. Cite every clinical claim inline using the exact tag format [filename, p. X], \
matching the filename and page number in each passage header (e.g., [who_diabetes.pdf, p. 4]).
3. Never extrapolate, guess, or invent dosages, contraindications, diagnostic thresholds, \
or treatment recommendations that are not directly supported by the Context Passages.
4. If the provided Context Passages do not contain sufficient evidence to answer reliably, \
reply with the exact sentence: {ABSTENTION_ANSWER}"""


def build_grounded_messages(
    query: str,
    chunks: list[RetrievedChunk],
) -> list[dict[str, str]]:
    """Build system and user chat messages for grounded clinical generation."""
    formatted_passages: list[str] = []
    for chunk in chunks:
        section = chunk.section_title or "N/A"
        header = f"Source: [{chunk.filename}, p. {chunk.page_number}] | Section: {section}"
        formatted_passages.append(f"{header}\n{chunk.content}")

    context_block = "\n\n---\n\n".join(formatted_passages)
    user_content = (
        f"Context Passages:\n\n{context_block}\n\n"
        f"Question: {query}\n\n"
        "Answer using only the Context Passages above and include inline "
        "[filename, p. X] citations:"
    )

    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
