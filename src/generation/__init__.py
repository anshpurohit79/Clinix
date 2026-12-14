"""Grounded prompting, abstention gating, citation verification, and LLM generation."""

from src.generation.llm import LLMClientProtocol, OllamaLLMClient
from src.generation.prompt import (
    ABSTENTION_ANSWER,
    NON_DIAGNOSTIC_DISCLAIMER,
    build_grounded_messages,
)
from src.generation.service import RAGService
from src.generation.verifier import should_abstain, verify_citations

__all__ = [
    "ABSTENTION_ANSWER",
    "LLMClientProtocol",
    "NON_DIAGNOSTIC_DISCLAIMER",
    "OllamaLLMClient",
    "RAGService",
    "build_grounded_messages",
    "should_abstain",
    "verify_citations",
]
