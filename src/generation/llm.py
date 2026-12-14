"""Local Ollama HTTP/NDJSON client and LLM protocol definition."""

import json
from collections.abc import AsyncIterator
from typing import Protocol

import httpx

from src.config import get_settings


class LLMClientProtocol(Protocol):
    """Protocol for local or mock chat-completion LLM providers."""

    async def generate(self, messages: list[dict[str, str]], model: str | None = None) -> str:
        """Generate a complete response for chat messages."""
        ...

    def stream_generate(
        self, messages: list[dict[str, str]], model: str | None = None
    ) -> AsyncIterator[str]:
        """Stream response text deltas for chat messages."""
        ...

    async def health_check(self) -> bool:
        """Check whether the LLM backend is reachable."""
        ...


class OllamaLLMClient:
    """Async httpx client for local Ollama chat generation and streaming."""

    def __init__(
        self,
        base_url: str | None = None,
        default_model: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.default_model = default_model or settings.ollama_model
        self._timeout = httpx.Timeout(timeout_seconds, connect=10.0)

    async def generate(self, messages: list[dict[str, str]], model: str | None = None) -> str:
        """Send a non-streaming chat completion request to Ollama /api/chat."""
        payload = {
            "model": model or self.default_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.1},
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
        return str(data["message"]["content"])

    async def stream_generate(
        self, messages: list[dict[str, str]], model: str | None = None
    ) -> AsyncIterator[str]:
        """Stream NDJSON content deltas from Ollama /api/chat."""
        payload = {
            "model": model or self.default_model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": 0.1},
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line or not line.strip():
                        continue
                    chunk = json.loads(line)
                    delta = chunk.get("message", {}).get("content", "")
                    if delta:
                        yield str(delta)
                    if chunk.get("done") is True:
                        break

    async def health_check(self) -> bool:
        """Verify local Ollama server responsiveness via GET /api/tags."""
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                return response.status_code == 200
        except httpx.HTTPError:
            return False
