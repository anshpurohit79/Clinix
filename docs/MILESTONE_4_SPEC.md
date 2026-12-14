# Milestone 4 Specification: Abstention Gate, Citation Verifier, Ollama SSE Client & FastAPI

## Objective

Complete the end-to-end local RAG backend: build the calibrated Abstention Gate, strict grounded prompt builder, deterministic Citation Verifier, async Ollama streaming client, `RAGService` orchestrator, and FastAPI server (including Server-Sent Events streaming and document upload/management endpoints).

## Strict Scope Boundaries

- Build **ONLY** the files listed below (plus adding `python-multipart>=0.0.12` to `pyproject.toml` for FastAPI `UploadFile` support).
- Do **NOT** build the `eval/` benchmark harness, React frontend, Redis/ARQ background workers, or semantic query cache in this milestone (those belong to Milestones 5 and 6).
- Do **NOT** add LangChain, LlamaIndex, or cloud LLM SDKs. Use raw `httpx.AsyncClient` against Ollama's local REST API (`POST /api/chat`).

## Target File Deliverables

1. `pyproject.toml` — Add `"python-multipart>=0.0.12"` to core dependencies (required by FastAPI file uploads) and install via `uv`.
2. `src/models.py` — Extend with `Citation`, `GenerationMetadata`, `GenerationResult`, `QueryRequest`, `DocumentSummary`, and `HealthResponse`.
3. `src/generation/__init__.py` — Export `build_grounded_messages`, `should_abstain`, `verify_citations`, `LLMClientProtocol`, `OllamaLLMClient`, and `RAGService`.
4. `src/generation/prompt.py` — Clinical grounding system prompt, context formatter, standard abstention message, and non-diagnostic disclaimer constant.
5. `src/generation/verifier.py` — Calibrated `should_abstain(...)` gate and deterministic `verify_citations(...)` checker.
6. `src/generation/llm.py` — `LLMClientProtocol` + `OllamaLLMClient` supporting both non-streaming (`generate`) and streaming (`stream_generate`) via `httpx.AsyncClient`.
7. `src/generation/service.py` — `RAGService` coordinating retrieval, abstention, generation/streaming, citation verification, and latency telemetry (`ttft_ms`, `generation_ms`).
8. `src/api/__init__.py` & `src/api/main.py` — FastAPI app factory (`create_app(...)`) with dependency injection for testing, lifespan resource management, CORS, and 6 REST/SSE endpoints.
9. `tests/test_generation_api.py` — 6 unit/API integration tests (running fast via `FakeLLMClient` + `httpx.ASGITransport`) plus 1 conditional live-Ollama smoke test that skips cleanly if Ollama is not running locally.

## Exact Module Specifications

### 1. Extended Shared Contracts (`src/models.py`)

Keep all Milestone 2 and Milestone 3 models intact and add:

- `Citation(filename: str, page_number: int, parent_id: UUID, excerpt: str)`
- `GenerationMetadata(retrieval: RetrievalMetadata, ttft_ms: float, generation_ms: float, model: str)`
- `GenerationResult(query: str, answer: str, abstained: bool, abstention_reason: str | None = None, citations: list[Citation] = [], unverified_citations: list[str] = [], disclaimer: str, metadata: GenerationMetadata)`
- `QueryRequest(query: str, tenant_id: str = "default", top_k: int = 5, mode: RetrievalMode = "hybrid_rerank", doc_type: str | None = None)`
- `DocumentSummary(id: UUID, tenant_id: str, filename: str, doc_type: str, status: str, parent_count: int, child_count: int, created_at: datetime)`
- `HealthResponse(status: Literal["ok", "degraded"], postgres: bool, redis: bool, ollama: bool)`

### 2. Grounded Prompting (`src/generation/prompt.py`)

Define constants:

- `NON_DIAGNOSTIC_DISCLAIMER`: `"Research and educational clinical-guideline assistant only — not a medical device and not for clinical diagnosis or patient treatment decisions."`
- `ABSTENTION_ANSWER`: `"Insufficient evidence in the indexed guidelines to answer this question reliably."`

Implement `build_grounded_messages(query: str, chunks: list[RetrievedChunk]) -> list[dict[str, str]]`:

- Returns `[system_msg, user_msg]` formatted for Ollama `/api/chat`.
- System prompt instructs the model strictly: answer only from the provided context passages; cite every clinical claim inline using exact format `[filename, p. X]`; never extrapolate dosages, contraindications, or treatments not explicitly stated; if context is insufficient, output `ABSTENTION_ANSWER`.
- User message formats each chunk cleanly with its source header (`Source: [filename, p. page_number] | Section: section_title`) followed by `chunk.content`, then the user question.

### 3. Abstention Gate & Citation Verifier (`src/generation/verifier.py`)

- `should_abstain(chunks: list[RetrievedChunk], threshold: float, mode: RetrievalMode) -> tuple[bool, str | None]`:
  - If `chunks` is empty, return `(True, "no_matching_chunks")`.
  - In `"hybrid_rerank"` mode, if the top chunk's `rerank_score` (or `final_score`) is `< threshold` (default `settings.abstention_threshold = 0.35`), return `(True, f"low_confidence:{top_score:.3f}<{threshold:.3f}")`.
  - Otherwise return `(False, None)`.
- `verify_citations(answer: str, chunks: list[RetrievedChunk]) -> tuple[list[Citation], list[str]]`:
  - Uses regex to extract all inline citation tags matching `\[([^,\[\]]+),\s*p\.\s*(\d+)\]` from `answer`.
  - Matches each `(filename, page_number)` (case-insensitive filename trim) against the retrieved chunks.
  - Valid matches are deduplicated into `verified_citations: list[Citation]` (with `excerpt = chunk.matched_child_content[:240]`).
  - Any cited `(filename, page_number)` not present in the retrieved chunks is recorded verbatim in `unverified_citations: list[str]`.

### 4. Local Ollama Client (`src/generation/llm.py`)

Define `LLMClientProtocol(Protocol)`:

- `async def generate(self, messages: list[dict[str, str]], model: str | None = None) -> str`
- `def stream_generate(self, messages: list[dict[str, str]], model: str | None = None) -> AsyncIterator[str]`
- `async def health_check(self) -> bool`

Implement `OllamaLLMClient`:

- Connects to `settings.ollama_base_url` (default `http://localhost:11434`) using `httpx.AsyncClient` with a generous read timeout (e.g., `120.0s` for CPU inference).
- `generate`: `POST /api/chat` with `{"model": ..., "messages": messages, "stream": False, "options": {"temperature": 0.1}}`, returning `data["message"]["content"]`.
- `stream_generate`: `POST /api/chat` with `"stream": True`, iterating NDJSON lines via `response.aiter_lines()`, parsing JSON, and yielding non-empty `chunk["message"]["content"]` deltas until `chunk.get("done")` is `True`.
- `health_check`: `GET /api/tags` with a short `2s` timeout, returning `True` on HTTP 200 and `False` on any connection error or timeout.

### 5. RAG Orchestrator (`src/generation/service.py`)

Implement `RAGService(retriever: HybridRetriever, llm_client: LLMClientProtocol, settings: Settings)`:

- `async def answer(self, request: QueryRequest) -> GenerationResult`:
  - Calls `retriever.retrieve(...)`.
  - Runs `should_abstain(...)`. If abstaining, skips LLM completely and returns `GenerationResult` with `abstained=True`, `answer=ABSTENTION_ANSWER`, `ttft_ms=0.0`, `generation_ms=0.0`, and `disclaimer=NON_DIAGNOSTIC_DISCLAIMER`.
  - Builds messages, calls `llm_client.generate(...)`, measures `generation_ms`, runs `verify_citations(...)`, and returns `GenerationResult`.
- `async def stream_answer(self, request: QueryRequest) -> AsyncIterator[dict[str, Any]]`:
  - Yields structured event dicts for SSE:
    - `{"event": "metadata", "data": {"chunks": [...], "retrieval_ms": ..., "abstained": ...}}`
    - If abstaining: yields `{"event": "token", "data": {"delta": ABSTENTION_ANSWER}}` and `{"event": "done", "data": ...}` without calling Ollama.
    - Otherwise streams `{"event": "token", "data": {"delta": token}}` while measuring `ttft_ms` (time to first token) and `generation_ms`, then runs `verify_citations(full_answer, chunks)` and yields `{"event": "done", "data": {"answer": ..., "citations": [...], "unverified_citations": [...], "abstained": False, "disclaimer": ..., "ttft_ms": ..., "generation_ms": ...}}`.

### 6. FastAPI Application (`src/api/main.py`)

Implement `create_app(...) -> FastAPI` (accepting optional overrides for `db`, `embedder`, `reranker`, `llm_client` so tests can inject fakes cleanly) plus module-level `app = create_app()`:

- Enable CORS (`allow_origins=["*"]` for local dev frontend).
- Endpoints:
  - `GET /health` → `HealthResponse` (`status="ok"` if Postgres & Redis are up; `"degraded"` otherwise; includes `ollama: bool`).
  - `GET /documents?tenant_id=default` → `list[DocumentSummary]` (ordered by `created_at DESC`, with parent/child counts).
  - `DELETE /documents/{document_id}?tenant_id=default` → deletes document scoped by `tenant_id` (`404` if not found), cascading cleanly to chunks.
  - `POST /ingest` → accepts `UploadFile` + `tenant_id: str = Form("default")` + `doc_type: str = Form("guideline")`, writes to a temporary file preserving extension, runs `IngestionPipeline.ingest_file(...)`, removes temp file in `finally`, and returns `IngestionResult`.
  - `POST /query` → accepts `QueryRequest`, returns `GenerationResult`.
  - `POST /query/stream` → accepts `QueryRequest`, returns `StreamingResponse(..., media_type="text/event-stream")` formatting each event as `event: <name>\ndata: <json>\n\n`.

## Verification & Exit Criteria (`tests/test_generation_api.py`)

Milestone 4 is complete when `ruff check src tests` and `pytest -v` pass with all 17 prior tests plus these tests:

1. `test_abstention_gate_blocks_low_confidence`: Verifies `should_abstain` triggers on empty chunks and when top `rerank_score < 0.35`, and passes when `>= 0.35`.
2. `test_citation_verifier_valid_and_hallucinated`: Verifies valid `[who_diabetes.pdf, p. 4]` citations map to `Citation` objects while fabricated `[fake_paper.pdf, p. 99]` citations are flagged in `unverified_citations`.
3. `test_rag_service_abstains_without_calling_llm`: Uses a spy `FakeLLMClient`; when top reranker score is below threshold, asserts `abstained` is `True` and LLM call count is `0`.
4. `test_api_health_and_document_lifecycle`: Tests `GET /health`, `POST /ingest` (uploading a real generated `.md` file), `GET /documents`, and `DELETE /documents/{id}` via `httpx.AsyncClient(transport=ASGITransport(app=app))`.
5. `test_api_query_returns_verified_citations`: Ingests a clinical file via `POST /ingest`, queries `POST /query` with `FakeLLMClient` returning a cited answer, and verifies `citations` and `disclaimer` in the JSON response.
6. `test_api_query_stream_sse_events`: Calls `POST /query/stream` and asserts SSE output contains `event: metadata`, at least one `event: token`, and `event: done` with verified citations.
7. `test_ollama_live_smoke` (conditional): Checks `await OllamaLLMClient().health_check()`; if Ollama is not running locally, calls `pytest.skip("Ollama not running locally")`; if running, verifies a short prompt returns non-empty text.

*(Clean up all inserted test documents in fixtures so the database stays clean.)*

## Agent Execution Rules

- Present a concise file-by-file plan before creating files.
- Ask approval before adding and installing `python-multipart>=0.0.12`.
- Run `ruff check src tests` and `pytest -v` after implementation and report exact output.
- Stop cleanly once Milestone 4 passes—do not proceed to Milestone 5 until asked.
