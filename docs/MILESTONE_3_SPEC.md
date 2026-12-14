# Milestone 3 Specification: Hybrid Retrieval, RRF Fusion, Cross-Encoder Reranking & Parent Expansion

## Objective

Build the two-stage retrieval engine in pure Python + raw SQL (`psycopg`): combine dense vector search (`pgvector` HNSW cosine similarity) with lexical full-text search (PostgreSQL `tsvector` GIN) via Reciprocal Rank Fusion (RRF), deduplicate by parent chunk, rerank candidates with a local Cross-Encoder, expand winners to their full parent chunks, and enforce strict `tenant_id` isolation across every query path.

## Strict Scope Boundaries

- Build **ONLY** the files listed below.
- Do **NOT** implement Ollama LLM generation, abstention prompting, citation verification, FastAPI routes, or Redis/ARQ workers in this milestone.
- Do **NOT** add new dependencies (`psycopg`, `pgvector`, `sentence-transformers` with `CrossEncoder`, and `pydantic` are already installed).

## Target File Deliverables

1. `src/models.py` — Extend existing models with `ChildCandidate`, `RetrievedChunk`, `RetrievalMetadata`, and `RetrievalResult`.
2. `src/retrieval/__init__.py` — Export `reciprocal_rank_fusion`, `RerankerProtocol`, `LocalCrossEncoderReranker`, and `HybridRetriever`.
3. `src/retrieval/fusion.py` — Pure-Python deterministic Reciprocal Rank Fusion (RRF).
4. `src/retrieval/reranker.py` — `RerankerProtocol` + `LocalCrossEncoderReranker` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) with sigmoid score normalization into `(0.0, 1.0)`.
5. `src/retrieval/retriever.py` — `HybridRetriever` supporting ablation modes (`"dense"`, `"lexical"`, `"hybrid"`, `"hybrid_rerank"`), `tenant_id` + optional `doc_type` filtering, parent-level deduplication, parent content expansion, and per-stage latency timings.
6. `tests/test_retrieval.py` — 6 unit and integration tests covering RRF math, dense + lexical SQL, parent deduplication, strict tenant isolation, rerank ordering/timings, and real Cross-Encoder scoring.

## Exact Module Specifications

### 1. Extended Shared Contracts (`src/models.py`)

Keep all Milestone 2 models intact and add:

- `RetrievalMode = Literal["dense", "lexical", "hybrid", "hybrid_rerank"]`
- `ChildCandidate(child_id: UUID, parent_id: UUID, document_id: UUID, filename: str, page_number: int, section_title: str | None = None, child_content: str, score: float, source: Literal["dense", "lexical", "rrf"])`
- `RetrievedChunk(parent_id: UUID, document_id: UUID, filename: str, page_number: int, section_title: str | None = None, content: str, matched_child_content: str, dense_score: float | None = None, lexical_score: float | None = None, rrf_score: float | None = None, rerank_score: float | None = None, final_score: float = 0.0)`
- `RetrievalMetadata(mode: RetrievalMode, embed_ms: float, dense_ms: float, lexical_ms: float, rerank_ms: float, total_ms: float, candidate_count: int)`
- `RetrievalResult(query: str, chunks: list[RetrievedChunk], metadata: RetrievalMetadata)`

### 2. Reciprocal Rank Fusion (`src/retrieval/fusion.py`)

Implement:

```python
def reciprocal_rank_fusion(
    ranked_lists: list[list[ChildCandidate]],
    k: int = 60,
    top_n: int = 20,
) -> list[tuple[ChildCandidate, float]]:
```

Requirements:

- Validate `k > 0` and `top_n >= 0` (raise `ValueError` otherwise).
- For each ranked list, assign 1-indexed ranks (`rank = 1, 2, ...`) and accumulate `1.0 / (k + rank)` keyed by `candidate.child_id`.
- Sort fused candidates deterministically by `(-rrf_score, str(candidate.child_id))` and return the top `top_n` pairs.
- Handle empty input lists cleanly and return `[]`.

### 3. Local Cross-Encoder Reranker (`src/retrieval/reranker.py`)

Define `RerankerProtocol(Protocol)`:

- `def score_pairs(self, query: str, passages: list[str]) -> list[float]`

Implement `LocalCrossEncoderReranker`:

- Wraps `sentence_transformers.CrossEncoder(model_name)` defaulting to `settings.reranker_model` (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- Return `[]` immediately if `passages` is empty.
- Run `self._model.predict([(query, p) for p in passages])` and convert each raw logit `x` to a calibrated `(0.0, 1.0)` probability via numerically stable sigmoid (`1.0 / (1.0 + math.exp(-x))`, guarding extreme values) so Milestone 4's `ABSTENTION_THRESHOLD = 0.35` operates on a consistent `[0, 1]` scale.

### 4. Hybrid Retriever & Parent Expansion (`src/retrieval/retriever.py`)

Implement `HybridRetriever(db: Database, embedder: EmbedderProtocol, reranker: RerankerProtocol | None = None)`:

```python
async def retrieve(
    self,
    query: str,
    tenant_id: str = "default",
    top_k: int = 5,
    candidate_k: int = 20,
    mode: RetrievalMode = "hybrid_rerank",
    doc_type: str | None = None,
) -> RetrievalResult:
```

Execution flow:

1. Validate `query.strip()` is non-empty and `top_k > 0`; if `mode == "hybrid_rerank"` and `self._reranker is None`, raise `ValueError`.
2. **Dense search** (for `"dense"`, `"hybrid"`, `"hybrid_rerank"`):
   - Embed query off-loop via `await asyncio.to_thread(self._embedder.embed_query, query)` and measure `embed_ms`.
   - Query `child_chunks` joined with `parent_chunks` and `documents` filtered by `c.tenant_id = %s AND d.status = 'indexed'` (and optional `d.doc_type = %s`), ordered by `c.embedding <=> %s::vector LIMIT %s`, returning cosine similarity `1.0 - (c.embedding <=> %s::vector)` as `dense_score`. Measure `dense_ms`.
3. **Lexical search** (for `"lexical"`, `"hybrid"`, `"hybrid_rerank"`):
   - Query `child_chunks` joined with `parent_chunks` and `documents` using `websearch_to_tsquery('english', %s)` (safe for arbitrary user punctuation) with `c.tsv @@ q`, filtered by `c.tenant_id = %s AND d.status = 'indexed'` (and optional `d.doc_type = %s`), ordered by `ts_rank_cd(c.tsv, q) DESC LIMIT %s`. Measure `lexical_ms`.
4. **Fusion & Parent Deduplication:**
   - Combine dense and lexical candidates using `reciprocal_rank_fusion([dense_hits, lexical_hits], k=60, top_n=candidate_k)` when in `"hybrid"` or `"hybrid_rerank"` mode (or use the single list directly for `"dense"` / `"lexical"`).
   - Deduplicate by `parent_id` preserving the highest-scoring child chunk per `parent_id` so the same parent passage is never returned twice.
   - Preserve individual `dense_score`, `lexical_score`, and `rrf_score` maps per `child_id` for debugging and Milestone 5 eval analysis.
5. **Cross-Encoder Reranking** (only in `"hybrid_rerank"` mode):
   - Score deduplicated candidate `child_content` strings off-loop via `await asyncio.to_thread(self._reranker.score_pairs, query, passages)`, measure `rerank_ms`, attach `rerank_score`, and re-sort descending by `rerank_score`.
6. **Parent Expansion:**
   - Slice the top `top_k` winners and fetch full `parent_chunks.content` in one SQL query (`WHERE p.id = ANY(%s) AND p.tenant_id = %s`).
   - Assemble `RetrievedChunk` objects in ranked order with `final_score` set to `rerank_score` (if reranked), else `rrf_score` (if hybrid), else `dense_score` or `lexical_score`.
   - Return `RetrievalResult` with accurate `RetrievalMetadata` timings (`time.perf_counter() * 1000`).

## Verification & Exit Criteria (`tests/test_retrieval.py`)

Milestone 3 is complete only when `ruff check src tests` and `pytest -v` pass with all 11 prior tests plus these 6 Milestone 3 tests:

1. `test_rrf_math_and_tie_breaking`: Verifies exact `1 / (60 + rank)` math, multi-list overlap boost, empty-list handling, and deterministic tie-breaking.
2. `test_dense_and_lexical_retrieval`: Ingests 2 short synthetic clinical Markdown files (e.g., Metformin renal dosing vs. Amoxicillin allergy) using a deterministic fake embedder; verifies `"lexical"` matches exact clinical terms (`"metformin"`) and `"dense"` ranks the aligned vector first.
3. `test_parent_deduplication_and_expansion`: Ingests a document whose single parent chunk splits into multiple child chunks matching the query; verifies `retrieve(...)` returns that `parent_id` at most once and populates `content` with the full parent chunk text.
4. `test_tenant_isolation_enforced`: Ingests a guideline under `tenant_id="hospital_a"` and queries under `tenant_id="hospital_b"` across all 4 modes (`"dense"`, `"lexical"`, `"hybrid"`, `"hybrid_rerank"`); verifies `0` chunks are returned in every mode.
5. `test_hybrid_rerank_reorders_and_records_timings`: Uses a fake reranker that scores candidate B higher than candidate A; verifies `"hybrid_rerank"` reorders results by `rerank_score` and populates non-negative stage latencies in `RetrievalMetadata`.
6. `test_local_cross_encoder_reranker_scores`: Instantiates real `LocalCrossEncoderReranker` (`cross-encoder/ms-marco-MiniLM-L-6-v2`), scores one relevant clinical passage and one unrelated passage for `"What is the contraindication for metformin in renal failure?"`, and verifies both scores lie in `(0.0, 1.0)` with `relevant_score > irrelevant_score`.

*(Clean up all inserted test documents in fixtures so the database stays clean.)*

## Agent Execution Rules

- Present a concise file-by-file plan before creating files.
- Do not install any new packages unless a required dependency is genuinely missing.
- Run `ruff check src tests` and `pytest -v` after implementation and report exact output.
- Stop cleanly once Milestone 3 passes—do not proceed to Milestone 4 until asked.
