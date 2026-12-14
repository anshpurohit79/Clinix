# Milestone 2 Specification: Document Ingestion, Parent-Child Chunking & Local Embeddings

## Objective

Build the end-to-end local document ingestion pipeline: parse clinical PDFs and Markdown files, deduplicate by SHA-256 content hash, split text into Parent-Child chunks, generate 384-dim local embeddings (`BAAI/bge-small-en-v1.5`), and persist everything atomically to PostgreSQL.

## Strict Scope Boundaries

- Build **ONLY** the files listed below.
- Do **NOT** implement retrieval SQL queries, RRF fusion, Cross-Encoder reranking, Ollama generation, FastAPI endpoints, or Redis/ARQ workers in this milestone.
- Do **NOT** add LangChain, LlamaIndex, NLTK, spaCy, or tiktoken. Implement the Parent-Child chunker cleanly in pure Python.

## Fast Dependency Installation (CPU-Only PyTorch)

Before writing or running Milestone 2 tests, install the `[ml]` extras using `uv` and the lightweight CPU-only PyTorch wheel (~180 MB instead of the 2.5 GB CUDA wheel):

```powershell
.\.venv\Scripts\python.exe -m pip install uv
.\.venv\Scripts\uv.exe pip install --python .\.venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\uv.exe pip install --python .\.venv\Scripts\python.exe -e ".[dev,ml]" --extra-index-url https://download.pytorch.org/whl/cpu
```

## Target File Deliverables

1. `src/models.py` — Shared Pydantic data contracts used across M2 and future milestones.
2. `src/ingestion/__init__.py`
3. `src/ingestion/parser.py` — Streaming SHA-256 file hasher + PDF (`pymupdf`) and Markdown/text parser.
4. `src/ingestion/chunker.py` — Pure-Python structure-aware Parent-Child chunker.
5. `src/ingestion/embedder.py` — `EmbedderProtocol` + `LocalEmbedder` wrapping `sentence-transformers` (`BAAI/bge-small-en-v1.5`).
6. `src/ingestion/pipeline.py` — `IngestionPipeline` orchestrating dedup, parsing, chunking, batch embedding, and single-transaction Postgres persistence.
7. `tests/test_ingestion.py` — Unit and integration tests verifying all invariants, deduplication, atomic rollback, and real embedding dimensions.

## Exact Module Specifications

### 1. Shared Data Contracts (`src/models.py`)

Define these Pydantic v2 models:

- `ParsedPage(page_number: int, text: str, section_title: str | None = None)`
- `ParentChunkData(page_number: int, chunk_index: int, content: str, token_count: int, section_title: str | None = None)`
- `ChildChunkData(chunk_index: int, content: str, embedding: list[float] | None = None)`
- `IngestionResult(document_id: UUID, filename: str, content_hash: str, status: Literal["indexed", "skipped_duplicate"], parent_count: int, child_count: int)`

### 2. Parser & Content Hasher (`src/ingestion/parser.py`)

- `compute_file_hash(file_path: Path) -> str`: Reads file in 64 KB binary chunks and returns lowercase SHA-256 hex digest.
- `parse_document(file_path: Path) -> list[ParsedPage]`:
  - Raises `FileNotFoundError` if missing and `ValueError` for unsupported extensions (support `.pdf`, `.md`, `.txt`).
  - **PDF (`.pdf`):** Uses `pymupdf.open(file_path)`, extracts text per page with 1-indexed `page_number`, collapses excessive blank lines/trailing spaces while preserving paragraph breaks (`\n\n`), and skips empty pages.
  - **Markdown / Text (`.md`, `.txt`):** Reads UTF-8 text; for `.md`, splits on `#` / `##` headings when present to populate `section_title` (default `page_number=1`).

### 3. Parent-Child Chunker (`src/ingestion/chunker.py`)

Implement:

```python
def chunk_pages(
    pages: list[ParsedPage],
    parent_size: int = 1800,
    parent_overlap: int = 200,
    child_size: int = 450,
    child_overlap: int = 80,
) -> list[tuple[ParentChunkData, list[ChildChunkData]]]:
```

Requirements:

- Validate `parent_overlap < parent_size` and `child_overlap < child_size` (raise `ValueError` otherwise).
- Use recursive boundary-aware splitting in pure Python with separator preference: `"\n\n"` (paragraphs) → `". "` (sentences) → `" "` (words) → hard character slice only as a final fallback so words are not split mid-token.
- Each `ParentChunkData` gets a contiguous `chunk_index` across the document (`0, 1, 2, ...`), preserves its source `page_number` and `section_title`, and computes `token_count = max(1, len(content.split()))`.
- Subdivide each parent's content into smaller `ChildChunkData` pieces with contiguous `chunk_index` (`0, 1, ...` per parent). Strip whitespace and never emit empty chunks.

### 4. Local Embedder (`src/ingestion/embedder.py`)

Define a lightweight `EmbedderProtocol(typing.Protocol)` with:

- `def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]`
- `def embed_query(self, query: str) -> list[float]`

Implement `LocalEmbedder` using `SentenceTransformer(model_name)`:

- Default `model_name` comes from `settings.embedding_model` (`BAAI/bge-small-en-v1.5`).
- Always pass `normalize_embeddings=True` so vectors are L2-normalized (`||v|| ≈ 1.0`) for exact cosine distance (`<=>`) in `pgvector`.
- For `embed_query`, apply the BGE retrieval query prefix `"Represent this sentence for searching relevant passages: "` when the model name contains `"bge"` (do not prefix indexed document chunks in `embed_texts`).
- Return empty list `[]` if `texts` is empty.

### 5. Atomic Ingestion Pipeline (`src/ingestion/pipeline.py`)

Implement `IngestionPipeline(db: Database, embedder: EmbedderProtocol)`:

```python
async def ingest_file(
    self,
    file_path: Path,
    tenant_id: str = "default",
    doc_type: str = "guideline",
) -> IngestionResult:
```

Execution flow:

1. Compute `content_hash = compute_file_hash(file_path)`.
2. Query `documents` for existing `(tenant_id, content_hash)`. If found, return `IngestionResult` with `status="skipped_duplicate"` and existing parent/child counts without re-parsing or re-embedding.
3. Call `parse_document(file_path)` and `chunk_pages(pages)`. Raise `ValueError` if no extractable text is produced.
4. Collect all child chunk texts in order and call `embedder.embed_texts(...)` in a single batched call (use `asyncio.to_thread` so CPU embedding does not block the event loop).
5. Inside one single Postgres transaction (`async with conn.transaction():`):
   - Insert into `documents` with `status='indexed'` and return `document_id`.
   - Insert all `parent_chunks` and collect their generated `parent_id` UUIDs.
   - Insert all `child_chunks` with their `parent_id`, `document_id`, `tenant_id`, `content`, `chunk_index`, and 384-dim `embedding`.
   - Return `IngestionResult(status="indexed", ...)`. If any step inside the transaction fails, the transaction rolls back cleanly leaving zero orphan rows.

## Verification & Exit Criteria (`tests/test_ingestion.py`)

Milestone 2 is complete only when `ruff check src tests` and `pytest -v` pass with all Milestone 1 tests plus these 6 Milestone 2 tests:

1. `test_parse_pdf_and_markdown`: Programmatically creates a 2-page medical PDF in `tmp_path` (using `pymupdf`) and a `.md` file; verifies 1-indexed `page_number`, cleaned text, section heading extraction, and deterministic SHA-256 hashing.
2. `test_parent_child_chunking_invariants`: Verifies non-empty chunks, contiguous `chunk_index` numbering, child lengths within bounds, and validation errors on invalid overlap settings.
3. `test_ingest_file_persists_atomically` (using a fast fake 384-dim embedder): Ingests the generated PDF; verifies `documents.status == 'indexed'`, parent/child counts match Postgres rows, `embedding` is non-null 384-dim, and `tsv` matches a clinical keyword query.
4. `test_ingest_file_deduplicates_by_hash`: Re-ingesting the exact same PDF under the same `tenant_id` returns `status == "skipped_duplicate"` and adds zero new rows; ingesting the same PDF under a different `tenant_id` succeeds as a new document.
5. `test_atomic_rollback_on_failure`: Forces a DB/insert failure mid-ingestion and verifies zero partial `documents`, `parent_chunks`, or `child_chunks` rows remain in Postgres.
6. `test_local_bge_embedder_shape_and_norm`: Instantiates real `LocalEmbedder` (`BAAI/bge-small-en-v1.5`), embeds 2 short clinical sentences + 1 query, and verifies `len(vec) == 384` and L2 norm `abs(norm - 1.0) < 1e-3`.

*(Clean up all inserted test documents in fixtures so the database stays clean.)*

## Agent Execution Rules

- Present a concise file-by-file plan before creating files.
- Ask for approval before installing `[ml]` dependencies (using `uv` + CPU-only PyTorch index as specified above).
- Run `ruff check src tests` and `pytest -v` after implementation and report exact output.
- Stop cleanly once Milestone 2 passes—do not proceed to Milestone 3 until asked.
