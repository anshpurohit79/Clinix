# Milestone 1 Specification: Infrastructure, Schema & Storage Foundation

## Objective

Set up the local production infrastructure (PostgreSQL 16 + `pgvector`, Redis 7), initialize the unified relational + vector + full-text schema, and implement the typed configuration and async database connection pool with automated verification tests.

## Strict Scope Boundaries

- Build **ONLY** the files listed below.
- Do **NOT** implement PDF parsing, chunking, embedding models, retrieval queries, FastAPI routes, or frontend code in this milestone.
- Do **NOT** add LangChain, LlamaIndex, SQLAlchemy, Alembic, FAISS, or SQLite. Use raw `psycopg` (v3 async) + `pgvector` for full SQL transparency and performance.

## Target File Deliverables

1. `pyproject.toml` — Project metadata, Python `>=3.11`, core dependencies, and `pytest`/`ruff` config.
2. `docker-compose.yml` — `pgvector/pgvector:pg16` (port `5432`) and `redis:7-alpine` (port `6379`) with healthchecks and persistent Postgres volume.
3. `.env.example` — Default environment variables for local development.
4. `db/init.sql` — Extensions, 3 core tables, generated `tsvector` column, HNSW vector index, GIN full-text index, and tenant/FK indexes.
5. `src/__init__.py` and `src/config.py` — `pydantic-settings` `Settings` class loading `.env`.
6. `src/storage/__init__.py` and `src/storage/db.py` — Async `psycopg_pool.AsyncConnectionPool` manager with `pgvector.psycopg.register_vector_async` and health check helpers.
7. `tests/test_db_schema.py` — Integration tests verifying extensions, schema, auto-populated `tsvector`, deduplication constraints, cascading deletes, and cosine vector queries.

## Exact Configuration Specification

### Dependencies (`pyproject.toml`)

Include these exact core dependencies:

- `pymupdf>=1.24.0`
- `sentence-transformers>=3.0.0`
- `psycopg[binary,pool]>=3.2.0`
- `pgvector>=0.3.5`
- `redis>=5.2.0`
- `arq>=0.26.0`
- `fastapi>=0.115.0`
- `uvicorn[standard]>=0.32.0`
- `httpx>=0.27.0`
- `pydantic>=2.9.0`
- `pydantic-settings>=2.6.0`

Dev dependencies:

- `pytest>=8.3.0`
- `pytest-asyncio>=0.24.0`
- `ruff>=0.7.0`

### Environment Variables (`.env.example` & `src/config.py`)

| Variable | Default Value | Purpose |
|---|---|---|
| `DATABASE_URL` | `postgresql://medrag:medrag_dev_password@localhost:5432/medrag` | Async Postgres connection string |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis URL for ARQ workers and cache |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server endpoint |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Default local generator model |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local 384-dim dense embedding model |
| `EMBEDDING_DIM` | `384` | Vector column dimension |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local cross-encoder reranker |
| `ABSTENTION_THRESHOLD` | `0.35` | Minimum reranker score before abstaining |

## Exact SQL Schema Specification (`db/init.sql`)

Enable required extensions:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;
```

Create the 3 core tables with strict referential integrity:

```sql
CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id TEXT NOT NULL DEFAULT 'default',
    filename TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    doc_type TEXT NOT NULL DEFAULT 'guideline',
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant_id, content_hash)
);

CREATE TABLE IF NOT EXISTS parent_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    page_number INT NOT NULL,
    section_title TEXT,
    content TEXT NOT NULL,
    token_count INT NOT NULL,
    chunk_index INT NOT NULL
);

CREATE TABLE IF NOT EXISTS child_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    parent_id UUID NOT NULL REFERENCES parent_chunks(id) ON DELETE CASCADE,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    content TEXT NOT NULL,
    chunk_index INT NOT NULL,
    embedding vector(384),
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);
```

Create required indexes:

```sql
-- HNSW index for fast approximate cosine similarity search
CREATE INDEX IF NOT EXISTS idx_child_chunks_embedding_hnsw
    ON child_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- GIN index for fast lexical full-text search
CREATE INDEX IF NOT EXISTS idx_child_chunks_tsv_gin
    ON child_chunks USING gin (tsv);

-- Filtering and join indexes
CREATE INDEX IF NOT EXISTS idx_documents_tenant ON documents (tenant_id);
CREATE INDEX IF NOT EXISTS idx_parent_chunks_doc ON parent_chunks (document_id, tenant_id);
CREATE INDEX IF NOT EXISTS idx_child_chunks_parent ON child_chunks (parent_id);
CREATE INDEX IF NOT EXISTS idx_child_chunks_tenant ON child_chunks (tenant_id);
```

## Async Storage Pool Specification (`src/storage/db.py`)

Implement a clean `Database` manager class with:

- `async def connect(self) -> None`: Initializes `AsyncConnectionPool` with `open=False`, opens it, and registers `pgvector` on each connection (`configure=register_vector_async`).
- `async def close(self) -> None`: Gracefully closes the pool.
- `@asynccontextmanager async def connection(self)`: Yields an async connection from the pool.
- `async def health_check(self) -> bool`: Runs `SELECT 1` and verifies the `vector` extension is installed.

## Verification & Exit Criteria (`tests/test_db_schema.py`)

Milestone 1 is complete only when `docker compose up -d`, `ruff check src tests`, and `pytest -v` all pass with these 5 integration tests:

1. **Service health:** `Database.health_check()` returns `True` and Redis responds `True` to `PING`.
2. **Generated `tsvector` check:** Inserting a `child_chunks` row containing `"metformin contraindications renal"` automatically populates `tsv` and matches `to_tsquery('english', 'metformin & renal')`.
3. **Deduplication constraint:** Inserting two `documents` rows with the same `(tenant_id, content_hash)` raises `psycopg.errors.UniqueViolation`.
4. **Atomic cascade delete:** Deleting the `documents` row deletes all associated `parent_chunks` and `child_chunks` rows (count becomes `0`).
5. **Cosine vector query:** Inserting a 384-dim float vector into `child_chunks.embedding` and querying `ORDER BY embedding <=> $1::vector LIMIT 1` returns the inserted row with cosine distance near `0.0`.

*(Ensure tests clean up any inserted test rows inside a fixture so the database remains clean.)*

## Agent Execution Rules

- Present a brief file-by-file plan before creating files.
- Ask for user approval before running terminal commands that modify system state or containers.
- Run `ruff check src tests` and `pytest -v` after implementation and report the exact output.
- Stop cleanly once Milestone 1 passes—do not proceed to Milestone 2 until asked.
