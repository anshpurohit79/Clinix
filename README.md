# Clinix

[![CI](https://github.com/anshpurohit79/Clinix/actions/workflows/ci.yml/badge.svg)](https://github.com/anshpurohit79/Clinix/actions/workflows/ci.yml)

Privacy-first, 100% local Retrieval-Augmented Generation (RAG) engine for clinical guidelines and biomedical literature, built from first principles without high-level orchestration wrappers.

> **Disclaimer:** Clinix is an educational and research assistant for navigating indexed clinical guidelines and scientific literature. It is not a medical device and must not be used for clinical diagnosis or patient treatment decisions.

> **Deployment Scope:** Clinix is currently a local single-user deployment: `tenant_id` enforces logical storage and cache partitioning, not multi-user authentication or authorization.

## Architectural Guardrails (For Developers & AI Agents)

Follow these non-negotiable constraints across every milestone:

- **No black-box RAG frameworks:** Do not install or import LangChain, LlamaIndex, Haystack, or similar orchestration libraries. All chunking, hybrid retrieval, RRF fusion, reranking, abstention gating, and prompt assembly are written in plain Python.
- **Single unified storage stack:** Use PostgreSQL 16 (`pgvector` + native `tsvector` Full-Text Search) for all relational metadata, parent/child chunks, dense vectors, and lexical search. Do not introduce FAISS, SQLite, ChromaDB, Qdrant, or Milvus.
- **100% local & privacy-first inference:** Use local `sentence-transformers` for embeddings/reranking and local Ollama for LLM generation. Do not add paid or third-party cloud LLM SDKs unless behind an explicit optional adapter.
- **Strict scope per milestone:** Only build what the active milestone spec requests. Do not silently scaffold future milestones or add unrequested dependencies.
- **Test every invariant:** Every core module must ship with deterministic `pytest` coverage and pass `ruff check` before moving to the next milestone.

## Unified Tech Stack

| Layer | Technology | Role |
|---|---|---|
| Database & Search | PostgreSQL 16 (`pgvector` HNSW + `tsvector` GIN) | ACID metadata, SHA-256 dedup, parent/child chunks, dense + lexical search |
| Queue & Cache | Redis 7 + ARQ | Async background PDF ingestion workers and semantic query cache |
| Embeddings | `BAAI/bge-small-en-v1.5` (384-dim, CPU) | Local dense semantic vectors (ablation target: `NeuML/pubmedbert-base-embeddings`) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (CPU) | Two-stage top-20 to top-5 cross-encoder precision reranking |
| Generator LLM | Ollama (`qwen2.5:3b` default; `qwen2.5:7b` optional) | Local streaming answer synthesis with strict inline citations |
| API & Frontend | FastAPI (async + SSE) + Zero-build HTML/CSS/Vanilla JS | Streaming query API, PDF upload, clickable source passage viewer |
| Quality & Infra | Docker Compose, `pytest`, `ruff`, GitHub Actions | Local reproducibility, automated tests, CI eval regression gates |

## System Pipeline

1. **Ingestion:** Parse PDFs/Markdown with `pymupdf`, compute SHA-256 `content_hash` for idempotent deduplication, split into Parent chunks (~900 tokens) and Child chunks (~250 tokens), embed children locally, and persist atomically to PostgreSQL.
2. **Hybrid Retrieval:** Run dense cosine similarity (`pgvector` HNSW) and lexical full-text search (`tsvector` GIN) scoped by `tenant_id`, then fuse candidate rankings with Reciprocal Rank Fusion (RRF).
3. **Rerank & Abstention Gate:** Score top-20 fused candidates with a local Cross-Encoder, expand top-5 winners to their parent chunks, and refuse to answer if the top relevance score falls below a calibrated threshold.
4. **Grounded Generation:** Stream responses from Ollama with strict inline citations (`[filename, p.X]`) verified deterministically against retrieved parent chunks.

## Repository Structure

```text
medrag-engine/
├── db/
│   └── init.sql            # Extensions, tables, HNSW + GIN indexes, cascading FKs
├── src/
│   ├── config.py           # Typed pydantic-settings configuration
│   ├── storage/            # Async psycopg pool, pgvector registration, repositories
│   ├── ingestion/          # PDF/MD parser, SHA-256 hasher, Parent-Child chunker
│   ├── retrieval/          # Dense + lexical SQL queries, RRF fusion, Cross-Encoder reranker
│   ├── generation/         # Abstention gate, citation prompt/verifier, Ollama SSE client
│   ├── api/                # FastAPI routes, SSE streaming, Pydantic schemas
│   ├── workers/            # Redis/ARQ async ingestion worker and semantic query cache
│   └── observability/      # Per-stage latency telemetry (embed, search, rerank, ttft)
├── eval/                   # Open-access WHO/PubMed corpus, Q&A dataset, ablation runner
├── tests/                  # Unit and integration tests (pytest + pytest-asyncio)
├── frontend/               # Streaming chat UI, PDF uploader, citation highlight viewer
├── docs/
│   └── MILESTONE_1_SPEC.md # Active milestone specification
├── docker-compose.yml
└── pyproject.toml
```

## Milestone Roadmap

| Milestone | Scope | Exit Criteria |
|---|---|---|
| **M1: Infra & Schema** | Repo layout, Docker (`pgvector` + `redis`), `db/init.sql`, `config.py`, async DB pool | Containers healthy; schema, HNSW/GIN indexes, dedup, and cascade tests pass |
| **M2: Ingestion & Chunking** | `pymupdf` parser, SHA-256 dedup, Parent-Child chunker, local embeddings to Postgres | PDFs ingest into parent/child rows; re-uploads deduplicate cleanly; `pytest` green |
| **M3: Hybrid Retrieval** | `pgvector` dense + `tsvector` lexical + RRF fusion + Cross-Encoder + parent expansion | Accurate top-5 parent retrieval for both semantic and exact clinical/drug queries |
| **M4: Generation & API** | Abstention gate, strict citation prompt + verifier, Ollama SSE client, FastAPI routes | Out-of-domain queries abstain; in-domain queries stream verified cited answers |
| **M5: Eval Harness & UI** | 10–15 WHO/PubMed PDFs, 30–50 Q&A eval set, 3-way ablation script, chat + citation UI | Benchmark table populated; offline end-to-end demo works cleanly |
| **M6: Scale & Observability** | Redis/ARQ workers, semantic cache, stage-latency metrics, tenant isolation tests, CI | Non-blocking ingestion, measured cache hit rate, zero cross-tenant leakage |

## Quickstart

```bash
# 1. Start PostgreSQL (pgvector) and Redis
docker compose up -d

# 2. Pull local generator model
ollama pull qwen2.5:3b

# 3. Install Python dependencies (editable + dev/ml tools)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev,ml]"

# 4. Start the ARQ background ingestion worker (separate terminal, for /ingest/async)
arq src.workers.tasks.WorkerSettings  # Windows: .\.venv\Scripts\arq.exe src.workers.tasks.WorkerSettings

# 5. Start the API & UI server (http://127.0.0.1:8000)
python run.py  # Windows: .\.venv\Scripts\python.exe run.py

# 6. Run tests and linter
pytest -v
ruff check src tests eval run.py
```

## Retrieval Benchmark

Evaluated locally with `python -m eval.benchmark --with-llm` (using `BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, and `qwen2.5:3b` via Ollama) on the **4-guideline / 16-query starter corpus** (12 in-domain + 4 out-of-domain queries in `eval/sample_corpus/` and `eval/qa_dataset.json`):

| Configuration | Recall@5 | MRR | nDCG@5 | Abstention Acc | Citation Validity | Uncited | Ret KW Cov | Ans KW Cov | Ret p50 (ms) | Ret p95 (ms) | RAG E2E p50 (ms) | RAG E2E p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dense Only (`pgvector` HNSW) | 1.000 | 1.000 | 1.000 | N/A | 0.917 | 0 (0.000) | 0.972 | 0.861 | 92.4 | 132.2 | 3173.3 | 13411.7 |
| Hybrid (`pgvector` + `tsvector` + RRF) | 1.000 | 1.000 | 1.000 | N/A | 0.917 | 0 (0.000) | 0.972 | 0.889 | 95.0 | 126.7 | 2328.3 | 4440.3 |
| Hybrid + Cross-Encoder Reranker | 1.000 | 1.000 | 1.000 | 1.000 | 0.917 | 0 (0.000) | 0.972 | 0.889 | 254.7 | 384.1 | 3307.3 | 4818.1 |

> Note: `Citation Validity` measures distinct `(filename, page_number)` citation targets per answer.
