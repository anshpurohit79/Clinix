# Milestone 5 Specification: Evaluation Harness, Ablation Benchmarks & Lightweight Streaming UI

## Objective

Make MedRAG Engine demo-ready and quantitatively verifiable: build the reproducible evaluation & ablation harness (`Recall@5`, `MRR`, `nDCG@5`, `Abstention Accuracy`, `p50`/`p95` latency across `dense`, `hybrid`, and `hybrid_rerank`), ship a starter clinical guideline corpus + ground-truth Q&A dataset, and serve a clean, zero-build HTML/CSS/JS streaming chat + citation UI directly from FastAPI.

## Strict Scope Boundaries

- Build **ONLY** the files listed below (plus mounting the static frontend in `src/api/main.py`).
- Do **NOT** add Node.js, npm, React build toolchains, LangChain, Ragas, or Redis/ARQ workers in this milestone (workers, semantic caching, and CI belong to Milestone 6).
- Do **NOT** install any new Python packages—everything needed is already in `.venv`.

## Target File Deliverables

1. `eval/__init__.py`
2. `eval/metrics.py` — Pure-Python IR & RAG metric functions (`recall_at_k`, `mean_reciprocal_rank`, `ndcg_at_k`, `abstention_accuracy`, `percentile`).
3. `eval/sample_corpus/` — 4 structured clinical guideline Markdown documents (`who_type2_diabetes.md`, `who_hypertension_mgmt.md`, `who_malaria_treatment.md`, `who_antibiotic_stewardship.md`) containing realistic clinical terms, dosages, acronyms (`eGFR`, `HbA1c`, `SBP`, `ACT`, `MRSA`), and multi-section headings.
4. `eval/qa_dataset.json` — 16 ground-truth evaluation items (12 in-domain queries mixing semantic + exact clinical terms, plus 4 out-of-domain queries with `"should_abstain": true`).
5. `eval/benchmark.py` — Async ablation runner & CLI (`python -m eval.benchmark`) evaluating `"dense"`, `"hybrid"`, and `"hybrid_rerank"`, printing a Markdown summary table, and writing `eval/results.json`.
6. `frontend/index.html`, `frontend/styles.css`, `frontend/app.js` — Lightweight, responsive single-page UI served by FastAPI with PDF/MD drag-and-drop upload, document list & delete, retrieval mode selector, live SSE token streaming, expandable citation cards with relevance scores, stage-latency pills, and a prominent non-diagnostic disclaimer banner.
7. `src/api/main.py` — Mount `frontend/` at `/static` and serve `frontend/index.html` at `GET /`.
8. `tests/test_eval_and_ui.py` — 5 unit and integration tests verifying metric math, dataset schema integrity, benchmark runner execution, and FastAPI frontend asset serving.

## Exact Module Specifications

### 1. Pure-Python Metrics (`eval/metrics.py`)

Implement:

- `recall_at_k(retrieved_filenames: list[str], expected_filenames: list[str], k: int = 5) -> float`: Returns `1.0` if any expected filename appears in `retrieved_filenames[:k]`, else `0.0` (or fraction of unique expected filenames found when multiple are expected).
- `mean_reciprocal_rank(retrieved_filenames: list[str], expected_filenames: list[str]) -> float`: Returns `1.0 / rank` (1-indexed) for the first match in `retrieved_filenames`, or `0.0` if none match.
- `ndcg_at_k(retrieved_filenames: list[str], expected_filenames: list[str], k: int = 5) -> float`: Binary-relevance `nDCG@k` (`DCG@k / IDCG@k`, returning `0.0` if `expected_filenames` is empty or no hits).
- `abstention_accuracy(predictions: list[bool], expected_abstains: list[bool]) -> float`: Exact match rate across all items (`sum(p == e) / len(expected)`).
- `percentile(values: list[float], p: float) -> float`: Returns `p`-th percentile (`p` in `[0, 100]`, e.g., `50` and `95`) via linear interpolation; returns `0.0` for empty input.

### 2. Starter Clinical Corpus & Ground-Truth Dataset (`eval/sample_corpus/` & `eval/qa_dataset.json`)

- Create 4 realistic, concise Markdown clinical reference guides (~600–900 words each with `##` sections) covering Type 2 Diabetes (`metformin`, `eGFR < 30 mL/min`, `HbA1c`), Hypertension (`ACE inhibitors`, `amlodipine`, `SBP >= 140 mmHg`), Malaria (`artemether-lumefantrine`, `ACT`, `G6PD deficiency`), and Antibiotic Stewardship (`amoxicillin-clavulanate`, `vancomycin`, `MRSA`).
- Structure `eval/qa_dataset.json` as a JSON array of objects with 12 in-domain items (`should_abstain: false`) and 4 out-of-domain items (`should_abstain: true`).

### 3. Reproducible Ablation Runner (`eval/benchmark.py`)

Implement an importable async function `run_benchmark(...)` plus an `if __name__ == "__main__":` CLI entrypoint (`argparse`):

- CLI flags: `--corpus` (default `eval/sample_corpus`), `--dataset` (default `eval/qa_dataset.json`), `--output` (default `eval/results.json`), `--tenant-id` (default `eval_benchmark`), `--top-k` (default `5`), `--with-llm` (boolean flag, default `False`), `--keep-data` (boolean flag, default `False`).
- Execution flow:
  1. Delete any prior documents under `tenant_id` so every benchmark run starts clean.
  2. Ingest every `.pdf`, `.md`, and `.txt` file in `--corpus` via `IngestionPipeline`.
  3. For each mode in `["dense", "hybrid", "hybrid_rerank"]`:
     - Run `HybridRetriever.retrieve(query, tenant_id=tenant_id, top_k=top_k, mode=mode)` for every item in `--dataset`.
     - For `should_abstain == False` items: compute `Recall@5`, `MRR`, `nDCG@5`, and collect `metadata.total_ms`.
     - Evaluate `should_abstain(result.chunks, settings.abstention_threshold, mode)` across all items to compute `abstention_accuracy`.
  4. Print a clean Markdown table summarizing all 3 modes (`Recall@5`, `MRR`, `nDCG@5`, `Abstention Acc`, `p50 ms`, `p95 ms`) and write full structured JSON to `--output`.
  5. Clean up `eval_benchmark` rows in a `finally` block (unless `--keep-data` is passed).

### 4. Lightweight Zero-Build UI (`frontend/` + `src/api/main.py`)

Build a crisp, modern clinical-assistant web UI using plain HTML, CSS, and ES6 JS (no build step):

- **Top Banner:** Clear, non-dismissible Non-Diagnostic Research Disclaimer + live service health badges (`Postgres`, `Redis`, `Ollama`) fetched from `GET /health`.
- **Left Sidebar (Document Manager):** File upload control (`POST /ingest` for `.pdf`, `.md`, `.txt`) with upload status feedback (`indexed` vs. `skipped_duplicate`), plus indexed documents list (`GET /documents`) with filename, parent/child chunk counts, and delete button (`DELETE /documents/{id}`).
- **Main Chat Panel:** Retrieval mode selector (`hybrid_rerank`, `hybrid`, `dense`, `lexical`), live SSE token streaming from `POST /query/stream` using `fetch` + `ReadableStream`, distinct `Abstained / Insufficient Evidence` badge, expandable Citation Cards, and compact stage-latency pills (`embed`, `dense`, `lexical`, `rerank`, `ttft`).
- **FastAPI Static Wiring (`src/api/main.py`):** Mount `frontend/` at `/static` using `fastapi.staticfiles.StaticFiles` (only if directory exists) and return `FileResponse("frontend/index.html")` at `GET /`.

## Verification & Exit Criteria (`tests/test_eval_and_ui.py`)

Milestone 5 is complete when `ruff check src tests eval` and `pytest -v` pass with all prior tests and these 5 new tests:

1. `test_eval_metrics_math`
2. `test_sample_dataset_schema_valid`
3. `test_benchmark_runner_ablation_modes`
4. `test_frontend_served_by_fastapi`
5. `test_benchmark_real_models_smoke`

## Agent Execution Rules

- Present a concise file-by-file plan before creating files.
- Do not install any new packages.
- Run `ruff check src tests eval` and `pytest -v` after implementation.
- Also run `.\.venv\Scripts\python.exe -m eval.benchmark` once at the end and report the generated Markdown ablation table.
- Stop cleanly once Milestone 5 passes—do not proceed to Milestone 6 until asked.
