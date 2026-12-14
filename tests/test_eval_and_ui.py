"""Milestone 5 unit and integration tests for evaluation metrics, benchmark runner, and UI."""

import json
import math
import uuid
from pathlib import Path

import httpx
import pytest

from eval.benchmark import run_benchmark
from eval.metrics import (
    abstention_accuracy,
    mean_reciprocal_rank,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from src.api.main import create_app
from src.generation.prompt import NON_DIAGNOSTIC_DISCLAIMER
from src.storage.db import Database


class _BenchmarkFakeEmbedder:
    """Fast deterministic 384-dim embedder encoding clinical corpus keywords."""

    _TOPICS = (
        ("metformin", "egfr", "hba1c", "diabetes", "sglt2", "glp-1"),
        ("hypertension", "blood pressure", "ace", "arb", "amlodipine", "pregnancy"),
        ("malaria", "artemether", "lumefantrine", "primaquine", "g6pd", "artesunate"),
        ("antibiotic", "amoxicillin", "vancomycin", "mrsa", "intravenous", "pneumonia"),
    )

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * 384
        lower = text.lower()
        for axis, keywords in enumerate(self._TOPICS):
            vec[axis] = float(sum(1 for kw in keywords if kw in lower))
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[4] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class _BenchmarkFakeReranker:
    """Deterministic lexical-overlap reranker calibrated into (0.0, 1.0)."""

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        q_words = {w.strip("?.,") for w in query.lower().split() if len(w) > 3}
        scores: list[float] = []
        for passage in passages:
            p_lower = passage.lower()
            hits = sum(1 for w in q_words if w in p_lower)
            scores.append(0.85 if hits >= 2 else 0.12)
        return scores


def test_eval_metrics_math() -> None:
    """Verify IR and RAG metric formulas and edge cases."""
    assert recall_at_k(["a.md", "b.md"], ["b.md"], k=5) == pytest.approx(1.0)
    assert recall_at_k(["a.md", "b.md"], ["b.md"], k=1) == pytest.approx(0.0)
    assert recall_at_k(["a.md", "b.md"], ["a.md", "c.md"], k=5) == pytest.approx(0.5)
    assert recall_at_k(["a.md"], [], k=5) == pytest.approx(0.0)

    assert mean_reciprocal_rank(["x.md", "a.md", "b.md"], ["a.md"]) == pytest.approx(0.5)
    assert mean_reciprocal_rank(["x.md", "y.md"], ["a.md"]) == pytest.approx(0.0)

    # Ideal rank 1 hit -> nDCG@5 == 1.0 (even if duplicate filename appears later).
    assert ndcg_at_k(["a.md", "a.md", "b.md"], ["a.md"], k=5) == pytest.approx(1.0)
    # Single hit at rank 2 -> (1 / log2(3)) / (1 / log2(2))
    expected_ndcg = (1.0 / math.log2(3)) / (1.0 / math.log2(2))
    assert ndcg_at_k(["x.md", "a.md"], ["a.md"], k=5) == pytest.approx(expected_ndcg)
    assert ndcg_at_k(["x.md"], [], k=5) == pytest.approx(0.0)

    assert abstention_accuracy([True, False, True, False], [True, False, False, False]) == (
        pytest.approx(0.75)
    )
    assert abstention_accuracy([], []) == pytest.approx(0.0)

    assert percentile([], 95.0) == pytest.approx(0.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95.0) == pytest.approx(38.5)


def test_sample_dataset_schema_valid() -> None:
    """Verify eval/qa_dataset.json counts, fields, and corpus filename references."""
    corpus_dir = Path("eval/sample_corpus")
    dataset_path = Path("eval/qa_dataset.json")
    assert corpus_dir.is_dir()
    assert dataset_path.is_file()

    corpus_files = {p.name for p in corpus_dir.iterdir() if p.is_file()}
    assert len(corpus_files) >= 4

    items = json.loads(dataset_path.read_text(encoding="utf-8"))
    in_domain = [item for item in items if item["should_abstain"] is False]
    out_of_domain = [item for item in items if item["should_abstain"] is True]

    assert len(in_domain) >= 12
    assert len(out_of_domain) >= 4

    for item in items:
        assert isinstance(item["id"], str) and item["id"]
        assert isinstance(item["query"], str) and item["query"].strip()
        assert isinstance(item["expected_filenames"], list)
        assert isinstance(item["expected_keywords"], list)
        assert isinstance(item["should_abstain"], bool)
        if not item["should_abstain"]:
            assert len(item["expected_filenames"]) >= 1
            for fname in item["expected_filenames"]:
                assert fname in corpus_files
        else:
            assert item["expected_filenames"] == []


async def test_benchmark_runner_ablation_modes(
    db: Database,
    tmp_path: Path,
) -> None:
    """Verify run_benchmark evaluates all 3 modes and cleans up the eval tenant."""
    tenant_id = f"eval-fake-{uuid.uuid4().hex}"
    out_path = tmp_path / "results.json"

    results = await run_benchmark(
        db=db,
        embedder=_BenchmarkFakeEmbedder(),
        reranker=_BenchmarkFakeReranker(),
        corpus_dir=Path("eval/sample_corpus"),
        dataset_path=Path("eval/qa_dataset.json"),
        output_path=out_path,
        tenant_id=tenant_id,
        top_k=5,
    )

    assert out_path.is_file()
    for mode in ("dense", "hybrid", "hybrid_rerank"):
        assert mode in results["modes"]
        metrics = results["modes"][mode]
        assert 0.0 <= metrics["recall_at_5"] <= 1.0
        assert 0.0 <= metrics["mrr"] <= 1.0
        assert 0.0 <= metrics["ndcg_at_5"] <= 1.0
        assert metrics["p50_ms"] >= 0.0
        assert metrics["p95_ms"] >= metrics["p50_ms"]
        assert metrics["in_domain_queries"] == 12
        assert metrics["total_queries"] == 16

    assert results["modes"]["hybrid_rerank"]["abstention_accuracy"] >= 0.75
    assert "| hybrid_rerank |" in results["markdown_table"]

    async with db.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT COUNT(*) FROM documents WHERE tenant_id = %s",
                (tenant_id,),
            )
            assert (await cur.fetchone())[0] == 0


async def test_frontend_served_by_fastapi(db: Database) -> None:
    """Verify FastAPI serves frontend/index.html at / and static assets at /static."""
    app = create_app(
        db=db,
        embedder=_BenchmarkFakeEmbedder(),
        reranker=_BenchmarkFakeReranker(),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        index_resp = await client.get("/")
        assert index_resp.status_code == 200
        assert "text/html" in index_resp.headers["content-type"]
        assert NON_DIAGNOSTIC_DISCLAIMER in index_resp.text

        js_resp = await client.get("/static/app.js")
        assert js_resp.status_code == 200
        assert "/query/stream" in js_resp.text

        css_resp = await client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert ".disclaimer-bar" in css_resp.text


async def test_benchmark_real_models_smoke(
    db: Database,
    tmp_path: Path,
) -> None:
    """Run a 4-question benchmark slice using real LocalEmbedder and LocalCrossEncoderReranker."""
    full_dataset = json.loads(Path("eval/qa_dataset.json").read_text(encoding="utf-8"))
    in_domain = [item for item in full_dataset if not item["should_abstain"]][:2]
    out_of_domain = [item for item in full_dataset if item["should_abstain"]][:2]
    slice_path = tmp_path / "qa_slice.json"
    slice_path.write_text(json.dumps([*in_domain, *out_of_domain]), encoding="utf-8")

    tenant_id = f"eval-real-{uuid.uuid4().hex}"
    results = await run_benchmark(
        db=db,
        corpus_dir=Path("eval/sample_corpus"),
        dataset_path=slice_path,
        output_path=None,
        tenant_id=tenant_id,
        top_k=5,
    )

    hybrid_rerank = results["modes"]["hybrid_rerank"]
    assert hybrid_rerank["recall_at_5"] >= 0.5
    assert hybrid_rerank["abstention_accuracy"] >= 0.5

    async with db.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT COUNT(*) FROM documents WHERE tenant_id = %s",
                (tenant_id,),
            )
            assert (await cur.fetchone())[0] == 0
