"""Reproducible retrieval and RAG ablation benchmark runner."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from eval.metrics import (
    abstention_accuracy,
    mean_reciprocal_rank,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from src.config import Settings, get_settings
from src.generation.llm import LLMClientProtocol, OllamaLLMClient
from src.generation.service import RAGService
from src.generation.verifier import should_abstain
from src.ingestion.embedder import EmbedderProtocol, LocalEmbedder
from src.ingestion.pipeline import IngestionPipeline
from src.models import QueryRequest, RetrievalMode
from src.retrieval.reranker import LocalCrossEncoderReranker, RerankerProtocol
from src.retrieval.retriever import HybridRetriever
from src.storage.db import Database

_EVAL_MODES: tuple[RetrievalMode, ...] = ("dense", "hybrid", "hybrid_rerank")
_SUPPORTED_CORPUS_SUFFIXES = {".pdf", ".md", ".txt"}


def _format_markdown_table(
    mode_results: dict[str, dict[str, Any]],
    with_llm: bool,
) -> str:
    """Format ablation metrics into a clean Markdown table."""
    if with_llm:
        header = (
            "| Configuration | Recall@5 | MRR | nDCG@5 | Abstention Acc | "
            "Citation Faithfulness | p50 (ms) | p95 (ms) |\n"
            "|---|---|---|---|---|---|---|---|"
        )
    else:
        header = (
            "| Configuration | Recall@5 | MRR | nDCG@5 | Abstention Acc | "
            "p50 (ms) | p95 (ms) |\n"
            "|---|---|---|---|---|---|---|"
        )

    rows = [header]
    for mode in _EVAL_MODES:
        metrics = mode_results[mode]
        abst_acc = metrics["abstention_accuracy"]
        abst_str = f"{abst_acc:.3f}" if abst_acc is not None else "N/A"
        if with_llm:
            faith = metrics.get("citation_faithfulness")
            faith_str = f"{faith:.3f}" if faith is not None else "N/A"
            rows.append(
                f"| {mode} | {metrics['recall_at_5']:.3f} | {metrics['mrr']:.3f} | "
                f"{metrics['ndcg_at_5']:.3f} | {abst_str} | {faith_str} | "
                f"{metrics['p50_ms']:.1f} | {metrics['p95_ms']:.1f} |"
            )
        else:
            rows.append(
                f"| {mode} | {metrics['recall_at_5']:.3f} | {metrics['mrr']:.3f} | "
                f"{metrics['ndcg_at_5']:.3f} | {abst_str} | "
                f"{metrics['p50_ms']:.1f} | {metrics['p95_ms']:.1f} |"
            )
    return "\n".join(rows)


async def run_benchmark(
    db: Database | None = None,
    embedder: EmbedderProtocol | None = None,
    reranker: RerankerProtocol | None = None,
    corpus_dir: Path = Path("eval/sample_corpus"),
    dataset_path: Path = Path("eval/qa_dataset.json"),
    output_path: Path | None = Path("eval/results.json"),
    tenant_id: str = "eval_benchmark",
    top_k: int = 5,
    with_llm: bool = False,
    keep_data: bool = False,
    settings: Settings | None = None,
    llm_client: LLMClientProtocol | None = None,
) -> dict[str, Any]:
    """Ingest corpus, evaluate all ablation modes, print Markdown summary, and write JSON."""
    cfg = settings or get_settings()

    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    corpus_files = sorted(
        path
        for path in corpus_dir.iterdir()
        if path.is_file() and path.suffix.lower() in _SUPPORTED_CORPUS_SUFFIXES
    )
    if not corpus_files:
        raise ValueError(f"No .pdf/.md/.txt files found in corpus directory: {corpus_dir}")

    dataset: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not dataset:
        raise ValueError(f"Dataset is empty: {dataset_path}")

    owns_db = db is None
    database = db or Database(dsn=cfg.database_url)
    was_connected = database._pool is not None
    if not was_connected:
        await database.connect()

    active_embedder = embedder or LocalEmbedder(cfg.embedding_model)
    active_reranker = reranker or LocalCrossEncoderReranker(cfg.reranker_model)

    active_llm: LLMClientProtocol | None = None
    llm_healthy = False
    if with_llm:
        active_llm = llm_client or OllamaLLMClient(
            base_url=cfg.ollama_base_url,
            default_model=cfg.ollama_model,
        )
        llm_healthy = await active_llm.health_check()

    try:
        async with database.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant_id,))
            await conn.commit()

        pipeline = IngestionPipeline(db=database, embedder=active_embedder)
        ingestion_records: list[dict[str, Any]] = []
        for file_path in corpus_files:
            res = await pipeline.ingest_file(file_path, tenant_id=tenant_id)
            ingestion_records.append(res.model_dump(mode="json"))

        retriever = HybridRetriever(
            db=database,
            embedder=active_embedder,
            reranker=active_reranker,
        )
        rag_service = (
            RAGService(retriever=retriever, llm_client=active_llm, settings=cfg)
            if (with_llm and llm_healthy and active_llm is not None)
            else None
        )

        mode_results: dict[str, dict[str, Any]] = {}
        for mode in _EVAL_MODES:
            recalls: list[float] = []
            mrrs: list[float] = []
            ndcgs: list[float] = []
            latencies_ms: list[float] = []
            abst_preds: list[bool] = []
            abst_expected: list[bool] = []
            faithful_flags: list[bool] = []
            per_query: list[dict[str, Any]] = []

            for item in dataset:
                query = str(item["query"])
                expected_files = list(item.get("expected_filenames", []))
                expected_abstain = bool(item.get("should_abstain", False))

                retrieval = await retriever.retrieve(
                    query=query,
                    tenant_id=tenant_id,
                    top_k=top_k,
                    mode=mode,
                )
                abstained, abst_reason = should_abstain(
                    retrieval.chunks,
                    threshold=cfg.abstention_threshold,
                    mode=mode,
                )

                abst_preds.append(abstained)
                abst_expected.append(expected_abstain)
                retrieved_files = [chunk.filename for chunk in retrieval.chunks]

                query_entry: dict[str, Any] = {
                    "id": item.get("id"),
                    "query": query,
                    "should_abstain": expected_abstain,
                    "predicted_abstain": abstained,
                    "abstention_reason": abst_reason,
                    "retrieved_filenames": retrieved_files,
                    "latency_ms": round(retrieval.metadata.total_ms, 2),
                }

                if not expected_abstain:
                    r_score = recall_at_k(retrieved_files, expected_files, k=top_k)
                    m_score = mean_reciprocal_rank(retrieved_files, expected_files)
                    n_score = ndcg_at_k(retrieved_files, expected_files, k=top_k)
                    recalls.append(r_score)
                    mrrs.append(m_score)
                    ndcgs.append(n_score)
                    latencies_ms.append(retrieval.metadata.total_ms)
                    query_entry["recall_at_5"] = r_score
                    query_entry["mrr"] = m_score
                    query_entry["ndcg_at_5"] = n_score

                if rag_service is not None and not expected_abstain:
                    gen_res = await rag_service.answer(
                        QueryRequest(
                            query=query,
                            tenant_id=tenant_id,
                            top_k=top_k,
                            mode=mode,
                        )
                    )
                    if not gen_res.abstained:
                        is_faithful = (
                            len(gen_res.unverified_citations) == 0
                            and len(gen_res.citations) > 0
                        )
                        faithful_flags.append(is_faithful)
                        query_entry["citation_faithful"] = is_faithful

                per_query.append(query_entry)

            mode_summary: dict[str, Any] = {
                "recall_at_5": sum(recalls) / len(recalls) if recalls else 0.0,
                "mrr": sum(mrrs) / len(mrrs) if mrrs else 0.0,
                "ndcg_at_5": sum(ndcgs) / len(ndcgs) if ndcgs else 0.0,
                "abstention_accuracy": (
                    abstention_accuracy(abst_preds, abst_expected)
                    if mode == "hybrid_rerank"
                    else None
                ),
                "p50_ms": percentile(latencies_ms, 50.0),
                "p95_ms": percentile(latencies_ms, 95.0),
                "in_domain_queries": len(recalls),
                "total_queries": len(dataset),
                "queries": per_query,
            }
            if with_llm:
                mode_summary["citation_faithfulness"] = (
                    sum(faithful_flags) / len(faithful_flags)
                    if faithful_flags
                    else None
                )
            mode_results[mode] = mode_summary

        markdown_table = _format_markdown_table(
            mode_results,
            with_llm=bool(with_llm and llm_healthy),
        )
        results_payload: dict[str, Any] = {
            "corpus_dir": str(corpus_dir),
            "corpus_files": [p.name for p in corpus_files],
            "dataset_path": str(dataset_path),
            "dataset_size": len(dataset),
            "in_domain_count": sum(1 for item in dataset if not item.get("should_abstain")),
            "out_of_domain_count": sum(1 for item in dataset if item.get("should_abstain")),
            "top_k": top_k,
            "abstention_threshold": cfg.abstention_threshold,
            "with_llm": bool(with_llm and llm_healthy),
            "ingested": ingestion_records,
            "modes": mode_results,
            "markdown_table": markdown_table,
        }

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

        return results_payload
    finally:
        if not keep_data:
            async with database.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant_id,))
                await conn.commit()
        if owns_db and not was_connected:
            await database.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MedRAG Engine ablation benchmarks.")
    parser.add_argument("--corpus", type=Path, default=Path("eval/sample_corpus"))
    parser.add_argument("--dataset", type=Path, default=Path("eval/qa_dataset.json"))
    parser.add_argument("--output", type=Path, default=Path("eval/results.json"))
    parser.add_argument("--tenant-id", type=str, default="eval_benchmark")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--with-llm", action="store_true", default=False)
    parser.add_argument("--keep-data", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for python -m eval.benchmark."""
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    args = _parse_args()
    results = asyncio.run(
        run_benchmark(
            corpus_dir=args.corpus,
            dataset_path=args.dataset,
            output_path=args.output,
            tenant_id=args.tenant_id,
            top_k=args.top_k,
            with_llm=args.with_llm,
            keep_data=args.keep_data,
        )
    )
    print(results["markdown_table"])


if __name__ == "__main__":
    main()
