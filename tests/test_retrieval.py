"""Milestone 3 unit and integration tests for RRF fusion, reranking, and hybrid retrieval."""

import math
import uuid
from pathlib import Path

import pytest

from src.ingestion.pipeline import IngestionPipeline
from src.models import ChildCandidate
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import LocalCrossEncoderReranker
from src.retrieval.retriever import HybridRetriever
from src.storage.db import Database


class _KeywordEmbedder:
    """Deterministic 384-dim embedder encoding distinct topics on orthogonal axes."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        lower = text.lower()
        if "metformin" in lower or "renal" in lower or "egfr" in lower:
            vec[0] += 1.0
        if "amoxicillin" in lower or "penicillin" in lower or "allergy" in lower:
            vec[1] += 1.0
        if "guideline" in lower:
            vec[2] += 0.25
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[3] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)


class _SwapReranker:
    """Fake reranker that assigns a higher score to a target substring."""

    def __init__(self, boost_term: str) -> None:
        self.boost_term = boost_term.lower()

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        return [0.95 if self.boost_term in p.lower() else 0.40 for p in passages]


def _make_candidate(
    child_id: uuid.UUID,
    parent_id: uuid.UUID | None = None,
    source: str = "dense",
    score: float = 1.0,
    content: str = "passage",
) -> ChildCandidate:
    return ChildCandidate(
        child_id=child_id,
        parent_id=parent_id or uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename="sample.md",
        page_number=1,
        section_title=None,
        child_content=content,
        score=score,
        source=source,  # type: ignore[arg-type]
    )


def test_rrf_math_and_tie_breaking() -> None:
    """Verify exact 1/(60+rank) scoring, overlap boost, empty handling, and tie-breaking."""
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    assert reciprocal_rank_fusion([[_make_candidate(uuid.uuid4())]], top_n=0) == []

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], top_n=-1)

    cid_a = uuid.UUID("00000000-0000-0000-0000-00000000000a")
    cid_b = uuid.UUID("00000000-0000-0000-0000-00000000000b")
    cid_c = uuid.UUID("00000000-0000-0000-0000-00000000000c")

    cand_a = _make_candidate(cid_a, source="dense")
    cand_b = _make_candidate(cid_b, source="dense")
    cand_c = _make_candidate(cid_c, source="lexical")

    # cid_a appears at rank 1 in list 1 and rank 2 in list 2 -> boosted above single-list hits.
    # cid_b (rank 2 in list 1) and cid_c (rank 1 in list 2) have distinct scores:
    # cid_c = 1/61, cid_b = 1/62.
    fused = reciprocal_rank_fusion([[cand_a, cand_b], [cand_c, cand_a]], k=60, top_n=10)
    assert [c.child_id for c, _ in fused] == [cid_a, cid_c, cid_b]
    assert fused[0][1] == pytest.approx((1.0 / 61.0) + (1.0 / 62.0))
    assert fused[1][1] == pytest.approx(1.0 / 61.0)
    assert fused[2][1] == pytest.approx(1.0 / 62.0)

    # Exact tie at rank 1 across two separate lists -> deterministic sort by str(child_id).
    tie_high = uuid.UUID("ffffffff-ffff-ffff-ffff-ffffffffffff")
    tie_low = uuid.UUID("00000000-0000-0000-0000-000000000001")
    tied = reciprocal_rank_fusion(
        [[_make_candidate(tie_high)], [_make_candidate(tie_low)]],
        k=60,
        top_n=2,
    )
    assert [c.child_id for c, _ in tied] == [tie_low, tie_high]
    assert tied[0][1] == pytest.approx(tied[1][1])


async def test_dense_and_lexical_retrieval(
    db: Database,
    cleanup_documents: list[uuid.UUID],
    tmp_path: Path,
) -> None:
    """Verify lexical exact matching and dense cosine similarity ranking on clinical docs."""
    embedder = _KeywordEmbedder()
    pipeline = IngestionPipeline(db=db, embedder=embedder)
    tenant_id = f"tenant-dl-{uuid.uuid4().hex}"

    metformin_md = tmp_path / "metformin_renal.md"
    metformin_md.write_text(
        "# Metformin Dosing\n\n"
        "Metformin is contraindicated in severe renal impairment when eGFR falls below 30.",
        encoding="utf-8",
    )
    amox_md = tmp_path / "amoxicillin_allergy.md"
    amox_md.write_text(
        "# Antibiotic Precautions\n\n"
        "Avoid amoxicillin in patients with documented severe penicillin allergy or anaphylaxis.",
        encoding="utf-8",
    )

    res1 = await pipeline.ingest_file(metformin_md, tenant_id=tenant_id)
    res2 = await pipeline.ingest_file(amox_md, tenant_id=tenant_id)
    cleanup_documents.extend([res1.document_id, res2.document_id])

    retriever = HybridRetriever(db=db, embedder=embedder)

    lexical_res = await retriever.retrieve(
        "metformin", tenant_id=tenant_id, top_k=5, mode="lexical"
    )
    assert len(lexical_res.chunks) == 1
    assert lexical_res.chunks[0].filename == "metformin_renal.md"
    assert lexical_res.chunks[0].lexical_score is not None
    assert lexical_res.chunks[0].final_score > 0.0

    dense_res = await retriever.retrieve(
        "penicillin anaphylaxis risk", tenant_id=tenant_id, top_k=2, mode="dense"
    )
    assert len(dense_res.chunks) == 2
    assert dense_res.chunks[0].filename == "amoxicillin_allergy.md"
    assert dense_res.chunks[0].dense_score is not None
    assert dense_res.chunks[0].dense_score > (dense_res.chunks[1].dense_score or 0.0)


async def test_lexical_search_or_fallback_and_empty_tokens(
    db: Database,
    cleanup_documents: list[uuid.UUID],
    tmp_path: Path,
) -> None:
    """Verify lexical OR fallback recovers hits when a long query has an absent term."""
    embedder = _KeywordEmbedder()
    pipeline = IngestionPipeline(db=db, embedder=embedder)
    tenant_id = f"tenant-lex-or-{uuid.uuid4().hex}"

    doc_path = tmp_path / "metformin_threshold.md"
    doc_path.write_text(
        "# Metformin Threshold\n\n"
        "Metformin is contraindicated when estimated glomerular filtration rate falls below 30.",
        encoding="utf-8",
    )
    ingest_res = await pipeline.ingest_file(doc_path, tenant_id=tenant_id)
    cleanup_documents.append(ingest_res.document_id)

    retriever = HybridRetriever(db=db, embedder=embedder)

    # Contains "elderly" and "outpatients" which do NOT appear in doc_path,
    # so strict AND websearch_to_tsquery returns 0 rows and OR fallback must recover it.
    long_query = (
        "What is the contraindication threshold for metformin renal clearance "
        "in elderly outpatients?"
    )
    fallback_res = await retriever.retrieve(
        long_query,
        tenant_id=tenant_id,
        top_k=5,
        mode="lexical",
    )
    assert len(fallback_res.chunks) == 1
    assert fallback_res.chunks[0].filename == "metformin_threshold.md"
    assert (fallback_res.chunks[0].lexical_score or 0.0) > 0.0

    # Pure punctuation query has no alphanumeric tokens -> returns [] cleanly.
    empty_tok_res = await retriever.retrieve(
        "??? --- !!!",
        tenant_id=tenant_id,
        top_k=5,
        mode="lexical",
    )
    assert empty_tok_res.chunks == []


async def test_parent_deduplication_and_expansion(
    db: Database,
    cleanup_documents: list[uuid.UUID],
    tmp_path: Path,
) -> None:
    """Verify multiple matching children of one parent collapse to one full parent passage."""
    embedder = _KeywordEmbedder()
    pipeline = IngestionPipeline(db=db, embedder=embedder)
    tenant_id = f"tenant-dedup-{uuid.uuid4().hex}"

    # ~1050 chars fits in a single parent (1800) while splitting into 3 child chunks (450).
    long_section = (
        "# Metformin Renal Safety\n\n"
        + " ".join(["Metformin requires baseline renal function screening."] * 7)
        + "\n\n"
        + " ".join(["Discontinue metformin immediately if severe renal impairment occurs."] * 6)
        + "\n\n"
        + " ".join(["Monitor eGFR and metformin tolerance at each follow-up visit."] * 6)
    )
    doc_path = tmp_path / "single_parent_multi_child.md"
    doc_path.write_text(long_section, encoding="utf-8")

    ingest_res = await pipeline.ingest_file(doc_path, tenant_id=tenant_id)
    cleanup_documents.append(ingest_res.document_id)
    assert ingest_res.parent_count == 1
    assert ingest_res.child_count >= 2

    retriever = HybridRetriever(db=db, embedder=embedder)
    retrieval = await retriever.retrieve(
        "metformin renal",
        tenant_id=tenant_id,
        top_k=5,
        candidate_k=20,
        mode="hybrid",
    )

    assert len(retrieval.chunks) == 1
    winner = retrieval.chunks[0]
    assert len(winner.content) > len(winner.matched_child_content)
    assert "baseline renal function screening" in winner.content
    assert "each follow-up visit" in winner.content
    assert winner.rrf_score is not None


async def test_tenant_isolation_enforced(
    db: Database,
    cleanup_documents: list[uuid.UUID],
    tmp_path: Path,
) -> None:
    """Verify cross-tenant queries return 0 chunks across all 4 retrieval modes."""
    embedder = _KeywordEmbedder()
    pipeline = IngestionPipeline(db=db, embedder=embedder)

    doc_path = tmp_path / "hospital_a_guideline.md"
    doc_path.write_text(
        "# Anticoagulation Protocol\n\n"
        "Metformin and renal dose adjustments are documented for hospital_a patients.",
        encoding="utf-8",
    )
    ingest_res = await pipeline.ingest_file(doc_path, tenant_id="hospital_a")
    cleanup_documents.append(ingest_res.document_id)

    retriever = HybridRetriever(
        db=db,
        embedder=embedder,
        reranker=_SwapReranker(boost_term="metformin"),
    )

    for mode in ("dense", "lexical", "hybrid", "hybrid_rerank"):
        result = await retriever.retrieve(
            "metformin renal",
            tenant_id="hospital_b",
            top_k=5,
            mode=mode,  # type: ignore[arg-type]
        )
        assert result.chunks == []
        assert result.metadata.candidate_count == 0


async def test_hybrid_rerank_reorders_and_records_timings(
    db: Database,
    cleanup_documents: list[uuid.UUID],
    tmp_path: Path,
) -> None:
    """Verify hybrid_rerank reorders candidates by rerank_score and logs stage latencies."""
    embedder = _KeywordEmbedder()
    pipeline = IngestionPipeline(db=db, embedder=embedder)
    tenant_id = f"tenant-rerank-{uuid.uuid4().hex}"

    doc_a = tmp_path / "candidate_a.md"
    doc_a.write_text(
        "# Metformin Overview\n\n"
        "Metformin renal guideline summary for routine outpatient care.",
        encoding="utf-8",
    )
    doc_b = tmp_path / "candidate_b.md"
    doc_b.write_text(
        "# Acute Renal Failure\n\n"
        "Amoxicillin dosing note plus targeted lactic acidosis alert for metformin.",
        encoding="utf-8",
    )

    res_a = await pipeline.ingest_file(doc_a, tenant_id=tenant_id)
    res_b = await pipeline.ingest_file(doc_b, tenant_id=tenant_id)
    cleanup_documents.extend([res_a.document_id, res_b.document_id])

    # Without reranking, "metformin renal guideline" favors candidate_a in dense + lexical.
    base_retriever = HybridRetriever(db=db, embedder=embedder)
    hybrid_res = await base_retriever.retrieve(
        "metformin renal guideline", tenant_id=tenant_id, top_k=5, mode="hybrid"
    )
    assert [c.filename for c in hybrid_res.chunks] == ["candidate_a.md", "candidate_b.md"]

    # With reranker boosting "lactic acidosis", candidate_b must move to rank 1.
    rerank_retriever = HybridRetriever(
        db=db,
        embedder=embedder,
        reranker=_SwapReranker(boost_term="lactic acidosis"),
    )
    rerank_res = await rerank_retriever.retrieve(
        "metformin renal guideline",
        tenant_id=tenant_id,
        top_k=5,
        mode="hybrid_rerank",
    )
    assert [c.filename for c in rerank_res.chunks] == ["candidate_b.md", "candidate_a.md"]
    assert rerank_res.chunks[0].rerank_score == pytest.approx(0.95)
    assert rerank_res.chunks[0].final_score == pytest.approx(0.95)
    assert rerank_res.chunks[1].rerank_score == pytest.approx(0.40)

    meta = rerank_res.metadata
    assert meta.mode == "hybrid_rerank"
    assert meta.candidate_count == 2
    assert meta.embed_ms >= 0.0
    assert meta.dense_ms >= 0.0
    assert meta.lexical_ms >= 0.0
    assert meta.rerank_ms >= 0.0
    assert meta.total_ms >= 0.0


def test_local_cross_encoder_reranker_scores() -> None:
    """Verify real LocalCrossEncoderReranker returns calibrated (0, 1) scores."""
    reranker = LocalCrossEncoderReranker()
    assert reranker.score_pairs("metformin renal", []) == []

    query = "What is the contraindication for metformin in renal failure?"
    relevant = (
        "Metformin is contraindicated in patients with severe renal impairment "
        "(eGFR below 30 mL/min/1.73 m2) due to the risk of lactic acidosis."
    )
    irrelevant = (
        "Routine pediatric dental fluoride varnish application is recommended every six months."
    )

    scores = reranker.score_pairs(query, [relevant, irrelevant])
    assert len(scores) == 2
    relevant_score, irrelevant_score = scores
    assert 0.0 < relevant_score < 1.0
    assert 0.0 < irrelevant_score < 1.0
    assert relevant_score > irrelevant_score
