"""Milestone 2 unit and integration tests for parsing, chunking, embedding, and ingestion."""

import hashlib
import math
import uuid
from pathlib import Path

import psycopg
import pymupdf
import pytest

from src.ingestion.chunker import chunk_pages
from src.ingestion.embedder import LocalEmbedder
from src.ingestion.parser import compute_file_hash, parse_document
from src.ingestion.pipeline import IngestionPipeline
from src.models import ParsedPage
from src.storage.db import Database


class _FakeEmbedder:
    """Fast deterministic 384-dim embedder for pipeline integration tests."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        vectors: list[list[float]] = []
        for idx, _ in enumerate(texts):
            vec = [0.0] * self.dim
            vec[idx % self.dim] = 1.0
            vectors.append(vec)
        return vectors

    def embed_query(self, query: str) -> list[float]:
        vec = [0.0] * self.dim
        vec[0] = 1.0
        return vec


def _create_sample_medical_pdf(pdf_path: Path) -> Path:
    """Create a 2-page synthetic medical guideline PDF in tmp_path."""
    doc = pymupdf.open()
    rect = pymupdf.Rect(72, 72, 520, 720)

    page1 = doc.new_page()
    page1.insert_textbox(
        rect,
        (
            "Diabetes Management Guideline\n\n\n"
            "Metformin is first-line pharmacotherapy for type 2 diabetes mellitus.   \n"
            "Assess estimated glomerular filtration rate before initiating metformin therapy.\n\n"
            "Metformin is contraindicated in patients with severe renal impairment "
            "when eGFR falls below 30 mL/min/1.73m2 due to lactic acidosis risk."
        ),
    )

    page2 = doc.new_page()
    page2.insert_textbox(
        rect,
        (
            "Hypertension and Cardiovascular Protection\n\n"
            "ACE inhibitors or angiotensin receptor blockers are recommended for patients "
            "with diabetes and albuminuria to slow chronic kidney disease progression.\n\n"
            "Monitor serum potassium and creatinine within two to four weeks after initiation."
        ),
    )

    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_parse_pdf_and_markdown(tmp_path: Path) -> None:
    """Verify PDF/Markdown parsing, whitespace normalization, headings, and SHA-256 hashing."""
    pdf_path = _create_sample_medical_pdf(tmp_path / "clinical_guideline.pdf")
    pages = parse_document(pdf_path)

    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert pages[1].page_number == 2
    assert "\n\n\n" not in pages[0].text
    assert "\n\n" in pages[0].text
    assert "Metformin is contraindicated" in pages[0].text
    assert "ACE inhibitors" in pages[1].text

    digest_a = compute_file_hash(pdf_path)
    digest_b = compute_file_hash(pdf_path)
    expected_digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest().lower()
    assert digest_a == digest_b == expected_digest
    assert len(digest_a) == 64

    md_path = tmp_path / "renal_dosing.md"
    md_path.write_text(
        (
            "# Metformin Dosing\n\n"
            "Start at 500 mg once daily with meals.   \n\n\n"
            "## Renal Precautions\n\n"
            "Discontinue if eGFR drops below 30.\n"
        ),
        encoding="utf-8",
    )
    md_pages = parse_document(md_path)
    assert len(md_pages) == 2
    assert md_pages[0].page_number == 1
    assert md_pages[0].section_title == "Metformin Dosing"
    assert "Start at 500 mg once daily with meals." in md_pages[0].text
    assert md_pages[1].page_number == 1
    assert md_pages[1].section_title == "Renal Precautions"
    assert "Discontinue if eGFR drops below 30." in md_pages[1].text

    bad_ext = tmp_path / "unsupported.docx"
    bad_ext.write_text("unsupported", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_document(bad_ext)
    with pytest.raises(FileNotFoundError):
        parse_document(tmp_path / "missing.pdf")


def test_parent_child_chunking_invariants() -> None:
    """Verify chunk sizing, contiguous indexing, non-empty output, and overlap validation."""
    para_a = " ".join(["Metformin contraindications include severe renal impairment."] * 25)
    para_b = " ".join(["Monitor eGFR at least annually in patients on therapy."] * 25)
    pages = [
        ParsedPage(page_number=1, text=f"{para_a}\n\n{para_b}", section_title="Renal Safety"),
        ParsedPage(page_number=2, text=para_b, section_title="Monitoring"),
    ]

    chunked = chunk_pages(
        pages,
        parent_size=1200,
        parent_overlap=150,
        child_size=350,
        child_overlap=60,
    )

    assert len(chunked) >= 3
    for expected_parent_idx, (parent, children) in enumerate(chunked):
        assert parent.chunk_index == expected_parent_idx
        assert parent.content == parent.content.strip()
        assert len(parent.content) > 0
        assert len(parent.content) <= 1200
        assert parent.token_count == max(1, len(parent.content.split()))
        assert parent.page_number in {1, 2}
        assert len(children) >= 1

        for expected_child_idx, child in enumerate(children):
            assert child.chunk_index == expected_child_idx
            assert child.content == child.content.strip()
            assert 0 < len(child.content) <= 350

    with pytest.raises(ValueError):
        chunk_pages(pages, parent_size=500, parent_overlap=500)
    with pytest.raises(ValueError):
        chunk_pages(pages, child_size=200, child_overlap=250)


async def test_ingest_file_persists_atomically(
    db: Database,
    cleanup_documents: list[uuid.UUID],
    tmp_path: Path,
) -> None:
    """Verify end-to-end ingestion writes documents, parent/child chunks, vectors, and tsv."""
    pdf_path = _create_sample_medical_pdf(tmp_path / "ingest_test.pdf")
    pipeline = IngestionPipeline(db=db, embedder=_FakeEmbedder(dim=384))
    tenant_id = f"tenant-ingest-{uuid.uuid4().hex}"

    result = await pipeline.ingest_file(pdf_path, tenant_id=tenant_id)
    cleanup_documents.append(result.document_id)

    assert result.status == "indexed"
    assert result.filename == "ingest_test.pdf"
    assert result.parent_count >= 2
    assert result.child_count >= result.parent_count

    async with db.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT status, content_hash FROM documents WHERE id = %s",
                (result.document_id,),
            )
            doc_row = await cur.fetchone()
            assert doc_row == ("indexed", result.content_hash)

            await cur.execute(
                "SELECT COUNT(*) FROM parent_chunks WHERE document_id = %s",
                (result.document_id,),
            )
            assert (await cur.fetchone())[0] == result.parent_count

            await cur.execute(
                "SELECT COUNT(*) FROM child_chunks WHERE document_id = %s",
                (result.document_id,),
            )
            assert (await cur.fetchone())[0] == result.child_count

            await cur.execute(
                """
                SELECT embedding
                FROM child_chunks
                WHERE document_id = %s
                LIMIT 1
                """,
                (result.document_id,),
            )
            emb = (await cur.fetchone())[0]
            assert emb is not None
            assert emb.dimensions() == 384
            assert len(emb.to_list()) == 384

            await cur.execute(
                """
                SELECT COUNT(*)
                FROM child_chunks
                WHERE document_id = %s
                  AND tsv @@ to_tsquery('english', 'metformin & renal')
                """,
                (result.document_id,),
            )
            assert (await cur.fetchone())[0] >= 1


async def test_ingest_file_deduplicates_by_hash(
    db: Database,
    cleanup_documents: list[uuid.UUID],
    tmp_path: Path,
) -> None:
    """Verify duplicate files skip under the same tenant but index under a different tenant."""
    pdf_path = _create_sample_medical_pdf(tmp_path / "dedup_guideline.pdf")
    pipeline = IngestionPipeline(db=db, embedder=_FakeEmbedder(dim=384))
    tenant_a = f"tenant-a-{uuid.uuid4().hex}"
    tenant_b = f"tenant-b-{uuid.uuid4().hex}"

    first = await pipeline.ingest_file(pdf_path, tenant_id=tenant_a)
    cleanup_documents.append(first.document_id)
    assert first.status == "indexed"

    duplicate = await pipeline.ingest_file(pdf_path, tenant_id=tenant_a)
    assert duplicate.status == "skipped_duplicate"
    assert duplicate.document_id == first.document_id
    assert duplicate.parent_count == first.parent_count
    assert duplicate.child_count == first.child_count

    async with db.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT COUNT(*) FROM documents WHERE tenant_id = %s",
                (tenant_a,),
            )
            assert (await cur.fetchone())[0] == 1

    other_tenant = await pipeline.ingest_file(pdf_path, tenant_id=tenant_b)
    cleanup_documents.append(other_tenant.document_id)
    assert other_tenant.status == "indexed"
    assert other_tenant.document_id != first.document_id


async def test_atomic_rollback_on_failure(
    db: Database,
    tmp_path: Path,
) -> None:
    """Verify a mid-transaction DB failure rolls back documents and parent_chunks cleanly."""
    pdf_path = _create_sample_medical_pdf(tmp_path / "rollback.pdf")
    # Returning 10-dim embeddings causes child_chunks INSERT to fail against vector(384).
    failing_pipeline = IngestionPipeline(db=db, embedder=_FakeEmbedder(dim=10))
    tenant_id = f"tenant-rollback-{uuid.uuid4().hex}"
    expected_hash = compute_file_hash(pdf_path)

    with pytest.raises(psycopg.Error):
        await failing_pipeline.ingest_file(pdf_path, tenant_id=tenant_id)

    async with db.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT COUNT(*) FROM documents WHERE tenant_id = %s OR content_hash = %s",
                (tenant_id, expected_hash),
            )
            assert (await cur.fetchone())[0] == 0

            await cur.execute(
                "SELECT COUNT(*) FROM parent_chunks WHERE tenant_id = %s",
                (tenant_id,),
            )
            assert (await cur.fetchone())[0] == 0

            await cur.execute(
                "SELECT COUNT(*) FROM child_chunks WHERE tenant_id = %s",
                (tenant_id,),
            )
            assert (await cur.fetchone())[0] == 0


def test_local_bge_embedder_shape_and_norm() -> None:
    """Verify real LocalEmbedder (BAAI/bge-small-en-v1.5) outputs 384-dim unit vectors."""
    embedder = LocalEmbedder()
    assert embedder.embed_texts([]) == []

    doc_vecs = embedder.embed_texts(
        [
            "Metformin is contraindicated when eGFR is below 30 mL/min/1.73m2.",
            "ACE inhibitors reduce albuminuria progression in diabetic kidney disease.",
        ]
    )
    query_vec = embedder.embed_query("When is metformin contraindicated in renal disease?")

    assert len(doc_vecs) == 2
    for vec in [*doc_vecs, query_vec]:
        assert len(vec) == 384
        norm = math.sqrt(sum(x * x for x in vec))
        assert abs(norm - 1.0) < 1e-3
