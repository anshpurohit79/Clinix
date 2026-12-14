CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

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
