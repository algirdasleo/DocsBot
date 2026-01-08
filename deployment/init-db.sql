CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_hashes (
    doc_hash CHAR(64) PRIMARY KEY,
    doc_uuid UUID NOT NULL,
    collection_name VARCHAR(255) NOT NULL,
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS langchain_pg_collection (
    uuid UUID PRIMARY KEY,
    name character varying NOT NULL,
    cmetadata json
);

CREATE TABLE IF NOT EXISTS langchain_pg_embedding (
    id character varying NOT NULL,
    collection_id uuid,
    embedding vector,
    document character varying,
    cmetadata jsonb
);

ALTER TABLE langchain_pg_embedding
    ADD CONSTRAINT langchain_pg_embedding_pkey PRIMARY KEY (id);

ALTER TABLE langchain_pg_embedding
    ADD CONSTRAINT langchain_pg_embedding_collection_id_fkey FOREIGN KEY (collection_id) REFERENCES langchain_pg_collection(uuid) ON DELETE CASCADE;

CREATE INDEX ix_cmetadata_gin ON langchain_pg_embedding USING gin (cmetadata jsonb_path_ops);


-- HNSW vector index for similarity search
CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw
ON langchain_pg_embedding
USING hnsw (embedding vector_cosine_ops)
WITH (m=16, ef_construction=200);
