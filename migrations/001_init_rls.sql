-- =============================================================================
-- Meridian BI — Migration 001: Multi-Tenant Metadata, Model Registry,
-- Dimension-Safe Hybrid Retrieval, and Mandatory PostgreSQL Row-Level Security
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- -----------------------------------------------------------------------------
-- 1. Global Model Capability Registry (Model-Agnostic Runtime Plane)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS model_profiles (
    profile_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    role TEXT NOT NULL CHECK (role IN ('llm', 'embedding', 'reranker')),
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    endpoint_url TEXT,
    tier TEXT,
    context_window INT,
    effective_prompt_budget INT,
    reasoning_protocol TEXT,
    structured_output_mode TEXT,
    prefix_cache_strategy TEXT,
    embedding_dimensions INT,
    decoding_defaults JSONB NOT NULL DEFAULT '{}'::jsonb,
    probed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (role, provider, model_id)
);

-- -----------------------------------------------------------------------------
-- 2. Tenants Registry
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tenants (
    tenant_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    slug TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL,
    timezone TEXT NOT NULL DEFAULT 'UTC',
    fiscal_year_start_month SMALLINT NOT NULL DEFAULT 1 CHECK (fiscal_year_start_month BETWEEN 1 AND 12),
    week_start_day TEXT NOT NULL DEFAULT 'monday' CHECK (week_start_day IN ('monday', 'sunday', 'saturday')),
    serving_mode TEXT NOT NULL DEFAULT 'direct_sql' CHECK (serving_mode IN ('direct_sql', 'cube_adapter')),
    active_llm_profile_id UUID REFERENCES model_profiles(profile_id),
    active_embedding_profile_id UUID REFERENCES model_profiles(profile_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- -----------------------------------------------------------------------------
-- 3. Tenant Database Connections (Envelope-Encrypted Credentials Only)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tenant_connections (
    connection_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    dialect TEXT NOT NULL CHECK (
        dialect IN (
            'postgres', 'mysql', 'mariadb', 'oracle', 'mssql',
            'sqlite', 'snowflake', 'bigquery', 'clickhouse', 'duckdb'
        )
    ),
    kms_key_id TEXT NOT NULL,
    key_version INT NOT NULL DEFAULT 1,
    encrypted_dek BYTEA NOT NULL,
    ciphertext BYTEA NOT NULL,
    nonce BYTEA NOT NULL,
    auth_tag BYTEA NOT NULL,
    read_only_verified BOOLEAN NOT NULL DEFAULT FALSE,
    max_statement_timeout_ms INT NOT NULL DEFAULT 15000 CHECK (max_statement_timeout_ms <= 15000),
    is_pooled_database BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant_id, name)
);

-- -----------------------------------------------------------------------------
-- 4. Layer 1: Canonical Schema IR Snapshots & Incremental Drift History
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS schema_ir_snapshots (
    snapshot_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    connection_id UUID REFERENCES tenant_connections(connection_id) ON DELETE SET NULL,
    version INT NOT NULL,
    dialect TEXT NOT NULL,
    ir_json JSONB NOT NULL,
    table_fingerprints JSONB NOT NULL DEFAULT '{}'::jsonb,
    drift_report JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant_id, version)
);

-- -----------------------------------------------------------------------------
-- 5. Layer 1 + Layer 2: Relationship Edges (Inferred + Pinned/Disabled)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS relationship_edges (
    edge_id TEXT NOT NULL,
    tenant_id UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    from_table TEXT NOT NULL,
    from_cols TEXT[] NOT NULL,
    to_table TEXT NOT NULL,
    to_cols TEXT[] NOT NULL,
    cardinality TEXT NOT NULL CHECK (cardinality IN ('1:1', 'N:1', '1:N', 'M:N')),
    confidence REAL NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    source TEXT NOT NULL CHECK (source IN ('explicit_ddl', 'query_log', 'inferred_live', 'inferred_ddl', 'manual_override')),
    status TEXT NOT NULL DEFAULT 'pending_review' CHECK (status IN ('approved', 'pending_review', 'disabled')),
    is_pinned BOOLEAN NOT NULL DEFAULT FALSE,
    role_name TEXT,
    polymorphic_predicate TEXT,
    evidence_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, edge_id)
);

-- -----------------------------------------------------------------------------
-- 6. Layer 2: Composable Business Semantics (Entities, Segments, Metrics, Pins)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS semantic_objects (
    object_id TEXT NOT NULL,
    tenant_id UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    object_type TEXT NOT NULL CHECK (
        object_type IN ('entity', 'segment', 'dimension', 'metric', 'golden_sql', 'glossary')
    ),
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    spec_json JSONB NOT NULL,
    column_refs TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    join_pins TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'needs_review_drift', 'disabled')),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, object_id)
);

-- -----------------------------------------------------------------------------
-- 7. Layer 3: Dimension-Safe Semantic Embeddings + BM25 Lexical Index
--    Supports zero-downtime shadow re-indexing across arbitrary model dimensions.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS semantic_embeddings (
    embedding_row_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    object_id TEXT NOT NULL,
    object_type TEXT NOT NULL,
    embedding_model_id TEXT NOT NULL,
    dimensions INT NOT NULL CHECK (dimensions > 0),
    card_text TEXT NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', card_text)) STORED,
    embedding_vec halfvec,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant_id, object_id, embedding_model_id)
);

CREATE INDEX IF NOT EXISTS idx_semantic_embeddings_tsv
    ON semantic_embeddings USING GIN (tsv);

CREATE INDEX IF NOT EXISTS idx_semantic_embeddings_tenant_model_active
    ON semantic_embeddings (tenant_id, embedding_model_id, is_active);

-- Per-model partial HNSW indexes are created dynamically by EmbeddingIndexManager
-- upon registering a new (embedding_model_id, dimensions) pair, e.g.:
-- CREATE INDEX CONCURRENTLY idx_emb_bge_m3_1024
--   ON semantic_embeddings USING hnsw ((embedding_vec::halfvec(1024)) halfvec_cosine_ops)
--   WHERE embedding_model_id = 'BAAI/bge-m3' AND is_active = true;

-- -----------------------------------------------------------------------------
-- 8. Layer 3: Trigram Enum Value Grounding Index (pg_trgm)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS enum_value_index (
    enum_row_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    table_fqn TEXT NOT NULL,
    column_name TEXT NOT NULL,
    value_text TEXT NOT NULL,
    row_freq BIGINT NOT NULL DEFAULT 0,
    UNIQUE (tenant_id, table_fqn, column_name, value_text)
);

CREATE INDEX IF NOT EXISTS idx_enum_value_trgm
    ON enum_value_index USING GIN (value_text gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_enum_value_tenant_col
    ON enum_value_index (tenant_id, table_fqn, column_name);

-- =============================================================================
-- 9. MANDATORY POSTGRESQL ROW-LEVEL SECURITY (ENABLE + FORCE ON ALL TENANT TABLES)
-- =============================================================================

ALTER TABLE tenant_connections ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_connections FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_connections ON tenant_connections;
CREATE POLICY tenant_isolation_connections ON tenant_connections
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);

ALTER TABLE schema_ir_snapshots ENABLE ROW LEVEL SECURITY;
ALTER TABLE schema_ir_snapshots FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_snapshots ON schema_ir_snapshots;
CREATE POLICY tenant_isolation_snapshots ON schema_ir_snapshots
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);

ALTER TABLE relationship_edges ENABLE ROW LEVEL SECURITY;
ALTER TABLE relationship_edges FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_edges ON relationship_edges;
CREATE POLICY tenant_isolation_edges ON relationship_edges
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);

ALTER TABLE semantic_objects ENABLE ROW LEVEL SECURITY;
ALTER TABLE semantic_objects FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_semantic_objects ON semantic_objects;
CREATE POLICY tenant_isolation_semantic_objects ON semantic_objects
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);

ALTER TABLE semantic_embeddings ENABLE ROW LEVEL SECURITY;
ALTER TABLE semantic_embeddings FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_embeddings ON semantic_embeddings;
CREATE POLICY tenant_isolation_embeddings ON semantic_embeddings
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);

ALTER TABLE enum_value_index ENABLE ROW LEVEL SECURITY;
ALTER TABLE enum_value_index FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_enum_values ON enum_value_index;
CREATE POLICY tenant_isolation_enum_values ON enum_value_index
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);
