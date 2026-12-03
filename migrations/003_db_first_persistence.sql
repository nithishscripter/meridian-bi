-- Meridian BI Migration 003: DB-First Workspace Persistence & Live Graph Versioning
--
-- Eliminates local YAML/JSON runtime storage by persisting all workspace state directly
-- in PostgreSQL 16 with mandatory ENABLE + FORCE ROW LEVEL SECURITY and WITH CHECK policies:
--   1. tenant_workspaces (workspace config, graph version, MDL version, calendar, PII policies)
--   2. schema_snapshots (versioned CanonicalSchemaIR + raw DDL snapshots)
--   3. workspace_relationship_edges (explicit, auto-active, pending, human-linked, role-playing, polymorphic)
--   4. workspace_semantic_objects (entities, segments, dimensions, metrics, golden_sqls, draft_suggested)
--   5. compiled_mdl_versions (Layer 3 compilation ledger + drift status)
--   6. business_summaries (LLM executive summary, table/column descriptions, suggested terms & drafts)

BEGIN;

-- ============================================================================
-- 1. Tenant Workspaces & Live Graph Versioning
-- ============================================================================
CREATE TABLE IF NOT EXISTS tenant_workspaces (
    tenant_id             UUID PRIMARY KEY REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    workspace_name        TEXT NOT NULL DEFAULT 'Default Workspace',
    dialect               TEXT NOT NULL DEFAULT 'postgres',
    isolation_mode        TEXT NOT NULL DEFAULT 'pooled_shared_db'
                          CHECK (isolation_mode IN ('pooled_shared_db', 'dedicated_db')),
    serving_mode          TEXT NOT NULL DEFAULT 'mdl_sqlglot'
                          CHECK (serving_mode IN ('mdl_sqlglot', 'cube_adapter')),
    tenant_graph_version  INT NOT NULL DEFAULT 1 CHECK (tenant_graph_version >= 1),
    mdl_version           INT NOT NULL DEFAULT 1 CHECK (mdl_version >= 1),
    schema_version        INT NOT NULL DEFAULT 1 CHECK (schema_version >= 1),
    fiscal_calendar_json  JSONB NOT NULL DEFAULT '{"fiscal_year_start_month":1,"week_start_day":"MONDAY","timezone":"UTC"}'::jsonb,
    pii_policies_json     JSONB NOT NULL DEFAULT '[]'::jsonb,
    raw_ddl_snapshot      TEXT NOT NULL DEFAULT '',
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE tenant_workspaces ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_workspaces FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_tenant_workspaces ON tenant_workspaces;
CREATE POLICY tenant_isolation_tenant_workspaces ON tenant_workspaces
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);


-- ============================================================================
-- 2. Versioned Schema IR & Raw DDL Snapshots
-- ============================================================================
CREATE TABLE IF NOT EXISTS schema_snapshots (
    snapshot_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id        UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    connection_id    TEXT NOT NULL DEFAULT 'default',
    schema_version   INT NOT NULL CHECK (schema_version >= 1),
    dialect          TEXT NOT NULL DEFAULT 'postgres',
    ingestion_mode   TEXT NOT NULL DEFAULT 'ddl_only'
                     CHECK (ingestion_mode IN ('live_db', 'ddl_only', 'hybrid')),
    schema_ir_json   JSONB NOT NULL,
    raw_ddl          TEXT NOT NULL DEFAULT '',
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant_id, connection_id, schema_version)
);

CREATE INDEX IF NOT EXISTS idx_schema_snapshots_tenant_latest
    ON schema_snapshots (tenant_id, schema_version DESC, created_at DESC);

ALTER TABLE schema_snapshots ENABLE ROW LEVEL SECURITY;
ALTER TABLE schema_snapshots FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_schema_snapshots ON schema_snapshots;
CREATE POLICY tenant_isolation_schema_snapshots ON schema_snapshots
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);


-- ============================================================================
-- 3. Workspace Relationship Edges (Canonical Graph Source of Truth)
-- ============================================================================
CREATE TABLE IF NOT EXISTS workspace_relationship_edges (
    edge_id             TEXT NOT NULL,
    tenant_id           UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    edge_name           TEXT NOT NULL,
    source_table        TEXT NOT NULL,
    target_table        TEXT NOT NULL,
    join_pairs_json     JSONB NOT NULL,
    cardinality         TEXT NOT NULL DEFAULT 'N:1'
                        CHECK (cardinality IN ('N:1', '1:1', '1:N', 'N:M')),
    role_alias          TEXT,
    predicate_clause    TEXT,
    source              TEXT NOT NULL
                        CHECK (source IN ('manual', 'explicit', 'log_mined', 'inferred', 'polymorphic')),
    confidence          REAL NOT NULL DEFAULT 0.0 CHECK (confidence >= 0.0 AND confidence <= 1.0),
    governance_state    TEXT NOT NULL DEFAULT 'pending_review'
                        CHECK (governance_state IN ('active', 'pending_review', 'rejected', 'disabled')),
    edge_weight         REAL NOT NULL DEFAULT 1.0 CHECK (edge_weight > 0.0),
    evidence_json       JSONB NOT NULL DEFAULT '{}'::jsonb,
    canonical_signature TEXT NOT NULL,
    approved_by         TEXT,
    approved_at         TIMESTAMPTZ,
    is_composite        BOOLEAN NOT NULL DEFAULT FALSE,
    is_polymorphic      BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, edge_id)
);

CREATE INDEX IF NOT EXISTS idx_ws_rel_edges_tenant_state
    ON workspace_relationship_edges (tenant_id, governance_state, source_table, target_table);
CREATE INDEX IF NOT EXISTS idx_ws_rel_edges_tenant_sig
    ON workspace_relationship_edges (tenant_id, canonical_signature);

ALTER TABLE workspace_relationship_edges ENABLE ROW LEVEL SECURITY;
ALTER TABLE workspace_relationship_edges FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_workspace_relationship_edges ON workspace_relationship_edges;
CREATE POLICY tenant_isolation_workspace_relationship_edges ON workspace_relationship_edges
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);


-- ============================================================================
-- 4. Workspace Semantic Objects (Layer 2 MDL + Draft Suggestions)
-- ============================================================================
CREATE TABLE IF NOT EXISTS workspace_semantic_objects (
    tenant_id       UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    object_kind     TEXT NOT NULL
                    CHECK (object_kind IN ('entity', 'segment', 'dimension', 'metric', 'golden_sql')),
    object_id       TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'active'
                    CHECK (status IN ('active', 'draft_suggested', 'needs_review_drift', 'dismissed')),
    spec_json       JSONB NOT NULL,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, object_kind, object_id)
);

CREATE INDEX IF NOT EXISTS idx_ws_sem_objects_tenant_status
    ON workspace_semantic_objects (tenant_id, object_kind, status);

ALTER TABLE workspace_semantic_objects ENABLE ROW LEVEL SECURITY;
ALTER TABLE workspace_semantic_objects FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_workspace_semantic_objects ON workspace_semantic_objects;
CREATE POLICY tenant_isolation_workspace_semantic_objects ON workspace_semantic_objects
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);


-- ============================================================================
-- 5. Compiled Layer 3 MDL Versions & Drift Ledger
-- ============================================================================
CREATE TABLE IF NOT EXISTS compiled_mdl_versions (
    tenant_id               UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    mdl_version             INT NOT NULL CHECK (mdl_version >= 1),
    graph_version           INT NOT NULL CHECK (graph_version >= 1),
    drift_flagged_ids_json  JSONB NOT NULL DEFAULT '[]'::jsonb,
    drift_report_json       JSONB,
    compiled_summary_json   JSONB NOT NULL DEFAULT '{}'::jsonb,
    compiled_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, mdl_version, graph_version)
);

ALTER TABLE compiled_mdl_versions ENABLE ROW LEVEL SECURITY;
ALTER TABLE compiled_mdl_versions FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_compiled_mdl_versions ON compiled_mdl_versions;
CREATE POLICY tenant_isolation_compiled_mdl_versions ON compiled_mdl_versions
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);


-- ============================================================================
-- 6. LLM-Generated & Human-Edited Business Summaries
-- ============================================================================
CREATE TABLE IF NOT EXISTS business_summaries (
    tenant_id                UUID PRIMARY KEY REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    executive_summary        TEXT NOT NULL DEFAULT '',
    domain_tags_json         JSONB NOT NULL DEFAULT '[]'::jsonb,
    table_descriptions_json  JSONB NOT NULL DEFAULT '{}'::jsonb,
    column_descriptions_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    suggested_terms_json     JSONB NOT NULL DEFAULT '[]'::jsonb,
    suggested_drafts_json    JSONB NOT NULL DEFAULT '[]'::jsonb,
    generation_mode          TEXT NOT NULL DEFAULT 'deterministic_fallback'
                             CHECK (generation_mode IN ('llm', 'deterministic_fallback', 'human_edited')),
    model_id                 TEXT NOT NULL DEFAULT '',
    updated_at               TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE business_summaries ENABLE ROW LEVEL SECURITY;
ALTER TABLE business_summaries FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_business_summaries ON business_summaries;
CREATE POLICY tenant_isolation_business_summaries ON business_summaries
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);

COMMIT;
