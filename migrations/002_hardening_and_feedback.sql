-- Meridian BI Hardening Migration 002:
--   1. Align serving_mode ('mdl_sqlglot' | 'cube_adapter') & active_reranker_profile_id on tenants
--   2. Align relationship_edges with canonical RelationshipEdge contract
--   3. Eliminate detached 'glossary' from semantic_objects
--   4. Create 5 tenant-isolated feedback flywheel & audit tables with mandatory RLS

BEGIN;

-- ============================================================================
-- 1. Align tenants serving_mode & reranker profile reference
-- ============================================================================
UPDATE tenants
SET serving_mode = 'mdl_sqlglot'
WHERE serving_mode = 'direct_sql';

ALTER TABLE tenants DROP CONSTRAINT IF EXISTS tenants_serving_mode_check;
ALTER TABLE tenants ALTER COLUMN serving_mode SET DEFAULT 'mdl_sqlglot';
ALTER TABLE tenants
    ADD CONSTRAINT tenants_serving_mode_check
    CHECK (serving_mode IN ('mdl_sqlglot', 'cube_adapter'));

ALTER TABLE tenants
    ADD COLUMN IF NOT EXISTS active_reranker_profile_id UUID REFERENCES model_profiles(profile_id);

-- ============================================================================
-- 2. Align relationship_edges with canonical RelationshipEdge contract
-- ============================================================================
ALTER TABLE relationship_edges DROP CONSTRAINT IF EXISTS relationship_edges_source_check;
ALTER TABLE relationship_edges
    ADD CONSTRAINT relationship_edges_source_check
    CHECK (source IN ('manual', 'explicit', 'log_mined', 'inferred', 'polymorphic'));

ALTER TABLE relationship_edges DROP CONSTRAINT IF EXISTS relationship_edges_status_check;
ALTER TABLE relationship_edges
    ADD CONSTRAINT relationship_edges_status_check
    CHECK (status IN ('active', 'pending_review', 'rejected', 'disabled'));

ALTER TABLE relationship_edges
    ADD COLUMN IF NOT EXISTS edge_name TEXT,
    ADD COLUMN IF NOT EXISTS join_pairs JSONB NOT NULL DEFAULT '[]'::jsonb,
    ADD COLUMN IF NOT EXISTS edge_weight REAL NOT NULL DEFAULT 1.0,
    ADD COLUMN IF NOT EXISTS canonical_signature TEXT,
    ADD COLUMN IF NOT EXISTS approved_by TEXT,
    ADD COLUMN IF NOT EXISTS approved_at TIMESTAMPTZ;

ALTER TABLE relationship_edges DROP CONSTRAINT IF EXISTS relationship_edges_edge_weight_check;
ALTER TABLE relationship_edges
    ADD CONSTRAINT relationship_edges_edge_weight_check
    CHECK (edge_weight > 0.0);

CREATE INDEX IF NOT EXISTS idx_rel_edges_tenant_sig
    ON relationship_edges (tenant_id, canonical_signature);

-- ============================================================================
-- 3. Remove detached 'glossary' from semantic_objects
-- ============================================================================
DELETE FROM semantic_objects WHERE object_type = 'glossary';

ALTER TABLE semantic_objects DROP CONSTRAINT IF EXISTS semantic_objects_object_type_check;
ALTER TABLE semantic_objects
    ADD CONSTRAINT semantic_objects_object_type_check
    CHECK (object_type IN ('entity', 'segment', 'dimension', 'metric', 'golden_sql'));

-- ============================================================================
-- 4. Feedback Flywheel & Execution Audit Tables (Strict Tenant RLS)
-- ============================================================================

CREATE TABLE IF NOT EXISTS feedback_events (
    event_id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    actor_id        TEXT NOT NULL,
    event_type      TEXT NOT NULL CHECK (event_type IN (
        'relation_approved',
        'relation_rejected',
        'relation_edited',
        'ambiguity_resolved',
        'chat_promoted_to_mdl',
        'chat_promoted_to_golden',
        'sql_repair_failure',
        'empty_result_diagnostic',
        'drift_resolved'
    )),
    target_kind     TEXT NOT NULL CHECK (target_kind IN (
        'relationship_edge',
        'metric',
        'segment',
        'dimension',
        'golden_sql',
        'ambiguity_prompt',
        'query_turn'
    )),
    target_id       TEXT NOT NULL,
    payload         JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_feedback_events_tenant_type
    ON feedback_events (tenant_id, event_type, created_at DESC);

ALTER TABLE feedback_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE feedback_events FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_feedback_events ON feedback_events;
CREATE POLICY tenant_isolation_feedback_events ON feedback_events
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);


CREATE TABLE IF NOT EXISTS rejected_relation_constraints (
    constraint_id       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id           UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    canonical_signature TEXT NOT NULL,
    source_table        TEXT NOT NULL,
    target_table        TEXT NOT NULL,
    join_pairs          JSONB NOT NULL,
    predicate_clause    TEXT,
    reason              TEXT NOT NULL DEFAULT '',
    rejected_by         TEXT NOT NULL,
    rejected_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant_id, canonical_signature)
);

CREATE INDEX IF NOT EXISTS idx_rejected_rel_tenant_tables
    ON rejected_relation_constraints (tenant_id, source_table, target_table);

ALTER TABLE rejected_relation_constraints ENABLE ROW LEVEL SECURITY;
ALTER TABLE rejected_relation_constraints FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_rejected_relation_constraints ON rejected_relation_constraints;
CREATE POLICY tenant_isolation_rejected_relation_constraints ON rejected_relation_constraints
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);


CREATE TABLE IF NOT EXISTS ambiguity_preference_stats (
    tenant_id           UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    ambiguity_key       TEXT NOT NULL,
    chosen_option_id    TEXT NOT NULL,
    selection_count     INT NOT NULL DEFAULT 1 CHECK (selection_count >= 1),
    last_selected_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    promoted_to_default BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (tenant_id, ambiguity_key, chosen_option_id)
);

CREATE INDEX IF NOT EXISTS idx_ambiguity_pref_tenant_key
    ON ambiguity_preference_stats (tenant_id, ambiguity_key, selection_count DESC);

ALTER TABLE ambiguity_preference_stats ENABLE ROW LEVEL SECURITY;
ALTER TABLE ambiguity_preference_stats FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_ambiguity_preference_stats ON ambiguity_preference_stats;
CREATE POLICY tenant_isolation_ambiguity_preference_stats ON ambiguity_preference_stats
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);


CREATE TABLE IF NOT EXISTS query_execution_audit (
    audit_id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id           UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    session_id          TEXT NOT NULL,
    question            TEXT NOT NULL,
    generated_sql       TEXT NOT NULL,
    execution_status    TEXT NOT NULL CHECK (execution_status IN (
        'ok',
        'empty_result',
        'gatekeeper_blocked',
        'sql_error'
    )),
    row_count           INT NOT NULL DEFAULT 0 CHECK (row_count >= 0),
    repair_attempts     INT NOT NULL DEFAULT 0 CHECK (repair_attempts >= 0),
    failure_category    TEXT,
    failure_detail      TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_query_exec_audit_tenant_status
    ON query_execution_audit (tenant_id, execution_status, created_at DESC);

ALTER TABLE query_execution_audit ENABLE ROW LEVEL SECURITY;
ALTER TABLE query_execution_audit FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_query_execution_audit ON query_execution_audit;
CREATE POLICY tenant_isolation_query_execution_audit ON query_execution_audit
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);


CREATE TABLE IF NOT EXISTS improvement_cards (
    card_id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id           UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    card_kind           TEXT NOT NULL CHECK (card_kind IN (
        'default_join_pin_suggestion',
        'enum_value_drift',
        'missing_join_edge',
        'fan_out_chasm_guard',
        'query_log_join_promotion',
        'schema_drift_repair'
    )),
    title               TEXT NOT NULL,
    description         TEXT NOT NULL,
    suggested_action    JSONB NOT NULL DEFAULT '{}'::jsonb,
    occurrence_count    INT NOT NULL DEFAULT 1 CHECK (occurrence_count >= 1),
    status              TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'accepted', 'dismissed')),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_improvement_cards_tenant_status
    ON improvement_cards (tenant_id, status, created_at DESC);

ALTER TABLE improvement_cards ENABLE ROW LEVEL SECURITY;
ALTER TABLE improvement_cards FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_improvement_cards ON improvement_cards;
CREATE POLICY tenant_isolation_improvement_cards ON improvement_cards
    USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid);

COMMIT;
