# 04. Implementation Plan, Database Schema, Multi-Model Ops & Evaluation Harness

## 1. Phased Engineering Roadmap (Milestones M0–M5)

| Milestone | Duration | Core Deliverables | Exit Gate / Acceptance Criteria |
| :--- | :---: | :--- | :--- |
| **M0: Foundation, Security & Model Registry** | Weeks 1–2 | FastAPI scaffold, Docker Compose (Postgres 16 + `pgvector` + `pg_trgm`, Redis), RLS migrations, KMS envelope encryption (+ local dev AES provider), `ModelProfileResolver` + `EmbeddingProvider` interfaces & startup probe. | Cross-tenant RLS suite passes 100%; `ModelProfileResolver` auto-infers profiles for at least 2 distinct LLM providers + 2 embedding models. |
| **M1: Dual Ingestion, Drift Diff & PK/FK Engine** | Weeks 3–5 | `sqlglot` multi-dialect DDL parser, incremental catalog fingerprinting + budgeted `TABLESAMPLE` profiler, query-log join & metric miner, 4-stage PK/FK funnel (single + composite + polymorphic + role-playing), `rustworkx` pinned Steiner Tree engine. | PK/FK F1 `>= 0.92` (live DB, zero FKs) & `>= 0.85` (DDL-only); Steiner Tree P99 `< 2ms` on 1,000-table graphs; incremental drift diff flags renamed columns accurately. |
| **M2: Composable Business Semantics & Hybrid Retrieval** | Weeks 6–7 | Layer 2 Composable MDL (`entities`, `segments`, `dimensions` with `join_pins`, base & composed `metrics`), visual/NL draft compiler, drift impact checker, dimension-safe `pgvector` + BM25 + `pg_trgm` + optional reranker, Fiscal Calendar Resolver, Pre-LLM Ambiguity Gate. | Re-syncing Layer 1 preserves 100% of Layer 2; zero-downtime embedding model migration test passes; Ambiguity Gate catches 100% of synthetic colliding-metric & role-playing join cases. |
| **M3: Adaptive Runtime, AST Guardrails & Multi-Turn** | Weeks 8–10 | Adaptive M-Schema Context Packer (budgeted per `ModelCapabilityProfile`), Semantic/AST Query Cache (Redis), Conversation State Ledger, 6-check `sqlglot` AST Gatekeeper, dialect cost dry-runs, surgical repair loop, empty-result diagnostics. | Execution Accuracy `>= 88%` single-turn and `>= 84%` multi-turn on baseline floor model (`gemma-4-26B-A4B-it`) AND verified on a second model family; 0% RLS/PII leaks; Fan-Out Slippage `< 1.0%`. |
| **M4: Optional Cube Core Serving Adapter** | Weeks 11–12 | Deterministic MDL-to-Cube compiler (`cubes/*.yml`, `views/*.yml`), Cube SQL API execution routing, multi-fact symmetric aggregate verification. | Multi-fact chasm queries achieve 100% accuracy in `cube_adapter` mode with sub-second cached response times. |
| **M5: Hardening, Cross-Model Eval CI & Launch** | Weeks 13–14 | Automated 3-tier cross-model evaluation CI gate, Tenant Semantic Builder UI (1-click edge approval, visual segment/metric builder, Save-from-Chat promotion), observability & load tests. | P95 latency `< 3.8s` on cache-miss and `< 80ms` on semantic cache-hit at 30 concurrent users per single-GPU vLLM replica. |

---

## 2. PostgreSQL 16 Metadata, Model Registry & Dimension-Safe Vector Schema

All tenant tables enforce PostgreSQL Row-Level Security bound to `app.current_tenant_id` inside every FastAPI transaction middleware.

```sql
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- 1. Global / Tenant-Configurable LLM & Embedding Model Registry
CREATE TABLE model_profiles (
    profile_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_kind TEXT NOT NULL CHECK (model_kind IN ('llm', 'embedding', 'reranker')),
    provider TEXT NOT NULL,                 -- 'vllm', 'sglang', 'ollama', 'gemini', 'openai', 'anthropic', 'tei'
    model_name TEXT NOT NULL,               -- e.g. 'google/gemma-4-26B-A4B-it', 'BAAI/bge-m3'
    endpoint_url TEXT,
    inferred_tier TEXT,                     -- 'compact_floor', 'mid_weight', 'frontier_cloud' (for llm)
    inferred_capabilities JSONB NOT NULL,   -- {max_prompt_tokens, reasoning_protocol, structured_output_mode, embedding_dim, ...}
    last_probed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (provider, model_name)
);

-- 2. Tenants & Encrypted Connections
CREATE TABLE tenants (
    tenant_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    slug TEXT UNIQUE NOT NULL,
    serving_mode TEXT NOT NULL DEFAULT 'mdl_sqlglot'
        CHECK (serving_mode IN ('mdl_sqlglot', 'cube_adapter')),
    active_llm_profile_id UUID REFERENCES model_profiles(profile_id),
    active_embedding_profile_id UUID REFERENCES model_profiles(profile_id),
    active_reranker_profile_id UUID REFERENCES model_profiles(profile_id),
    calendar_config JSONB NOT NULL DEFAULT '{"timezone":"UTC","fiscal_year_start_month":1,"week_start_day":"monday"}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE tenant_connections (
    connection_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    dialect TEXT NOT NULL,
    isolation_mode TEXT NOT NULL CHECK (isolation_mode IN ('isolated_db', 'pooled_shared_db')),
    rls_discriminator_col TEXT,
    rls_discriminator_val TEXT,
    encrypted_dsn BYTEA NOT NULL,
    wrapped_dek BYTEA NOT NULL,
    kms_key_id TEXT NOT NULL,
    max_scan_bytes BIGINT NOT NULL DEFAULT 2147483648,
    statement_timeout_ms INT NOT NULL DEFAULT 15000,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 3. Layer 1 Snapshots, Incremental Fingerprints & Relationship Edges
CREATE TABLE schema_ir_snapshots (
    snapshot_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    source_mode TEXT NOT NULL CHECK (source_mode IN ('live_db', 'ddl_only')),
    table_fingerprints JSONB NOT NULL DEFAULT '{}', -- {"public.orders": "sha256:..."} for incremental sync
    ir_payload JSONB NOT NULL,
    compiled_version INT NOT NULL DEFAULT 1,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE relationship_edges (
    edge_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    edge_name TEXT NOT NULL,
    src_table TEXT NOT NULL,
    dst_table TEXT NOT NULL,
    join_pairs JSONB NOT NULL,
    predicate_clause TEXT,
    role_alias TEXT,
    cardinality TEXT NOT NULL CHECK (cardinality IN ('1:1', 'N:1', '1:N')),
    source TEXT NOT NULL CHECK (source IN ('manual', 'explicit', 'log_mined', 'inferred', 'polymorphic')),
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    status TEXT NOT NULL CHECK (status IN ('active', 'pending_review', 'disabled')),
    edge_weight REAL NOT NULL DEFAULT 0.5,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 4. Layer 2 Composable Business Semantics (Entities, Segments, Join-Pinned Dimensions, Metrics)
CREATE TABLE semantic_objects (
    object_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    object_kind TEXT NOT NULL CHECK (object_kind IN ('entity', 'segment', 'dimension', 'metric', 'golden_sql')),
    object_key TEXT NOT NULL,
    display_name TEXT NOT NULL,
    synonyms TEXT[] NOT NULL DEFAULT '{}',
    spec_payload JSONB NOT NULL,            -- sql_expr, apply_segments, composed_from, format
    column_refs TEXT[] NOT NULL DEFAULT '{}',
    join_pins TEXT[] NOT NULL DEFAULT '{}', -- explicit edge_names pinned by this business concept
    drift_status TEXT NOT NULL DEFAULT 'healthy'
        CHECK (drift_status IN ('healthy', 'needs_review_drift', 'disabled')),
    updated_by TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, object_kind, object_key)
);

-- 5. Dimension-Safe, Model-Versioned Embeddings & Enum Grounding Index
CREATE TABLE semantic_embeddings (
    item_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    embedding_profile_id UUID NOT NULL REFERENCES model_profiles(profile_id),
    embedding_dim INT NOT NULL,
    item_type TEXT NOT NULL CHECK (item_type IN ('table', 'column', 'entity', 'segment', 'dimension', 'metric', 'golden_sql')),
    item_key TEXT NOT NULL,
    content_text TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}',
    embedding vector NOT NULL,              -- Unconstrained base dim; indexed via per-model partial halfvec HNSW
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content_text)) STORED
);

-- Example per-model partial HNSW indexes created dynamically by EmbeddingIndexManager:
-- CREATE INDEX idx_sem_emb_bgem3 ON semantic_embeddings
--   USING hnsw ((embedding::halfvec(1024)) halfvec_cosine_ops)
--   WHERE embedding_dim = 1024;
-- CREATE INDEX idx_sem_emb_768 ON semantic_embeddings
--   USING hnsw ((embedding::halfvec(768)) halfvec_cosine_ops)
--   WHERE embedding_dim = 768;

CREATE INDEX idx_sem_emb_tsv ON semantic_embeddings USING GIN (tsv);
CREATE INDEX idx_sem_emb_tenant_profile ON semantic_embeddings (tenant_id, embedding_profile_id, item_type);

CREATE TABLE enum_value_index (
    enum_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    table_fqn TEXT NOT NULL,
    column_name TEXT NOT NULL,
    canonical_value TEXT NOT NULL,
    alias_text TEXT NOT NULL,
    frequency REAL NOT NULL DEFAULT 0.0
);

CREATE INDEX idx_enum_trgm ON enum_value_index USING GIN (alias_text gin_trgm_ops);
CREATE INDEX idx_enum_tenant ON enum_value_index (tenant_id);

-- 6. Mandatory Row-Level Security on All Tenant Tables
DO $$
DECLARE tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'tenant_connections', 'schema_ir_snapshots', 'relationship_edges',
        'semantic_objects', 'semantic_embeddings', 'enum_value_index'
    ] LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY;', tbl);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY;', tbl);
        EXECUTE format(
            'CREATE POLICY tenant_isolation_%I ON %I USING (tenant_id = current_setting(''app.current_tenant_id'', true)::uuid);',
            tbl, tbl
        );
    END LOOP;
END $$;
```

---

## 3. FastAPI Service Contracts

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/v1/models/register` | `POST` | Registers an LLM, embedding, or reranker provider; runs `ModelProfileResolver` metadata discovery / probe to auto-infer runtime parameters. |
| `/v1/tenants/{id}/ingest/live` | `POST` | Runs incremental catalog diffing, budgeted `TABLESAMPLE` profiling, query-log join & metric mining, PK/FK scoring, and drift impact checks. |
| `/v1/tenants/{id}/ingest/ddl` | `POST` | Parses uploaded multi-dialect `.sql` DDL files via `sqlglot` into Canonical IR and runs DDL-mode PK/FK inference. |
| `/v1/tenants/{id}/relationships` | `GET / PATCH` | Lists `active` and `pending_review` edges; supports 1-click approve, disable, or manual composite/polymorphic edge creation. |
| `/v1/tenants/{id}/semantics` | `GET / PUT / POST` | CRUD for composable `entities`, `segments`, join-pinned `dimensions`, and `metrics`; includes `/semantics/draft-from-nl` and `/semantics/reindex-embeddings` (zero-downtime swap). |
| `/v1/tenants/{id}/query` | `POST` | Runs the Online Plane (Semantic Cache -> State Ledger -> Hybrid Retrieval + Reranker -> Ambiguity Gate -> Pinned Steiner Tree -> Adaptive M-Schema -> LLM Gateway -> `sqlglot` AST Gate -> Cost Dry-Run -> Execution + Empty-Result Diagnostics). |
| `/v1/tenants/{id}/query/{query_id}/promote` | `POST` | One-click promotion of a verified answer into either a reusable Layer 2 Metric/Segment (auto-extracting columns & join pins) or Golden SQL. |

---

## 4. Multi-Provider LLM & Embedding Serving Reference

Meridian BI runs cleanly against local open-weight serving or cloud APIs—the exact same codebase switches models via configuration alone.

### 4.1 Local Baseline Option: vLLM (`google/gemma-4-26B-A4B-it`) + TEI (`BAAI/bge-m3`)
```bash
# LLM (Compact MoE Floor — 1x 80GB GPU BF16, or 24-48GB GPU FP8/AWQ)
vllm serve google/gemma-4-26B-A4B-it \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --enable-prefix-caching \
  --enable-reasoning \
  --reasoning-parser gemma4 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 64 \
  --port 8001

# Self-Hosted Embedding Service (HuggingFace TEI, ~1.2 GB VRAM or CPU)
text-embeddings-router --model-id BAAI/bge-m3 --port 8002
```
- **Why `--max-model-len 32768` instead of `262144`?** Because adaptive M-Schema stays `<= 6K` tokens, capping KV allocation frees VRAM for higher concurrency and Automatic Prefix Caching retention.

### 4.2 Alternative Configurations (Zero Code Changes)
- **Alternative Open-Weight LLMs:** Point `provider: "vllm"` or `"ollama"` at `Qwen/Qwen3-32B` (`<think>` auto-inferred, 5K prompt cap) or `meta-llama/Llama-3.3-70B-Instruct` (JSON `"plan"` fallback auto-inferred).
- **Cloud API Mode:** Point `provider: "gemini"`, `"anthropic"`, or `"openai"` at managed endpoints; `ModelProfileResolver` automatically binds native `response_schema`, native thinking/reasoning parameters, and provider prompt caching, paired with `gemini-embedding-001` or `text-embedding-3-small`.

---

## 5. Three-Tier Cross-Model Evaluation Harness & SLOs

Every prompt, compiler, or model-profile update runs through `eval/run_suite.py --llm-profile <id> --embedding-profile <id>`:

1. **Tier 1 — Deterministic Engine Unit Suite (Zero LLM Cost, Every PR):** PK/FK precision/recall across 12 messy schemas, pinned Steiner Tree routing, composable metric/segment expansion, Ambiguity Gate precision, schema-drift impact detection, and 100 adversarial `sqlglot` security/fan-out fuzz tests.
2. **Tier 2 — Cross-Model & Cross-Dialect Execution Benchmark (Nightly & Pre-Release):** 300 curated multi-turn BI tasks (BIRD-SQL enterprise schemas + fiscal calendars, role-playing join pins, polymorphic joins, multi-turn refinements) executed against real Postgres/DuckDB/Snowflake emulators, measuring result-set equivalence (`epsilon = 1e-4`) across both the **compact floor model (`gemma-4-26B-A4B-it`)** and any secondary target model.
3. **Tier 3 — Per-Tenant Shadow MDL & Embedding Cutover Gate:** Before publishing Layer 2 semantic edits or flipping `active_embedding_profile_id`, replays the tenant's Golden SQL catalog in dry-run mode to confirm zero regressions.

### Production Target SLOs (Enforced Even on Compact Floor Models)

| Metric | Target SLO (Floor Model) | Target SLO (Mid / Frontier) | Measurement |
| :--- | :---: | :---: | :--- |
| **PK/FK Inference F1 (Live DB, Zero FKs)** | **`>= 0.92`** | **`>= 0.92`** | Tier 1 Deterministic Benchmark |
| **Pinned Steiner Tree Join Exact Match** | **`>= 0.98`** | **`>= 0.98`** | Tier 1 Graph Solver Suite |
| **Retrieval Recall@8 (Active Embedding + BM25)** | **`>= 0.96`** | **`>= 0.96`** | Tier 1/2 Hybrid Retrieval Eval |
| **Execution Accuracy (EX) — Single Turn** | **`>= 88%`** | **`>= 92%`** | Tier 2 Result-Set Equivalence |
| **Execution Accuracy (EX) — Multi-Turn Follow-Up** | **`>= 84%`** | **`>= 89%`** | Tier 2 2-to-4 Turn Conversations |
| **Ambiguity Gate Precision** | **`>= 95%`** | **`>= 95%`** | Tier 1/2 Disambiguation Benchmark |
| **Fan-Out / Chasm Trap Slippage Rate** | **`< 1.0%`** | **`< 0.5%`** | Static AST + Execution Audit |
| **Cross-Tenant RLS / PII Breach Rate** | **`0.0%`** | **`0.0%`** | Adversarial Security Suite |
| **End-to-End Latency (P95 Cache Miss / Hit)** | **`<= 3.8s / <= 80ms`** | **`<= 4.5s / <= 80ms`** | Production Pipeline Telemetry |
