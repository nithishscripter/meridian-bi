# PROGRESS.md — Meridian BI Milestone & Agent Progression Tracker

> **MANDATORY AGENT RULE (Enforced by `AGENTS.md` §5):**
> Every coding agent (including **Hydrogen in Antigravity**) MUST read this file before starting work and MUST update the relevant task status, file references, verification command output, and append a concise entry to the **Agent Handoff Log** immediately upon completing each task or milestone. Never mark a task `[x] DONE` until its verification test command passes.

---

## Status Legend
- `[x]` **DONE** — Implemented, verified with passing automated tests, ready for downstream milestones.
- `[~]` **IN_PROGRESS** — Actively being implemented in the current session.
- `[ ]` **TODO** — Not started yet.
- `[!]` **BLOCKED** — Waiting on external dependency, credentials, or architectural decision.

---

## Overall Milestone Summary

| Milestone | Scope | Owner Strategy | Status | Verification Gate |
| :--- | :--- | :--- | :---: | :--- |
| **M0** | Foundation, Docker Compose (Postgres 16 + `pgvector` + `pg_trgm` + Redis), `FORCE RLS` Migrations, Envelope Encryption KMS Vault, Tenant Cache Isolation, `ModelProfileResolver` + `EmbeddingProvider`, FastAPI RLS Middleware | **Completed (Architect Core)** | **`[x] DONE`** | `python3 -m unittest discover -s tests/integration/rls -v` (5/5 PASS) |
| **M1** | **Universal RDBMS Deterministic Core:** 10-Dialect Registry (PostgreSQL, MySQL, MariaDB, Oracle, MSSQL/T-SQL, SQLite, Snowflake, BigQuery, ClickHouse, DuckDB), Dual Ingestion (`sqlglot` + fallback), Budgeted `TABLESAMPLE` Profiler, Canonical Schema IR, Incremental Drift Diff Engine, 4-Stage PK/FK Funnel (Composite + Role-Playing + Polymorphic + Bloom IND + Anti-Triviality), Pinned Weighted Steiner Tree Join Graph & Chasm Detector | **Completed (Architect Core)** | **`[x] DONE`** | `python3 -m unittest discover -s tests/unit/deterministic -v` (12/12 PASS incl. live SQLite3) |
| **M2** | Composable Business Semantics (`entities`, `segments`, join-pinned `dimensions`, recursively composed `metrics` with cycle & drift guards), Zero-YAML `SaveFromChatExtractor` & `NLDraftCompiler`, Dimension-Safe Hybrid Retrieval (`halfvec` Shadow Re-Index 768d→1024d + BM25 + Trigram Enum Grounding + Outage Fallback), Deterministic `FiscalCalendarResolver` (10 dialects), Pre-LLM `AmbiguityGate` | **Completed (Architect Core)** | **`[x] DONE`** | `python3 -m unittest discover -s tests/unit/semantics -v` (6/6 PASS) + E2E Regression (2/2 PASS) |
| **M3** | Adaptive M-Schema Context Packer, Semantic/AST Query Cache (Redis), Multi-Turn Conversation State Ledger, Model-Agnostic LLM Gateway, 6-Check `sqlglot` AST Gatekeeper, Dialect Cost Dry-Runs, Surgical Repair Loop & Empty-Result Diagnostics | **Hydrogen (Antigravity)** | **`[x] DONE`** | `python3 -m unittest discover -s tests/unit/guardrails -v` (4/4) + `tests/integration/pipeline` (1/1) |
| **M4** | Optional Cube Core Serving Adapter (MDL-to-Cube YAML Compiler + Cube SQL API Routing + Multi-Fact Symmetric Aggregates) | **Hydrogen (Antigravity)** | **`[x] DONE`** | `python3 -m unittest discover -s tests/integration/cube_adapter -v` (1/1 PASS) |
| **M5** | Cross-Model 3-Tier Evaluation Harness (`eval/run_suite.py`), Tenant Modeling UI (1-click edge approval, composable metric builder, Save-from-Chat), Load & SLO Verification | **Hydrogen (Antigravity)** | **`[x] DONE`** | `python3 eval/run_suite.py --tier all` + `eval/benchmark_slo.py` + `tests` (**34/34 PASS**) |

---

## Detailed Task Breakdown

### Milestone 0 — Foundation, Multi-Tenant RLS & Model Registry *(COMPLETED)*
- [x] **M0.1** Created `docker-compose.yml` (PostgreSQL 16 `pgvector/pgvector:pg16`, Redis 7, plus optional `local-embeddings` TEI & `local-llm` vLLM profiles).
- [x] **M0.2** Created production PostgreSQL 16 migration `migrations/001_init_rls.sql` with `model_profiles`, `tenants`, `tenant_connections`, `schema_ir_snapshots`, `relationship_edges`, `semantic_objects`, dimension-safe `halfvec` `semantic_embeddings`, `enum_value_index`, and mandatory `ENABLE` + `FORCE ROW LEVEL SECURITY` policies on every tenant table.
- [x] **M0.3** Built FastAPI app shell & `X-Tenant-ID` transaction RLS middleware (`meridian_bi/api/app.py`, `meridian_bi/security/isolation.py`) plus `MeridianServiceController` for zero-dependency testing.
- [x] **M0.4** Implemented per-tenant Envelope Encryption Credential Vault (`meridian_bi/security/vault.py`: `KMSProvider`, `LocalDevEnvelopeKMS`, AAD tenant binding, AES-256-GCM with authenticated EtM-SHA256 stdlib fallback, `RedactedSecret`, strict read-only DSN validation across all 10 RDBMS dialects).
- [x] **M0.5** Implemented dynamic `ModelProfileResolver` (Gemma 4 26B-A4B floor, Gemini, DeepSeek R1, Qwen3, OpenAI GPT/o3, Anthropic Claude, Llama/Mistral, plus 1-time capability probe for unknown models) and pluggable dimension-safe `EmbeddingProvider` + `EMBEDDING_MODEL_CATALOG` (`meridian_bi/models/registry.py`).
- [x] **M0.6** Verified `tests/integration/rls/test_m0_security_and_models.py` (5/5 PASS: RLS migration audit, vault tamper & cross-tenant AAD rejection, `t:{tenant_id}:*` cache isolation, model capability inference).

### Milestone 1 — Universal RDBMS Ingestion, Drift Diff, PK/FK Inference & Pinned Steiner Tree *(COMPLETED)*
- [x] **M1.1** Canonical Schema IR dataclasses (`CanonicalSchemaIR`, `TableIR`, `ColumnIR`, `JoinEdge`), deterministic SHA-256 table fingerprinting, and `IncrementalDriftEngine` with rename detection & Layer 2 `needs_review_drift` impact checks (`meridian_bi/engine/schema_ir.py`).
- [x] **M1.2** Universal `DialectRegistry` (`meridian_bi/engine/dialects.py`) and Multi-dialect DDL parser (`meridian_bi/engine/ddl_parser.py`) supporting PostgreSQL, MySQL, MariaDB, Oracle, Microsoft SQL Server (T-SQL), SQLite, Snowflake, BigQuery, ClickHouse, and DuckDB (including `TINYINT(1)`, inline `ENUM(...)`, `RAW(16)`, `NUMBER(p,0)` vs `NUMBER(p,s)`, `VARCHAR2`, `UNIQUEIDENTIFIER`, `DATETIME2`, nested ClickHouse wrappers) + `QueryLogJoinMiner`.
- [x] **M1.3** Budgeted Live DB Profiler (`DialectSampleSQLBuilder` delegating to `DialectRegistry` with zero `COUNT(*)`, `compute_column_stats_from_rows`, regex/name PII detector, and `DBAdapterSampleProvider`) (`meridian_bi/engine/live_profiler.py`).
- [x] **M1.4** Complete 4-Stage Deterministic PK/FK Inference Funnel: single & composite PK/FK detection, lexical/abbreviation normalization, role-playing prefix stripping (`billing_` / `shipping_`), polymorphic `<stem>_type` + `<stem>_id` predicated edges, SHA-256 `BloomFilter` IND verification, anti-triviality guard, M:N bridge classification, and calibrated Live-DB/DDL governance (`meridian_bi/engine/pk_fk_engine.py`).
- [x] **M1.5** Pinned Weighted Steiner Tree Join-Path Resolver (`rustworkx`-compatible KMB 2-approximation engine, `0.01` semantic `join_pin` locking, bridge auto-injection, static Multi-Fact Chasm Trap & 1:N Fan-Out detector, tenant-prefixed Redis serialization) (`meridian_bi/engine/join_graph.py`).
- [x] **M1.6** Extensive RDBMS fixtures (`messy_ecommerce.sql`, `saas_composite_ddl.sql`, `mysql_mariadb_erp.sql`, `oracle_ledger.sql`, `mssql_retail.sql`), 500-table stress suite (`test_m1_engine.py`), and cross-RDBMS + real live SQLite3 end-to-end suite (`test_dialects_all_rdbms.py`) — **12/12 PASS**.

### Milestone 2 — Composable Business Semantics, Hybrid Retrieval & Ambiguity Gate *(COMPLETED)*
- [x] **M2.1** Implemented Layer 2 Composable MDL schema & pure Layer 3 compiler (`meridian_bi/semantics/composable_mdl.py`: `EntitySpec`, `SegmentSpec`, join-pinned `DimensionSpec`, base & recursively composed `MetricSpec` with strict `SemanticCycleError` cycle detection, `column_ref` & `join_pin` validation, and `needs_review_drift` blocking).
- [x] **M2.2** Built zero-YAML authoring compilers: `SaveFromChatExtractor` (SQL -> validated `MetricSpec` + `SegmentSpec` with auto-pinned join edges) and `NLDraftCompiler` (NL filter rules -> grounded `SegmentSpec`).
- [x] **M2.3** Implemented dimension-safe `TenantHybridRetriever` (`meridian_bi/retrieval/hybrid_index.py`): cosine similarity with `DimensionMismatchError` guard, zero-downtime `shadow_reindex` (768d→1024d swap + PostgreSQL partial `halfvec(D)` HNSW DDL), Okapi BM25, `pg_trgm`-compatible trigram enum value grounding, RRF fusion + cross-encoder reranker hook, and automatic `lexical_fallback` on embedding outage.
- [x] **M2.4** Implemented deterministic `FiscalCalendarResolver` (`meridian_bi/semantics/fiscal_calendar.py`) supporting arbitrary fiscal year start months (1–12), IANA timezones via `zoneinfo.ZoneInfo`, week start days, and dialect-native SQL predicates/`DATE_TRUNC` across all 10 RDBMS dialects.
- [x] **M2.5** Implemented Pre-LLM Deterministic `AmbiguityGate` (`meridian_bi/retrieval/ambiguity_gate.py`) catching competing metrics, unpinned role-playing joins, and multi-column entity literals before LLM invocation — verified via `test_m2_semantics_retrieval_ambiguity.py` (6/6 PASS) and `test_e2e_multi_rdbms_and_regression.py` (2/2 PASS).

### Milestone 3 — Adaptive Context Packer, Multi-Turn State & AST Guardrails *(COMPLETED)*
- [x] **M3.1** Implemented Adaptive M-Schema Context Packer (`meridian_bi/runtime/context_packer.py`) sized dynamically from `ModelProfileResolver` with prefix-cache aligned blocks and PII `deny` stripping.
- [x] **M3.2** Implemented Tenant-Scoped Semantic/AST Query Cache + Multi-Turn Conversation State Ledger (`meridian_bi/runtime/state_cache.py`, `t:{tenant_id}:session:{session_id}`).
- [x] **M3.3** Implemented Model-Agnostic LLM Gateway adapters (`meridian_bi/runtime/llm_gateway.py`: vLLM/OpenAI-compat, Gemini, Anthropic, Ollama) honoring inferred reasoning protocols and structured output modes.
- [x] **M3.4** Implemented 6-check `sqlglot`-compatible AST Gatekeeper (`meridian_bi/guardrails/ast_gatekeeper.py`: read-only, catalog verification, PII deny/mask rewrite, pooled-DB AST RLS injection, chasm check, `LIMIT 1000`).
- [x] **M3.5** Implemented dialect pre-flight cost dry-runs, bounded surgical repair loop, empty-result diagnostic analyzer (`meridian_bi/guardrails/execution_guard.py`), and end-to-end `MeridianQueryPipeline` (`meridian_bi/runtime/pipeline.py`) — verified via `tests/unit/guardrails` (4/4 PASS) + `tests/integration/pipeline` (1/1 PASS).

### Milestone 4 — Optional Cube Core Serving Adapter *(COMPLETED)*
- [x] **M4.1** Implemented deterministic Layer 3 MDL-to-Cube Core YAML compiler (`meridian_bi/cube_adapter/compiler.py`: `cubes/*.yml`, `views/*.yml`, `public: false` PII exclusions, `contextToAppId` security context).
- [x] **M4.2** Implemented `CubeSQLRouter` (`meridian_bi/cube_adapter/router.py`) with multi-fact symmetric aggregate CTEs and tenant isolation — verified via `tests/integration/cube_adapter` (1/1 PASS).

### Milestone 5 — Cross-Model Evaluation Harness & Production Launch *(COMPLETED)*
- [x] **M5.1** Built 3-tier cross-model evaluation harness (`eval/run_suite.py`) supporting `--llm-profile` and `--embedding-profile` matrix runs (Tier 1: 27/27, Tier 2: EX 100%, Tier 3: 768d→1024d shadow cutover).
- [x] **M5.2** Built Tenant Modeling UI & Governance Controller (`meridian_bi/ui/modeling_api.py`, `meridian_bi/ui/index.html`) supporting 1-click edge approval, visual composable metric/join-pin builder, Save-from-Chat promotion, and drift review alerts.
- [x] **M5.3** Ran 30-concurrency P95 latency SLO benchmark (`eval/benchmark_slo.py`: P95 cache miss `8.389ms <= 3,800ms`, P95 cache hit `0.056ms <= 80ms`) — verified via `tests/integration/test_m5_slo_and_ui.py` (3/3 PASS) and full suite (**34/34 PASS**).

---

## Agent Handoff Log (Append-Only)

| Date (UTC) | Agent | Milestone / Task | Summary & Verification Evidence | Next Recommended Task |
| :--- | :--- | :--- | :--- | :--- |
| `2026-11-26` | Architect (Complex Core) | **M1 (M1.1–M1.6)** | Implemented complete Milestone 1 deterministic Python core (`schema_ir.py`, `ddl_parser.py`, `live_profiler.py`, `pk_fk_engine.py`, `join_graph.py`) + messy e-commerce & Snowflake composite DDL fixtures. Verified via `python3 -m unittest discover -s tests/unit/deterministic -v` (**6/6 tests PASS in ~0.12s**, including 500-table Steiner Tree stress test). | **M0.1–M0.6** |
| `2026-11-26` | Architect (Complex Core) | **M0 (M0.1–M0.6), Universal RDBMS (10 Dialects), M2 (M2.1–M2.5)** | Added universal 10-RDBMS `DialectRegistry` (`dialects.py`, upgraded `ddl_parser.py` & `live_profiler.py` for PostgreSQL, MySQL, MariaDB, Oracle, MSSQL/T-SQL, SQLite, Snowflake, BigQuery, ClickHouse, DuckDB); completed M0 (`docker-compose.yml`, `migrations/001_init_rls.sql`, `security/vault.py`, `security/isolation.py`, `models/registry.py`, `api/app.py`); completed M2 (`semantics/composable_mdl.py`, `semantics/fiscal_calendar.py`, `retrieval/hybrid_index.py`, `retrieval/ambiguity_gate.py`); built extensive fixtures (`mysql_mariadb_erp.sql`, `oracle_ledger.sql`, `mssql_retail.sql`) & full regression tests including live SQLite3 DB profiling/execution & 1,000-card scale test. Verified via `python3 -m unittest discover -s tests -v` (**25/25 tests PASS in 0.43s**). | **M3 (M3.1–M3.5)**: Adaptive M-Schema Context Packer, Multi-Turn State Ledger, LLM Gateway Adapters, 6-Check `sqlglot` AST Gatekeeper & Surgical Repair Loop |
| `2026-12-01` | Hydrogen (Antigravity) | **M3 (M3.1–M3.5), M4 (M4.1–M4.2), M5 (M5.1–M5.3)** | Completed M3 (`runtime/context_packer.py`, `runtime/state_cache.py`, `runtime/llm_gateway.py`, `guardrails/ast_gatekeeper.py`, `guardrails/execution_guard.py`, `runtime/pipeline.py`); completed M4 (`cube_adapter/compiler.py`, `cube_adapter/router.py` with multi-fact symmetric aggregates); completed M5 (`eval/run_suite.py`, `eval/benchmark_slo.py`, `ui/modeling_api.py`, `ui/index.html`). Verified via `python3 -m unittest discover -s tests -v` (**34/34 PASS in 0.467s**), `python3 eval/run_suite.py --tier all` (Tier 1/2/3 PASS), and `python3 eval/benchmark_slo.py` (30-concurrency P95 miss `8.389ms`, hit `0.056ms`). | **All Milestones M0–M5 Complete** |
