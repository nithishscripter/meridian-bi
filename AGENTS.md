# AGENTS.md — Meridian BI Engineering & Architecture Constitution

This repository implements **Meridian BI**, a multi-tenant, **model-agnostic** conversational Business Intelligence (BI) platform engineered using a **Design-for-Floor** philosophy: deterministic engines solve schema structure, relationship discovery, business semantics, security, and context packing so the pipeline achieves production accuracy on compact MoE models (such as **Gemma 4 26B-A4B** with ~4B active parameters) and scales seamlessly to *any* local or cloud LLM by dynamically inferring model capabilities and runtime parameters.

Every engineer and coding agent modifying this codebase MUST adhere to the invariants, stack boundaries, and verification gates defined below.

---

## 1. Core Architectural Invariants

### 1.1 Model-Agnostic Runtime & Dynamic Capability Inference
Meridian BI MUST NEVER hardcode a single LLM or embedding model into retrieval, context packing, or SQL generation logic.
1. **Dynamic Model Profile Resolution (`ModelProfileResolver`):** On startup or model registration, the runtime inspects provider metadata (`/v1/models`, tokenizer/config metadata, or a 1-time capability probe) to automatically infer:
   - `effective_prompt_budget` (e.g., `1,500–3,500` tokens for compact 7B–26B-A4B models; `4,000–6,000` tokens for 70B+ dense / frontier models — never dumping raw full schemas regardless of window size).
   - `reasoning_protocol` (`gemma4` `<|channel>thought`, `<think>` tags for DeepSeek/Qwen, native API `thinkingConfig`/`reasoning_effort`, or structured JSON `"plan"` field fallback for non-thinking models).
   - `structured_output_mode` (vLLM guided JSON grammar, native `response_schema`/tool calling, or fenced-JSON extraction with deterministic repair).
   - `prefix_cache_strategy` (vLLM Automatic Prefix Caching, Anthropic cache breakpoints, Gemini context caching, or OpenAI automatic prefix caching).
   - `decoding_defaults` (`temperature=0.0` unless the inferred model profile enforces a fixed reasoning temperature, plus bounded thinking token budget and retry count).
2. **Design-for-Floor Rule:** Every prompt format, M-Schema packing budget, and deterministic guardrail MUST pass our accuracy SLOs against the baseline **compact MoE profile (Gemma 4 26B-A4B)** so any larger or cloud model plugged in performs even more reliably without code changes.
3. **Deterministic-First Rule:** NO LLM (small or frontier) may be trusted to discover schema joins, guess literal enum codes, infer fiscal calendar boundaries, enforce tenant row-level security, resolve ambiguous business terms silently, or reconstruct multi-turn filters from raw chat transcripts.

### 1.2 Pluggable Embedding & Reranking Layer
- Retrieval MUST abstract vector generation behind `EmbeddingProvider` (supporting self-hosted TEI/vLLM/Ollama models such as `BAAI/bge-m3`, `nomic-embed-text-v1.5`, `Qwen3-Embedding`, `embeddinggemma-300m`, and cloud APIs such as `gemini-embedding-001` or `text-embedding-3-small`).
- Never hardcode a fixed vector dimension (e.g., `vector(768)`) in migrations without a **dimension-safe model namespace & zero-downtime shadow re-index path**.
- Hybrid retrieval MUST combine vector similarity + lexical BM25 (`tsvector`) + `pg_trgm` literal enum matching + optional cross-encoder reranking, degrading gracefully to lexical/trigram retrieval if the embedding service is unavailable.

---

## 2. Canonical Stack & Service Boundaries

| Layer | Mandatory Technology | Responsibility |
| :--- | :--- | :--- |
| **API & Orchestration** | **Python 3.12+ / FastAPI** | Async request lifecycle, tenant auth middleware, ambiguity gate, SSE streaming, orchestrator pipeline. |
| **SQL AST & Transpiler** | **`sqlglot`** | Raw DDL parsing (20+ dialects), query-log join mining, AST-level RLS injection, PII masking, fan-out detection, read-only validation, dialect transpilation. |
| **Metadata, Vector & FTS** | **PostgreSQL 16 + `pgvector` + `pg_trgm`** | System of record with strict Row-Level Security (`tenant_id`), model-versioned HNSW semantic retrieval, BM25 FTS, trigram literal value grounding. |
| **Schema & Semantic Graph** | **`rustworkx` + Redis (MsgPack)** | Sub-millisecond weighted Steiner Tree / pinned-join resolution per tenant; LRU-cached in worker memory; semantic query result caching. |
| **Semantic Layer** | **Composable Hybrid MDL Core + Optional Cube Core Adapter** | 3-layer overlay supporting reusable entities, named segments/filters, composed metrics, explicit column/join-path pinning, schema-drift validation, and optional Cube Core compilation. |
| **LLM & Embedding Plane** | **Model-Agnostic Gateway (`ModelProfileResolver` + `EmbeddingProvider`)** | Supports vLLM/SGLang/Ollama (e.g., `gemma-4-26B-A4B-it`, `Qwen3`, `Llama`), Gemini, OpenAI, Anthropic, and pluggable embedding/reranker backends with auto-inferred runtime parameters. |
| **Secret Management** | **Cloud KMS / HashiCorp Vault (Envelope Encryption)** | Per-tenant DEK-encrypted read-only DB credentials; credentials never logged or stored in plaintext. |

---

## 3. Non-Negotiable Engineering Rules

### 3.1 Multi-Tenant Isolation & Zero-Trust Security
- **Database RLS Mandatory:** Every PostgreSQL metadata table MUST carry a `tenant_id UUID NOT NULL` column and enforce `ENABLE ROW LEVEL SECURITY` + `FORCE ROW LEVEL SECURITY` using `current_setting('app.current_tenant_id', true)::uuid`.
- **Cache Key Prefixing:** Every Redis key and in-memory LRU cache entry MUST be namespaced as `t:{tenant_id}:{namespace}:{key}`. Cross-tenant cache sharing is a severity-0 defect.
- **AST-Level Security Injection:** Never rely on prompt instructions for tenant isolation on pooled customer databases. `sqlglot` MUST deterministically inject `tenant_id = :bound_tenant_id` predicates onto every base `Table` node (including CTEs and subqueries) prior to execution.
- **Read-Only & Cost-Capped Execution:** All customer DB connections MUST use read-only roles, statement timeouts (`<= 15s`), automatic `LIMIT 1000` wrapping when absent, and dialect-specific pre-flight cost gates (BigQuery `maximumBytesBilled` dry-run, Postgres `EXPLAIN` cost ceiling, Snowflake timeout/warehouse cap).

### 3.2 Three-Layer Semantic Overlay, Pinning & Drift Safety
- **Never mutate Layer 1 (Auto-Inferred Base) with human edits.** Re-syncing a tenant's live DB or re-uploading DDLs MUST cleanly diff and update Layer 1 without erasing Layer 2 (Entities, Segments, Composed Metrics, Join Pins, Glossary, Fiscal Calendar, Golden SQL).
- **Explicit Binding & Drift Impact Check:** Every Layer 2 business concept MUST bind to typed `column_refs` and/or named `join_pins` validated against Layer 1. If a schema re-sync renames or drops a referenced column/edge, the compiler MUST flag impacted metrics as `needs_review_drift` and block silent broken SQL generation.
- **Deterministic Compilation:** Layer 3 (Compiled Semantic Artifact + `rustworkx` Graph + Model-Versioned Embeddings + Optional Cube Schema) MUST be a pure, versioned function `compile(layer1, layer2) -> layer3`.

### 3.3 Ambiguity Gate & Multi-Turn Conversation Grounding
- **Disambiguate Before Generating:** If retrieval finds competing high-confidence metrics (e.g., `gross_revenue` vs `net_revenue`), unpinned role-playing joins (`billing_address` vs `shipping_address`), or ambiguous entity values, emit a 1-click structured clarification prompt BEFORE invoking the LLM.
- **Never pass raw multi-turn chat transcripts to the LLM.** Persist a compact **Conversation State Ledger** (`active_tables`, `metrics`, `segments`, `filters`, `time_range`, `grain`, `sort`, `limit`, `last_sql_ast_summary`) in Redis per `session_id` (TTL 30m). Follow-up turns patch this structured state (~250 tokens).

### 3.4 Code Quality & Deterministic Verification
- Every PR modifying schema ingestion, PK/FK scoring, graph routing, semantic compilation, M-Schema packing, model profile inference, or AST guardrails MUST pass:
  1. `pytest tests/unit/deterministic` — PK/FK precision/recall, composite & polymorphic edge tests, pinned Steiner tree routing, composable metric expansion, schema-drift detection, AST RLS injection, fan-out trap detection.
  2. `pytest tests/integration/rls` — Cross-tenant isolation verification across Postgres RLS, Redis keys, embedding namespaces, and `sqlglot` AST rewrites.
  3. Dynamic budget & profile assertion — Verify `ModelProfileResolver` + M-Schema packer stays strictly within each model profile's inferred token ceiling across 500-table stress fixtures.
  4. Cross-model evaluation regression gate (`eval/run_suite.py`) — No regression on Execution Accuracy (EX) or Fan-Out Error Rate across both the compact floor profile (`gemma-4-26B-A4B-it`) and configured alternative models.

---

## 4. Document Map (Read Before Coding)

| Document | Scope | Read When Working On |
| :--- | :--- | :--- |
| `AGENTS.md` | Engineering constitution, model-agnostic invariants, security, progress tracking & test gates | Every task |
| `PROGRESS.md` | Canonical milestone & task progression tracker (M0–M5) + append-only agent handoff log | Start & end of every session |
| `docs/01-ARCHITECTURE.md` | Dual-plane topology, critique & upgrades, Model-Agnostic `ModelProfileResolver`, Pluggable Embeddings, Hybrid MDL + Cube Adapter, Semantic Caching, Tenant Security & Cost Caps | System design, LLM/embedding gateway, infra, security |
| `docs/02-DETERMINISTIC-ENGINE.md` | Dual ingestion, incremental schema drift diffing, Canonical Schema IR, 4-stage PK/FK funnel (composite + polymorphic + role-playing), `rustworkx` weighted & pinned Steiner Tree engine | Ingestion, drift sync, profiling, PK/FK inference, join graph |
| `docs/03-SEMANTIC-AND-CONTEXT.md` | Composable 3-layer Business Semantics (entities, segments, composed metrics, join pinning, zero-YAML authoring), Configurable Embeddings & Reranking, Ambiguity Gate, Fiscal Calendars, Multi-Turn State Ledger, Adaptive M-Schema Packer, `sqlglot` AST Repair & Empty-Result Diagnostics | Semantic modeling, embeddings, retrieval, prompting, guardrails |
| `docs/04-IMPLEMENTATION-PLAN.md` | Phased milestones (M0–M5), PostgreSQL DDL with RLS & dimension-safe embeddings, FastAPI contracts, Multi-Provider LLM/Embedding Serving Guide, 3-tier Cross-Model Evaluation Harness & SLOs | Sprint execution, DB migrations, API design, benchmarking |

---

## 5. Mandatory Progress Tracker Protocol (`PROGRESS.md`)

Every coding agent working on this repository (including **Hydrogen in Antigravity**) MUST treat `PROGRESS.md` as the single source of truth for execution state:

1. **Read First:** Before editing any code, open `PROGRESS.md`, confirm which tasks are `[x] DONE`, and never overwrite or re-implement already-verified core modules (`meridian_bi/engine/*`) without explicit instruction.
2. **Claim In-Progress:** Mark the sub-task(s) you are starting as `[~]` (`IN_PROGRESS`) before implementation.
3. **Verify Before Checking Off:** Never mark a task `[x]` (`DONE`) until its verification command (`pytest` / `unittest` / RLS check / eval gate) has actually run and passed with zero failures.
4. **Update Immediately After Finishing Each Task/Milestone:** Before ending your turn, you MUST:
   - Flip completed sub-tasks in `PROGRESS.md` to `[x]`,
   - Update the milestone row in the **Overall Milestone Summary** table when all sub-tasks of a milestone pass,
   - Append a dated row to the **Agent Handoff Log** stating the files created/modified, exact verification command + pass count, and the next recommended task.
5. **Preserve Complex Core Boundaries:** Milestone 1's deterministic engines (`schema_ir.py`, `ddl_parser.py`, `live_profiler.py`, `pk_fk_engine.py`, `join_graph.py`) are pre-built and verified. Downstream milestones (M0, M2–M5) MUST import and integrate these modules directly rather than duplicating PK/FK or Steiner Tree logic.
