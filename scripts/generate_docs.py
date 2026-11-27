#!/usr/bin/env python3
"""Generate the 5 Meridian BI architecture specification documents,
package them into bi-docs.zip (both workspace root and public/), and
emit src/data/generatedDocs.ts so the web reader stays byte-identical
with the packaged archive.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

AGENTS_MD = r'''# AGENTS.md — Meridian BI Engineering & Architecture Constitution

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
'''

DOC_01 = r'''# 01. System Architecture & Design Critique

## 1. Executive Summary

**Meridian BI** is a multi-tenant, **model-agnostic** conversational analytics platform built around a **Design-for-Floor** engineering thesis: offload schema discovery, PK/FK inference, composable business semantics, join-path resolution, literal grounding, ambiguity detection, and security enforcement to **deterministic Python/SQL engines**, then dynamically adapt prompt packing, reasoning protocols, and structured output decoding to *whichever* LLM and embedding model is configured.

Because the deterministic core makes a compact sparse MoE model like **Gemma 4 26B-A4B** (~4B active parameters per token) hit production-grade SQL accuracy, plugging in any larger open-weight model (`Qwen3`, `Llama`, `DeepSeek`) or frontier cloud model (`Gemini`, `Claude`, `GPT`) works reliably out of the box with zero architectural changes.

---

## 2. Evolution & Architectural Upgrades Over Earlier Drafts

Meridian BI resolves **ten production engineering gaps** that routinely break naïve Text-to-SQL prototypes:

| Area | Earlier Draft Baseline | Production Gap | Meridian BI Upgraded Design |
| :--- | :--- | :--- | :--- |
| **LLM Coupling** | Hardcoded architecture & static prompt assumptions around Gemma 4 26B | Switching to Qwen, Llama, Gemini, Claude, or OpenAI requires rewriting reasoning parsers, JSON decoding, and token budgets | **Model-Agnostic Gateway + `ModelProfileResolver`**: automatically infers context budget, reasoning tags/API knobs, structured output strategy, prefix caching, and retry budget from any configured model. |
| **Embedding & Reranking** | Mentioned `pgvector` without model selection or dimension management | Hardcoding `vector(768)` breaks migrations when switching embedding models; raw DDL chunks retrieve noisy tables | **Pluggable `EmbeddingProvider` + Dimension-Safe Namespaces + Optional Cross-Encoder Reranker**: supports local (`bge-m3`, `nomic-embed`, `Qwen3-Embedding`, `embeddinggemma`) and cloud embeddings with zero-downtime shadow re-indexing. |
| **Business Semantics Authoring** | Flat YAML metrics & simple glossary string replacements | Repeating `WHERE` clauses across metrics causes drift; plain text terms cannot pin `billing_address` vs `shipping_address` joins; non-technical users hate writing raw YAML | **Composable Semantic Graph**: reusable `entities`, named `segments/filters`, composed `metrics`, explicit `column_refs` & `join_pins`, 3 authoring paths (Visual UI / NL-to-MDL draft / One-Click Save from Chat), and automated drift impact checks. |
| **Semantic Layer Serving** | Split choice between Wren-style MDL and Cube Core | Creates a migration cliff when DDL-first tenants grow into multi-fact enterprise workloads | **Hybrid MDL Core + Optional Cube Core Serving Adapter**: universal MDL + `sqlglot` for all tenants, plus a deterministic compiler emitting Cube Core schemas on demand. |
| **Ambiguity & Clarification** | Always forced the LLM to generate SQL immediately | Ambiguous questions (*"sales by region"* with two revenue definitions or billing vs shipping regions) cause silent wrong numbers | **Pre-LLM Deterministic Ambiguity Gate**: detects colliding metrics, unpinned role-playing joins, or multi-match entity literals and prompts a 1-click user clarification before calling the LLM. |
| **Multi-Turn Follow-Ups** | Single-turn question-to-SQL only | Raw chat transcripts dilute attention on compact models and waste tokens on large models | **Structured Conversation State Ledger** in Redis (~250 tokens) storing active tables, metrics, segments, filters, grain, and prior AST summary. |
| **Complex Keys & Joins** | Single-column PK/FK heuristics & basic M:N bridges | Fails on ERP composite keys, SaaS polymorphic edges (`entity_type + entity_id`), and role-playing dimensions | **Arity-blocked composite PK/FK scoring**, **predicated polymorphic edges**, and **role-playing alias disambiguation**. |
| **Incremental Schema Drift** | Full re-sync assumed on every schema refresh | Full re-profiling wastes warehouse credits and silently breaks existing metrics when columns rename | **Incremental Schema Diff Engine**: hashes DDL/catalog objects, re-profiles changed tables only, and marks affected Layer 2 concepts as `needs_review_drift`. |
| **Tenant Security & Cost** | Basic read-only role, `LIMIT 1000`, and pooled AST-RLS note | Missing KMS credential vaulting, PII governance, isolated vs pooled DB branching, and warehouse scan caps | **Zero-Trust Security Plane**: KMS envelope encryption, dual-mode RLS, `sqlglot` PII deny/mask rewrites, and dialect pre-flight cost dry-runs (`maximumBytesBilled`, `EXPLAIN` cost caps). |
| **Caching & Verification** | Golden SQL retrieval only; no cross-model eval or query cache | Repeated executive questions burn LLM latency & warehouse scan cost; no regression gate across models | **Semantic & AST Query Cache** in Redis + **3-Tier Cross-Model Evaluation Harness** verifying accuracy, fan-out safety, and latency SLOs across any configured LLM/embedding pair. |

---

## 3. Model-Agnostic LLM Runtime & Automatic Parameter Inference

Instead of hardcoding prompt sizes or reasoning syntax for one model, every LLM connection registers through a **`ModelProfileResolver`**.

### 3.1 How Parameters Are Automatically Inferred
When an operator configures a model (e.g., `provider: "vllm"`, `model: "google/gemma-4-26B-A4B-it"` OR `provider: "openai_compat"`, `model: "Qwen/Qwen3-32B"` OR `provider: "gemini"`, `model: "gemini-2.5-pro"`):

1. **Metadata Discovery:** Queries the provider endpoint (`/v1/models`, HuggingFace `config.json` / `tokenizer_config.json` chat template tokens, or provider capability table) to detect:
   - Total & active parameter class (`compact_moe` / `small_dense_<=14b` / `mid_dense_32b_70b` / `frontier_cloud`),
   - Native context window (`max_model_len`),
   - Special reasoning tokens (`<|channel>thought`, `<think>`) or native reasoning API parameters,
   - Guided decoding / JSON Schema / Tool-Calling support,
   - Prefix / prompt caching support.
2. **One-Time Capability Probe (For Unknown / Custom Models):** If a custom fine-tuned or unrecognized model ID is supplied, Meridian BI runs a lightweight 3-prompt startup probe (~2 seconds) testing (a) JSON schema adherence, (b) native reasoning tag emission, and (c) SQL syntax compliance, persisting the inferred `ModelCapabilityProfile` in PostgreSQL/Redis.
3. **Dynamic Runtime Parameter Derivation:**

| Inferred Model Tier | Examples | Auto-Derived M-Schema Budget | Auto-Derived Reasoning Protocol | Structured Output Strategy | Prefix Cache Mode | Max Repair Retries |
| :--- | :--- | :---: | :--- | :--- | :--- | :---: |
| **`compact_floor`** (7B–14B dense or ~4B-active MoE) | `gemma-4-26B-A4B-it`, `Qwen3-8B/14B`, `Llama-3.1-8B` | **`1,500 – 3,500` tokens** (max 6 tables, strict column pruning) | Native thinking (`max_thinking: 768`) if supported, else concise JSON `"plan"` | vLLM guided JSON grammar / `json_schema` | vLLM / SGLang APC (Blocks 1–2 pinned) | `2` |
| **`mid_weight`** (27B–72B dense or ~12B+ active MoE) | `Qwen3-32B`, `Llama-3.3-70B`, `DeepSeek-R1-Distill-70B` | **`2,500 – 5,000` tokens** (max 10 tables, up to 4 Golden SQL) | Native thinking (`max_thinking: 1,024`) | Native `json_schema` / guided decoding | vLLM APC / Provider cache | `2` |
| **`frontier_cloud`** | `Gemini 2.5 Pro/Flash`, `Claude Sonnet`, `GPT-4.1/o-series` | **`3,000 – 6,000` tokens** (max 12 tables, richer enum & lineage hints) | Native API `thinkingConfig` / `reasoning_effort` | Native `response_schema` / strict tool call | Provider explicit/auto prompt cache | `1 – 2` |

> **Critical Design Invariant:** Even when a `frontier_cloud` model with a 1M token window is selected, Meridian BI **still caps M-Schema at `<= 6,000` tokens** and keeps deterministic join resolution & AST RLS enabled. Larger models benefit from higher semantic nuance and complex window/CTE synthesis—not from bloated raw DDL dumps.

### 3.2 Example Baseline Profile: Gemma 4 26B-A4B
When `google/gemma-4-26B-A4B-it` is selected as the cost-optimized local option:
- `ModelProfileResolver` identifies it as `compact_floor` (~25.2B–26B total, ~3.8B–4B active parameters, 128 experts top-8 + 1 shared, 256K native window).
- Automatically selects `--reasoning-parser gemma4` (`<|channel>thought` ... `<channel|>`), bounds thinking tokens to `768`, caps M-Schema at `3,500` tokens, pins static prompt blocks for vLLM Automatic Prefix Caching, and enforces guided JSON decoding at `temperature=0.0`.

---

## 4. Dual-Plane End-to-End System Flow

```text
===========================================================================================
                 OFFLINE PLANE (PER-TENANT INGESTION, INFERENCE & MODELING)
===========================================================================================
  [Live Tenant DB (KMS Vault)]                 [Raw DDL Files / Git / Upload]
               │                                              │
               ▼                                              ▼
   [Incremental Schema Diff +                     [sqlglot Multi-Dialect
    Budgeted TABLESAMPLE Profiler]                  DDL AST Parser]
               │                                              │
               └──────────────────────┬───────────────────────┘
                                      ▼
                       [Canonical Schema IR (JSON)]
                                      │
           ┌──────────────────────────┴──────────────────────────┐
           ▼                                                     ▼
 [4-Stage Deterministic PK/FK Engine]       [Layer 2: Composable Business Semantics]
  1. Explicit & Query-Log AST Mining         • Entities, Segments, Composed Metrics
  2. Strict Type & Lexical Blocking          • Explicit Column Refs & Join-Path Pins
  3. Composite, Role-Playing & Polymorphic   • Visual UI / NL Draft / Save-from-Chat
  4. Bloom/Theta IND & Cardinality Scoring   • Fiscal Calendar, PII & Golden SQL
           │                                                     │
           └──────────────────────────┬──────────────────────────┘
                                      ▼
               [Layer 3: Deterministic MDL + Drift Compiler]
              (Validates bindings; flags broken metrics on drift)
                                      │
         ┌────────────────────────────┼────────────────────────────┐
         ▼                            ▼                            ▼
 [PostgreSQL 16 + RLS]       [Redis + rustworkx Graph]   [Optional Cube Core Adapter]
  • Pluggable Embedding       • MsgPack Weighted Graph    • Emits Cube YAML/JS models
    Provider (Dim-Safe HNSW)  • Pinned Join Roles (<1ms)  • Symmetric Aggregates &
  • BM25 + pg_trgm Enums      • Semantic Query Cache        Pre-Aggregations (Live DB)

===========================================================================================
              ONLINE PLANE (MODEL-AGNOSTIC RUNTIME TEXT-TO-SQL PIPELINE)
===========================================================================================
  [User Turn + tenant_id + user_role + session_id]
                                      │
                                      ▼
  1. [Semantic Cache & Conversation State Ledger (Redis)]
      • Cache hit on identical normalized intent + Layer 3 version -> <50ms return
      • Otherwise loads compact prior Query State (~250 tokens) for follow-up patching
                                      │
                                      ▼
  2. [Parallel Hybrid Retrieval + Optional Cross-Encoder Reranker (<55ms)]
      • Pluggable Embeddings (HNSW) + BM25 RRF  • Composable Metrics & Segments
      • Enum Literal Grounding (pg_trgm)        • Top-K Verified Golden SQL
                                      │
                                      ▼
  3. [Pre-LLM Deterministic Ambiguity Gate]
      • Colliding metrics / unpinned role-playing joins / ambiguous literals?
      └──(If Ambiguous)──► Return 1-Click Structured Clarification Prompt to User
                                      │
                                      ▼
  4. [Pinned Weighted Steiner Tree Join Resolver (rustworkx, <1ms)]
      • Honors explicit Layer 2 join_pins first, then solves min-weight Steiner Tree
      • Auto-injects bridge tables, composite ON clauses, polymorphic discriminators
                                      │
                                      ▼
  5. [Adaptive M-Schema Context Packer (Sized by ModelProfileResolver)]
      • Prunes columns & expands composed metrics/segments to fit active model budget
      • Aligns static prefix blocks for provider/vLLM Automatic Prefix Caching
                                      │
                                      ▼
  6. [Model-Agnostic LLM Gateway (vLLM / Gemini / OpenAI / Anthropic / Ollama)]
      • Auto-applies inferred reasoning protocol, structured output, & decoding config
                                      │
                                      ▼
  7. [sqlglot AST Gatekeeper & Dialect Cost Dry-Run]
      • Read-Only • Catalog & Column Check • PII Mask/Deny • AST RLS Injection
      • Chasm/Fan-Out Trap Check • EXPLAIN / BigQuery Bytes-Billed Cost Cap
      └──(If Error)──► Targeted Repair Loop (budget from ModelProfileResolver)
                                      │
                                      ▼
  8. [Sandboxed Execution + Empty-Result Diagnostics] ──► Data + Viz + State Update
```

---

## 5. Hybrid Semantic Architecture: MDL Core + Optional Cube Core Adapter

1. **Default Mode (`mdl_sqlglot` — All Live DB & DDL-Only Tenants):** Layer 2 composable business semantics compile into a versioned Meridian MDL artifact. At runtime, `rustworkx` resolves exact (and pinned) joins, the configured LLM generates dialect SQL, and `sqlglot` enforces AST-level RLS, PII policies, and fan-out safety.
2. **Optional Enterprise Mode (`cube_adapter` — Live DB Scale):** The Layer 3 compiler translates the exact same Meridian MDL into Cube Core (`cubes/*.yml`, `views/*.yml`) scoped by `contextToAppId`. Multi-fact chasm traps (`orders` + `refunds` -> `accounts`) execute via Cube symmetric aggregates and pre-aggregations without rewriting any tenant metric definitions.

---

## 6. Multi-Tenant Security, Credential Vaulting & Cost Governance

### 6.1 Zero-Trust Credential Vaulting
- Every tenant DB credential is encrypted using **envelope encryption** (per-tenant random DEK wrapped by Cloud KMS / HashiCorp Vault Transit). Plaintext DSNs exist strictly in ephemeral execution worker RAM during a single query or profiling run and are never logged.
- Onboarding validates read-only privileges and rejects superuser/write-capable roles.

### 6.2 Dual-Mode Tenant Isolation
- **`isolated_db`:** Dedicated tenant DB/warehouse with strict connection pool isolation (`tenant_id + connection_id`) plus optional role-based row filters (`user_role`).
- **`pooled_shared_db`:** Shared multi-tenant warehouse tables where `sqlglot` deterministically injects `AND <alias>.<discriminator_col> = :verified_tenant_key` onto every `exp.Table` scan across main queries, CTEs, derived tables, and subqueries.

### 6.3 PII Governance & Dialect Cost Dry-Runs
- **PII:** `deny` columns are excluded from embeddings, M-Schema, and rejected by `sqlglot`; `mask` columns are automatically wrapped in dialect-safe redaction expressions in `SELECT` projections.
- **Cost Caps:** Pre-flight checks enforce BigQuery `dryRun=True` (`totalBytesProcessed <= max_scan_bytes`), Postgres `EXPLAIN (FORMAT JSON)` cost ceilings + `statement_timeout = 15000ms`, Snowflake `EXPLAIN` cross-join rejection + XS warehouse timeout, and ClickHouse `max_rows_to_read`.

---

## 7. Storage Topology Summary

A typical tenant schema (20–1,500 tables, 50–5,000 edges) occupies **50 KB–2 MB** in RAM—well below the threshold that justifies running a Neo4j cluster.
1. **PostgreSQL 16 + `pgvector` + `pg_trgm` (RLS-Protected):** System of record for Canonical IR snapshots, PK/FK edges, Layer 2 Composable MDL, model-versioned embeddings (`halfvec`/dimension-scoped indexes), BM25 `tsvector`, and trigram enum tables.
2. **Redis 7 (`t:{tenant_id}:*`):** MsgPack-serialized `rustworkx` graphs, Conversation State Ledgers (30m TTL), and Semantic/AST Query Result Caches (configurable TTL per tenant).
3. **In-Process `rustworkx` LRU Cache:** Holds up to 500 hot tenant graphs per API worker for **< 1 ms** pinned Steiner Tree resolution.
'''

DOC_02 = r'''# 02. Dual Schema Ingestion, Drift Diffing, Deterministic PK/FK Engine & Join Graph

## 1. Dual Schema Ingestion & Incremental Schema Drift Sync

Both Live DB connections and raw DDL uploads compile into the identical **Canonical Schema Intermediate Representation (IR)** so every downstream component is source-agnostic.

### 1.1 Path A: Raw DDL Ingestion (`sqlglot`)
- Parses multi-statement `.sql` scripts across 20+ dialects (`postgres`, `snowflake`, `bigquery`, `mysql`, `clickhouse`, `tsql`, `duckdb`, `oracle`) via `sqlglot.parse(ddl, read=dialect)`.
- Extracts tables, normalized type families (`INT`, `FLOAT`, `DECIMAL`, `STRING`, `UUID`, `DATE`, `TIMESTAMP`, `BOOL`, `JSON`), nullability, identity/auto-increment tokens, comments, and explicit constraints.
- Sets `source_mode: "ddl_only"` so the PK/FK scorer automatically re-normalizes confidence weights without live sampling.

### 1.2 Path B: Live DB Catalog + Incremental Drift Diffing + Budgeted Profiler
Re-profiling 500 tables on every sync wastes warehouse credits and risks stale metadata. Meridian BI uses **Incremental Schema Diffing**:
1. **Catalog Fingerprint Pass (< 2s):** Queries read-only system catalogs (`information_schema`, `pg_class`, `TABLE_STORAGE`) and computes a deterministic SHA-256 fingerprint per table over `(column_names, raw_types, nullability, explicit_constraints, row_count_bucket)`.
2. **Delta-Only Profiling:** Only **new or structurally modified tables** (plus tables whose row count shifted by `> 25%` or whose profile is older than 7 days) run the budgeted `TABLESAMPLE` profiler (`<= 3s` timeout, `<= 50,000` sampled rows; never full `COUNT(*)`).
3. **Categorical Enum & PII Signal Capture:** Captures top 50 distinct values + frequencies for columns with `approx_ndv <= 50` into `enum_value_index` (`pg_trgm`), and flags regex/distribution PII candidates (email, SSN, phone, IBAN) for Layer 2 review.
4. **Query Log AST Mining (Optional High-Signal Shortcut):** Parses up to 5,000 recent analytical `SELECT` queries (`pg_stat_statements`, Snowflake `ACCOUNT_USAGE.QUERY_HISTORY`, BigQuery `INFORMATION_SCHEMA.JOBS`) with `sqlglot` to mine production `JOIN ... ON` edges AND frequent aggregation expressions (`SUM(amount - discount)`) to auto-suggest Layer 2 metrics!
5. **Downstream Drift Impact Report:** Before promoting a new Layer 1 snapshot, the diff engine checks every `column_ref` and `join_pin` in Layer 2 Business Semantics. If a referenced column was renamed or dropped, the impacted semantic concept is marked `status = "needs_review_drift"` with an explicit rename suggestion instead of breaking silently at query time.

---

## 2. The Upgraded 4-Stage Deterministic PK/FK Inference Engine

Brute-force column pair comparison is $O(C^2)$ and fails at enterprise scale. Meridian BI runs a deterministic **4-stage funnel** supporting **single keys, composite keys, role-playing dimensions, and polymorphic associations**.

### Stage 1: Primary Key (Single & Composite) Candidate Detection
1. **Single-Column PK Scoring (`[0.0, 1.0]`):**
   - Explicit PK / Unique Not-Null Index: `1.00`.
   - Live DB statistical uniqueness: eligible only for `INT`, `UUID`, or short `STRING` (`avg_len <= 64`). If `null_ratio == 0.0` AND `approx_ndv / est_rows >= 0.99` (sample-verified): `+0.65`.
   - Lexical/structural tokens (`id`, `<table_singular>_id`, `pk_*`, `*_uuid`, `*_code` + `NOT NULL` / `IDENTITY`): `+0.30`.
2. **Composite PK Detection (2-Column & 3-Column):**
   - Triggered when no single column scores `>= 0.85` (common in ERP line items, multi-tenant tables, and M:N bridge tables).
   - Selects `NOT NULL` key-like columns (`*_id`, `*_no`, `*_code`, `line_num`, `tenant_id`), tests combinations ordered by descending NDV product, and verifies `COUNT(DISTINCT (col_a, col_b)) / COUNT(*) >= 0.995` on the sample (or composite `UNIQUE` indexes in DDL-only mode).

### Stage 2: Fast Candidate Blocking & Query-Log Mining ($O(C^2) \rightarrow O(C)$)
1. **Query-Log AST Mining:** Extracts normalized `ON a.c1 = b.c1 [AND a.c2 = b.c2]` pairs and ranks by frequency and distinct user count. Recovers 80–90% of implicit joins with >98% precision.
2. **Strict Type-Family & Arity Blocking:** Single FK matches only single PK of the same `type_family`; composite FK of arity $k$ matches only composite PK of arity $k$ with pairwise type compatibility.
3. **Lexical Normalization, Abbreviation Dictionary & Role-Playing Detection:**
   - Lemmatizes `snake_case`/`camelCase` and expands deterministic business abbreviations (`cust -> customer`, `acct -> account`, `org -> organization`, `usr -> user`, `inv -> invoice`, `prod -> product`, `addr -> address`, `dept -> department`).
   - **Role-Playing Prefix Stripping:** Strips semantic prefixes (`billing_`, `shipping_`, `primary_`, `created_by_`, `owner_`, `parent_`, `origin_`, `destination_`). Example: `orders.billing_address_id` and `orders.shipping_address_id` both bind to `addresses.id` as **two distinct named join edges** with `role_alias: "billing_address"` and `role_alias: "shipping_address"`.
4. **Polymorphic Association Detection (`<stem>_type` + `<stem>_id`):**
   - Detects co-occurring column pairs (`entity_type` + `entity_id`, `commentable_type` + `commentable_id`).
   - Maps distinct `<stem>_type` values (`'Order'`, `'Invoice'`, `'Ticket'`) to target tables and emits **predicated polymorphic edges** carrying mandatory `predicate_clause` filters (`audit_logs.entity_type = 'Order'`).

### Stage 3: Fast Value-Inclusion Dependency (IND) & Cardinality Verification (Live DB Only)
1. **$O(1)$ Min/Max Containment Rejection:** Immediately discards numeric/date pairs where `fk.min < pk.min` or `fk.max > pk.max`.
2. **Stratified Reservoir Sample + Bloom/Indexed Batch Check:**
   - Draws $S = 1,000$ distinct non-null values/tuples from `T_src.fk_cols` (pre-filtered by `predicate_clause` for polymorphic edges).
   - Checks membership against `T_dst.pk_cols` via indexed `WHERE pk IN (...)` batching (`< 150ms`) or an in-memory **Bloom Filter / Theta Sketch** built during Stage 1.
   - Computes $\text{IND} = \frac{|S \cap PK|}{|S|}$; requires `IND >= 0.95` for confirmation.
   - **Anti-Triviality Guard:** Rejects small-integer coincidences (e.g., `orders.quantity` matching `countries.id` over `1..10`) whenever `max <= 50` and lexical affinity is `< 0.30`.
3. **Cardinality & Bridge Classification:**
   - `1:1` (`fk` unique), `N:1` (`fk` non-unique, `pk` unique), and **`M:N Bridge Table`** (2+ outgoing `N:1` FKs forming a composite PK with `<= 3` non-key payload columns).

### Stage 4: Weighted Confidence Scoring & Governance
- **Live DB Mode:**
  $$S_{\text{live}} = 0.40 \cdot \text{ExplicitOrLog} + 0.30 \cdot \text{INDScore} + 0.20 \cdot \text{LexicalAffinity} + 0.10 \cdot \text{TypeExactness}$$
- **DDL-Only Mode (Re-Normalized):**
  $$S_{\text{ddl}} = 0.45 \cdot \text{ExplicitOrIndex} + 0.40 \cdot \text{LexicalAffinity} + 0.15 \cdot \text{TypeExactness}$$

| Confidence Band | Governance State | Runtime Effect |
| :--- | :--- | :--- |
| **`>= 0.90`** | **Auto-Active** | Compiled directly into the tenant's `rustworkx` Join Graph. |
| **`0.65 – 0.89`** | **Pending Review** | Surfaced in the Tenant Modeling UI for 1-click approval; excluded until confirmed. |
| **`< 0.65`** | **Rejected** | Ignored unless manually added in Layer 2. |

---

## 3. Optimized Relationship Storage & Pinned `rustworkx` Join-Path Engine

### 3.1 Graph Structure & Edge Weights
Each tenant's compiled Layer 3 builds a lightweight `rustworkx.PyDiGraph` serialized with MsgPack into Redis (`t:{tenant_id}:graph:v{version}`) and LRU-cached in worker memory:

- **Nodes:** `fqn`, `role_hint` (`fact | dimension | bridge`), `est_rows_bucket`, `pk_columns`, `rls_column`.
- **Edges:** `edge_id`, `src_table`, `dst_table`, `join_pairs` (supports composite keys), `predicate_clause` (polymorphic), `role_alias` (role-playing), `cardinality`, `source`, `weight`.

| Edge Characteristic | Base Weight | Rationale |
| :--- | :---: | :--- |
| Semantic `join_pin` (explicitly bound by matched metric/dimension) | **`0.01`** | Forces the exact business-approved join path (e.g., `shipping_address`) |
| Layer 2 Manual Override / Explicit FK | `0.10` | Ground-truth schema constraint |
| Query-Log Mined Join (`freq >= 10`) | `0.20` | Proven production join |
| Auto-Inferred High-Confidence (`>= 0.90`) | `0.50` | Strong statistical + lexical evidence |
| Polymorphic Discriminated Edge | `0.80` | Valid, secondary to direct FKs |
| Bridge Table Hop (`M:N`) | `+0.60` | Traversed only when needed |
| Fact-to-Fact / `1:N -> N:1` Fan-Out Hop | `2.50` | Heavily penalized to prevent chasm traps |

### 3.2 Pinned Weighted Steiner Tree Resolution (< 1 ms)
Given target tables $T$ plus any `join_pins` inherited from matched Layer 2 Business Semantics:
1. Lock all pinned edges (weight `0.01`) into the active subgraph so role-playing ambiguity (e.g., *"Revenue by Shipping State"* vs *"Revenue by Billing State"*) is resolved deterministically before pathfinding.
2. Compute pairwise Dijkstra shortest paths on the undirected projection (`< 0.3 ms` for 1,000 nodes) and construct the **Minimum Spanning Tree (Kou–Markowsky–Berman 2-approximation Steiner Tree)**.
3. Auto-inject required intermediate/bridge tables, deduplicate joins, and detect **chasm traps** (two `N:1` fact tables converging on one dimension):
   - In `mdl_sqlglot` mode: emits an explicit `[FAN-OUT GUARD]` directive requiring pre-aggregated CTEs per fact table (verified statically by `sqlglot`).
   - In `cube_adapter` mode: routes to the compiled Cube View for automatic symmetric aggregates.
'''

DOC_03 = r'''# 03. Composable Business Semantics, Configurable Embeddings & Adaptive Context Engine

## 1. Composable Business Semantics: Easy Authoring & Exact Column/Join Binding

A major weakness of naive semantic layers is forcing business analysts to write repetitive raw YAML/SQL while leaving business terms loosely detached from schema joins. Meridian BI introduces a **Composable Semantic Graph (Layer 2)** with **three frictionless authoring paths** and **strict column & join-path binding**.

### 1.1 Three Easy Authoring Workflows (Zero-YAML Required)
All three workflows compile into the exact same canonical Layer 2 JSON/YAML artifact:
1. **Visual Semantic Builder UI (Guided Pickers):** Analysts pick a base table/entity, attach reusable named segments (checkboxes), pick columns from searchable dropdowns, and optionally **pin a specific join role** (e.g., `orders -> shipping_address -> regions`) via a visual path picker—zero manual SQL join syntax needed.
2. **Natural-Language-to-MDL Draft Assistant:** An analyst types *"VIP Enterprise Customer means plan_tier is ENT_PRO and lifetime completed spend > 50000"*. The authoring endpoint resolves exact columns + joins deterministically, generates a validated Layer 2 `segment` draft, shows a 10-row live preview against the tenant DB, and lets the analyst click **Approve & Publish**.
3. **Active Feedback & Query-Log Auto-Mining (One-Click Save):**
   - During ingestion, query-log mining surfaces top recurring expressions (e.g., `SUM(amount - discount) WHERE status = 'completed'` used 410 times) as 1-click **"Promote to Metric"** cards.
   - After any successful chat turn, analysts can click **"Save as Business Term / Metric"** directly on the verified answer—Meridian BI automatically extracts the `column_refs`, `join_pins`, and `filter_ast` via `sqlglot` into Layer 2.

### 1.2 Composable Semantic Primitives & Explicit Join/Column Binding
Instead of duplicating `WHERE` clauses across 20 metrics or hoping the LLM picks the right join path, Layer 2 separates semantics into **five composable primitives**:

1. **`entities`**: Business nouns (`Customer`, `Order`, `Subscription`) mapped to a primary table, display grain, and default time column.
2. **`segments` (Reusable Named Filters)**: Named boolean predicates bound to explicit `column_refs` and optional `join_pins` (`completed_orders`, `enterprise_accounts`, `active_subscriptions`). Metrics and user questions reference segments by ID—updating `completed_orders` once propagates everywhere.
3. **`dimensions` (Derived & Join-Pinned Attributes)**: Calculated or role-pinned attributes—for example, `shipping_state` explicitly pins the path `[orders.shipping_address_id -> addresses.id, addresses.region_id -> regions.id]` to `regions.state_code`, completely eliminating billing-vs-shipping confusion!
4. **`metrics` (Base & Composed Formulas)**:
   - *Base metrics* bind to `column_refs`, `aggregation`, and `apply_segments`.
   - *Composed metrics* reference other metrics cleanly (`aov = net_revenue / NULLIF(completed_order_count, 0)`), and the compiler automatically unions their required tables, segments, and join pins!
5. **`calendar` & `pii_policies`**: Tenant fiscal year start month, timezone, week start day, and column-level `mask` / `deny` rules.

### 1.3 Complete Layer 2 Composable MDL Example (YAML Representation)

```yaml
version: "2.2"
tenant_id: "acme-corp"
serving_mode: "mdl_sqlglot" # or "cube_adapter"

calendar:
  timezone: "Asia/Kolkata"
  fiscal_year_start_month: 4   # Apr-Mar Fiscal Year
  week_start_day: "monday"

entities:
  - id: "order"
    table: "public.orders"
    default_time_col: "public.orders.created_at"
    synonyms: ["purchase", "transaction", "booking"]

segments:
  - id: "completed_orders"
    label: "Completed Orders"
    synonyms: ["successful orders", "booked orders"]
    column_refs: ["public.orders.status"]
    sql_predicate: "public.orders.status = 'completed'"

  - id: "enterprise_accounts"
    label: "Enterprise Accounts"
    synonyms: ["enterprise", "ent customers", "large accounts"]
    column_refs: ["public.accounts.plan_tier"]
    sql_predicate: "public.accounts.plan_tier = 'ENT_PRO'"

dimensions:
  - id: "shipping_state"
    label: "Shipping State"
    synonyms: ["delivery state", "shipped region"]
    column_refs: ["public.regions.state_code"]
    join_pins:
      - "orders_to_shipping_address"   # Pins shipping_address_id, NOT billing_address_id!
      - "addresses_to_regions"

  - id: "billing_state"
    label: "Billing State"
    synonyms: ["invoice state", "billed region"]
    column_refs: ["public.regions.state_code"]
    join_pins:
      - "orders_to_billing_address"
      - "addresses_to_regions"

metrics:
  - id: "net_revenue"
    label: "Net Revenue"
    synonyms: ["revenue", "net sales", "sales"]
    base_entity: "order"
    column_refs: ["public.orders.amount", "public.orders.discount"]
    sql_expr: "SUM(public.orders.amount - COALESCE(public.orders.discount, 0))"
    apply_segments: ["completed_orders"]
    format: "currency_inr"

  - id: "completed_order_count"
    label: "Completed Orders"
    base_entity: "order"
    column_refs: ["public.orders.order_id"]
    sql_expr: "COUNT(public.orders.order_id)"
    apply_segments: ["completed_orders"]

  - id: "aov"
    label: "Average Order Value"
    synonyms: ["AOV", "basket size"]
    composed_from: ["net_revenue", "completed_order_count"]
    sql_expr: "{net_revenue} / NULLIF({completed_order_count}, 0)"

pii_policies:
  - column: "public.customers.email"
    action: "mask"
  - column: "public.customers.tax_id"
    action: "deny"
```

### 1.4 Optional Cube Core Compiler Mapping
When `serving_mode: "cube_adapter"` is enabled, Layer 3 compiles `entities` -> Cube `cubes`, `segments` -> Cube `segments`, `join_pins` -> named Cube `joins` + `views`, `metrics` (base & composed) -> Cube `measures` with native symmetric aggregates, and `pii_policies` -> `public: false` exclusions.

---

## 2. Configurable Embedding Model & Hybrid Reranking Pipeline

Vector retrieval MUST NEVER be locked to a single hardcoded embedding model or fixed vector dimension.

### 2.1 Pluggable `EmbeddingProvider` Configuration
Operators configure an embedding profile per deployment (or override per tenant tier):

| Profile Type | Recommended Models | Native Dim | Serving Runtime | Strengths |
| :--- | :--- | :---: | :--- | :--- |
| **Self-Hosted Multilingual / Enterprise** | `BAAI/bge-m3` or `Qwen/Qwen3-Embedding-0.6B` | `1024` | TEI / vLLM / Ollama | Best open-weight retrieval accuracy + multilingual business glossaries |
| **Self-Hosted Ultra-Lightweight** | `nomic-embed-text-v1.5` or `google/embeddinggemma-300m` | `768` | TEI / Ollama | Runs on CPU or tiny GPU (< 1 GB VRAM), < 8 ms latency |
| **Managed Cloud API** | `gemini-embedding-001` or `text-embedding-3-small` | `768 / 1536` (MRL) | Cloud API | Zero GPU ops; supports Matryoshka dimension truncation |

### 2.2 Dimension-Safe Storage & Zero-Downtime Model Migration
Changing an embedding model changes both vector geometry and dimensionality (e.g., `768` -> `1024`). Meridian BI handles this safely:
1. Every row in `semantic_embeddings` stores `embedding_model_id` and `embedding_dim` alongside a `vector` column (no hardcoded global dimension constraint on the base table), with **per-model partial HNSW indexes** cast to that model's exact dimension (`((embedding)::halfvec(1024)) halfvec_cosine_ops WHERE embedding_model_id = 'bge-m3'`).
2. **Zero-Downtime Swap:** When switching models, a background worker backfills new embeddings under the new `embedding_model_id`, builds its partial HNSW index concurrently, and atomically flips `tenants.active_embedding_model_id`. Old model rows are garbage-collected after cutover.

### 2.3 Structured Retrieval Cards & Optional Reranker
Never embed raw `CREATE TABLE` DDL strings. Instead, Layer 3 builds concise **Retrieval Cards** for each object:
- **Table Card:** `Table: orders | Role: fact | Business Entity: order (purchase, transaction) | Key Columns: amount, discount, status [completed, pending, refunded], created_at`.
- **Semantic Card (Metric / Segment / Join-Pinned Dimension):** Embeds label + synonyms + bound columns + pinned join roles so *"delivery state"* retrieves `shipping_state` (and its `orders_to_shipping_address` pin) directly!
- **4-Channel Parallel Retrieval + RRF + Optional Reranker (< 55 ms total):**
  1. `pgvector` HNSW (scoped by `tenant_id` AND `active_embedding_model_id`),
  2. PostgreSQL BM25 `tsvector` lexical search,
  3. `pg_trgm` trigram search over `enum_value_index` (literal value grounding),
  4. Golden SQL vector search (`cosine >= 0.75`).
  - Channels 1 & 2 fuse via **Reciprocal Rank Fusion (RRF)** and optionally pass top-20 candidates through a fast local cross-encoder reranker (`BAAI/bge-reranker-v2-m3`, `< 15 ms`) before selecting the top-K schema + semantic items.
  - **Degraded Fallback:** If the embedding endpoint times out, the pipeline seamlessly falls back to BM25 + `pg_trgm` + exact synonym matching.

---

## 3. Pre-LLM Deterministic Ambiguity Gate

Before paying for LLM inference—or risking a silent wrong guess—Meridian BI runs a fast deterministic **Ambiguity Gate**:
1. **Metric Collision Check:** If two distinct Layer 2 metrics (e.g., `gross_revenue` vs `net_revenue`) score within `0.05` RRF relevance of each other and neither was explicitly named, pause and return a 1-click clarification card.
2. **Role-Playing Join Ambiguity:** If the query asks for *"revenue by state"* on a schema with both `shipping_state` and `billing_state` and no default role is configured, ask `"Group by Shipping State or Billing State?"`.
3. **Ambiguous Literal Entity:** If `"Apex"` matches 3 distinct account names in `enum_value_index`, present the top matches instead of guessing.

Once the user clicks a choice, the choice is locked into the Conversation State Ledger and execution resumes immediately.

---

## 4. Fiscal Calendar & Multi-Turn Conversation State Ledger

- **Fiscal Calendar Resolver:** Deterministically computes exact timezone-aware ISO bounds from `calendar` (`timezone`, `fiscal_year_start_month`, `week_start_day`) and injects them directly into the prompt (`"last fiscal quarter"` -> `>= '2026-07-01 00:00:00+05:30' AND < '2026-10-01 00:00:00+05:30'`).
- **Redis Conversation State Ledger (`t:{tenant_id}:session:{session_id}`):** Stores `{active_tables, active_metrics, active_segments, active_join_pins, active_filters, time_grain, last_verified_sql}` (~250 tokens). Follow-up turns (*"now break that down by week"*, *"switch to billing state"*) patch structured state instead of replaying raw chat transcripts.

---

## 5. Adaptive M-Schema Context Packer (Driven by `ModelProfileResolver`)

The Context Packer reads the active model's inferred `ModelCapabilityProfile` to size every block dynamically while keeping static prefix blocks pinned at the top for maximum cache hit rate:

| Prompt Block | Compact Floor (`<= 3.5K`, e.g. Gemma 4 26B-A4B) | Mid / Frontier (`<= 5.5K`, e.g. Qwen3-32B / Gemini) | Cacheable? |
| :--- | :---: | :---: | :---: |
| 1. System Rules + Output Contract + Dialect Rules | `~350t` | `~400t` | Yes (Global Prefix) |
| 2. Tenant Fiscal Calendar + Global Policies | `~150t` | `~180t` | Yes (Tenant Prefix) |
| 3. Pruned M-Schema (PKs, Join FKs, Bound Metric/Segment Cols, Top Retrieved Cols; PII `deny` stripped) | `600 – 1,350t` (max 6 tables) | `900 – 2,200t` (max 12 tables) | Dynamic |
| 4. Pinned & Steiner-Resolved Join Paths + Chasm Warnings | `150 – 350t` | `200 – 450t` | Dynamic |
| 5. Expanded Composed Metrics, Segments, Grounded Enums & Fiscal Bounds | `250 – 500t` | `300 – 700t` | Dynamic |
| 6. Compact Prior Conversation State (Follow-ups only) | `0 – 280t` | `0 – 350t` | Dynamic |
| 7. Verified Golden SQL Examples | `200 – 450t` (top 2) | `350 – 800t` (top 4) | Dynamic |

---

## 6. Model-Agnostic Generation, `sqlglot` Guardrail & Empty-Result Diagnostics

1. **Adapter Dispatch:** The LLM Gateway formats the request using the inferred `ModelCapabilityProfile` (vLLM guided JSON + `<|channel>thought` for Gemma 4; `<think>` parser for Qwen3/DeepSeek; native `response_schema` + `thinkingConfig` for Gemini; strict tool-calling for Claude/OpenAI; or fenced JSON parser for generic models).
2. **6-Check `sqlglot` AST Gatekeeper:**
   - Read-only root (`Select`/`Union`/`With`),
   - Catalog table/column existence verification,
   - PII `deny` rejection & `mask` projection rewriting,
   - Mandatory AST-level RLS injection on `pooled_shared_db`,
   - Graph-verified chasm/fan-out trap detection,
   - Automatic `LIMIT 1000` + dialect cost dry-run (`EXPLAIN` / BigQuery `dryRun=True`).
3. **Surgical Self-Correction Loop:** Returns only the rejected SQL + deterministic error hint (max retries inferred from model profile, default `2`).
4. **Empty-Result Diagnostic Check:** If valid SQL executes cleanly and returns `0 rows`, Meridian BI inspects individual `WHERE` predicates against cached enum/date ranges to report *why* (e.g., `"No completed orders found for state_code='MH' in FY2027 Q2; earliest data for 'MH' starts 2026-08-15"`), preventing misleading empty charts.
'''

DOC_04 = r'''# 04. Implementation Plan, Database Schema, Multi-Model Ops & Evaluation Harness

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
'''

DOCS = [
    {
        "id": "agents",
        "chapter": "00",
        "title": "Engineering Constitution",
        "filename": "AGENTS.md",
        "rel_path": "AGENTS.md",
        "summary": "Model-agnostic invariants, dynamic capability inference, pluggable embeddings, composable semantics, and strict RLS/PR gates.",
        "content": AGENTS_MD.strip() + "\n",
    },
    {
        "id": "architecture",
        "chapter": "01",
        "title": "System Architecture & Critique",
        "filename": "01-ARCHITECTURE.md",
        "rel_path": "docs/01-ARCHITECTURE.md",
        "summary": "Dual-plane flow, ModelProfileResolver auto-parameter inference, Hybrid MDL + Cube adapter, semantic caching, KMS security & cost caps.",
        "content": DOC_01.strip() + "\n",
    },
    {
        "id": "deterministic-engine",
        "chapter": "02",
        "title": "Deterministic PK/FK & Join Graph",
        "filename": "02-DETERMINISTIC-ENGINE.md",
        "rel_path": "docs/02-DETERMINISTIC-ENGINE.md",
        "summary": "Dual ingestion, incremental schema drift diffing, 4-stage PK/FK funnel (composite + polymorphic + role-playing), and pinned rustworkx routing.",
        "content": DOC_02.strip() + "\n",
    },
    {
        "id": "semantic-context",
        "chapter": "03",
        "title": "Composable Semantics & Context",
        "filename": "03-SEMANTIC-AND-CONTEXT.md",
        "rel_path": "docs/03-SEMANTIC-AND-CONTEXT.md",
        "summary": "Zero-YAML composable entities/segments/metrics with join pinning, pluggable dimension-safe embeddings, ambiguity gate, and adaptive M-Schema.",
        "content": DOC_03.strip() + "\n",
    },
    {
        "id": "implementation-plan",
        "chapter": "04",
        "title": "Implementation Plan & Eval Harness",
        "filename": "04-IMPLEMENTATION-PLAN.md",
        "rel_path": "docs/04-IMPLEMENTATION-PLAN.md",
        "summary": "M0–M5 roadmap, Postgres 16 RLS + model registry + dimension-safe vector DDL, FastAPI contracts, multi-model ops, and 3-tier cross-model SLOs.",
        "content": DOC_04.strip() + "\n",
    },
]


def main() -> None:
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    manifest_records = []
    for doc in DOCS:
        target = ROOT / doc["rel_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(doc["content"], encoding="utf-8")
        byte_size = target.stat().st_size
        word_count = len(doc["content"].split())
        read_minutes = max(2, round(word_count / 220))
        manifest_records.append(
            {
                "id": doc["id"],
                "chapter": doc["chapter"],
                "title": doc["title"],
                "filename": doc["filename"],
                "relPath": doc["rel_path"],
                "summary": doc["summary"],
                "byteSize": byte_size,
                "wordCount": word_count,
                "readMinutes": read_minutes,
                "content": doc["content"],
            }
        )

    # Include PROGRESS.md from disk in both bi-docs.zip and DOCS_BUNDLE
    progress_path = ROOT / "PROGRESS.md"
    if progress_path.exists():
        progress_text = progress_path.read_text(encoding="utf-8")
        manifest_records.append(
            {
                "id": "progress",
                "chapter": "05",
                "title": "Milestone Progress Tracker",
                "filename": "PROGRESS.md",
                "relPath": "PROGRESS.md",
                "summary": "Live M0–M5 progression tracker, M1 verification proof, and mandatory agent handoff log enforced by AGENTS.md.",
                "byteSize": progress_path.stat().st_size,
                "wordCount": len(progress_text.split()),
                "readMinutes": max(2, round(len(progress_text.split()) / 220)),
                "content": progress_text,
            }
        )

    zip_path = ROOT / "bi-docs.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for doc in DOCS:
            target = ROOT / doc["rel_path"]
            zf.write(target, arcname=doc["rel_path"])
        if progress_path.exists():
            zf.write(progress_path, arcname="PROGRESS.md")

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_file = zf.testzip()
        if bad_file is not None:
            raise RuntimeError(f"Zip integrity check failed on {bad_file}")
        archived_names = zf.namelist()

    zip_bytes = zip_path.stat().st_size

    # Package full drop-in Antigravity starter kit (docs + PROGRESS.md + docker-compose + migrations + pyproject.toml + meridian_bi/ + tests/)
    m1_zip_path = ROOT / "meridian-m1-bundle.zip"
    m1_include_paths: list[Path] = [
        ROOT / "AGENTS.md",
        ROOT / "PROGRESS.md",
        ROOT / "pyproject.toml",
        ROOT / "docker-compose.yml",
        ROOT / ".env.example",
    ]
    for doc in DOCS:
        p = ROOT / doc["rel_path"]
        if p not in m1_include_paths and p.exists():
            m1_include_paths.append(p)
    for folder in ("migrations", "meridian_bi", "tests"):
        base = ROOT / folder
        if base.exists():
            for fp in sorted(base.rglob("*")):
                if fp.is_file() and "__pycache__" not in fp.parts and fp.suffix != ".pyc":
                    m1_include_paths.append(fp)

    with zipfile.ZipFile(m1_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fp in m1_include_paths:
            if fp.exists():
                zf.write(fp, arcname=str(fp.relative_to(ROOT)))

    with zipfile.ZipFile(m1_zip_path, "r") as zf:
        bad_m1 = zf.testzip()
        if bad_m1 is not None:
            raise RuntimeError(f"M1 zip integrity check failed on {bad_m1}")
        m1_archived_names = zf.namelist()

    m1_zip_bytes = m1_zip_path.stat().st_size

    public_dir = ROOT / "public"
    public_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(zip_path, public_dir / "bi-docs.zip")
    shutil.copy2(m1_zip_path, public_dir / "meridian-m1-bundle.zip")

    data_dir = ROOT / "src" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    ts_payload = {
        "zipFilename": "bi-docs.zip",
        "zipDownloadUrl": "/bi-docs.zip",
        "zipByteSize": zip_bytes,
        "archivedFiles": archived_names,
        "m1BundleFilename": "meridian-m1-bundle.zip",
        "m1BundleDownloadUrl": "/meridian-m1-bundle.zip",
        "m1BundleByteSize": m1_zip_bytes,
        "m1BundleFiles": m1_archived_names,
        "docs": manifest_records,
    }
    ts_content = (
        "// Auto-generated by scripts/generate_docs.py — do not edit manually.\n"
        "// Byte-identical with AGENTS.md, PROGRESS.md, docs/01-ARCHITECTURE.md..04-IMPLEMENTATION-PLAN.md, and zip archives.\n\n"
        "export interface SpecDoc {\n"
        "  id: string;\n"
        "  chapter: string;\n"
        "  title: string;\n"
        "  filename: string;\n"
        "  relPath: string;\n"
        "  summary: string;\n"
        "  byteSize: number;\n"
        "  wordCount: number;\n"
        "  readMinutes: number;\n"
        "  content: string;\n"
        "}\n\n"
        "export interface GeneratedDocsBundle {\n"
        "  zipFilename: string;\n"
        "  zipDownloadUrl: string;\n"
        "  zipByteSize: number;\n"
        "  archivedFiles: string[];\n"
        "  m1BundleFilename: string;\n"
        "  m1BundleDownloadUrl: string;\n"
        "  m1BundleByteSize: number;\n"
        "  m1BundleFiles: string[];\n"
        "  docs: SpecDoc[];\n"
        "}\n\n"
        f"export const DOCS_BUNDLE: GeneratedDocsBundle = {json.dumps(ts_payload, indent=2)};\n"
    )
    (data_dir / "generatedDocs.ts").write_text(ts_content, encoding="utf-8")

    print(f"Generated {len(manifest_records)} markdown docs successfully.")
    print(f"Packaged {zip_path.name} ({zip_bytes:,} bytes): {', '.join(archived_names)}")
    print(f"Packaged {m1_zip_path.name} ({m1_zip_bytes:,} bytes, {len(m1_archived_names)} files)")


if __name__ == "__main__":
    main()
