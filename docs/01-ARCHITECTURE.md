# 01. System Architecture & Design Critique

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
