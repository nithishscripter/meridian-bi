# 03. Composable Business Semantics, Configurable Embeddings & Adaptive Context Engine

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
